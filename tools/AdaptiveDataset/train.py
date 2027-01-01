"""Fit a bounded Adaptive review model using the Flash v5 split and independent calibration rows."""
import argparse
from collections import defaultdict
import gc
import gzip
import hashlib
import json
import struct
from pathlib import Path, PureWindowsPath

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC
from scipy.sparse import csr_matrix
from export_onnx import export


def read_cache(index, review_dir, black, white):
    if hashlib.sha256(index.read_bytes()).hexdigest() != (review_dir / 'index.sha256').read_text().strip():
        raise ValueError('Review features were extracted from another index')
    data = json.loads(index.read_text(encoding='utf-8-sig'))
    expected = dict(SchemaVersion=1, ModelType='Flash', FeatureSchemaVersion=5,
                    ExtractorRevision=1, FeatureCount=128, LayoutHash='flash:5:128', ShardCapacity=500)
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError('Expected a Flash v5 cache, revision 1')
    flash = np.empty((len(data['Entries']), 128), '<f4')
    shards = defaultdict(list)
    for i, row in enumerate(data['Entries']):
        name = row['ShardFile']
        if PureWindowsPath(name).name != name or not name.endswith('.gz') or row['FeatureCount'] != 128:
            raise ValueError(f'Invalid cache row {i}')
        shards[name].append((i, row['EntryIndex']))
    for name, slots in shards.items():
        with gzip.open(index.parent / name, 'rb') as stream:
            magic, version, width, count = struct.unpack('<4siii', stream.read(16))
            if (magic, version, width) != (b'XFS1', 1, 128) or not 1 <= count <= 500:
                raise ValueError(f'Invalid shard header: {name}')
            values = np.frombuffer(stream.read(count * 512), '<f4').reshape(count, 128)
            if stream.read(1):
                raise ValueError(f'Unexpected data after last entry in {name}')
        for i, slot in slots:
            if not 0 <= slot < count:
                raise ValueError(f'Invalid slot in {name}')
            flash[i] = values[slot]
    if not np.isfinite(flash).all():
        raise ValueError('Non-finite Flash features')
    review = review_dir / 'review-v1.f32'
    if review.stat().st_size != len(flash) * 1648 * 4:
        raise ValueError('Incomplete review feature cache')
    context = np.memmap(review, '<f4', 'r', shape=(len(flash), 1648))
    for i in range(0, len(flash), 2048):
        batch = context[i:i+2048]
        tokens = batch[:, 624:]
        if (not np.isfinite(batch).all() or tokens.min() < 0 or tokens.max() > (1 << 20)
                or not np.array_equal(tokens, np.floor(tokens))):
            raise ValueError(f'Invalid review cache near row {i}')
    return flash, context, partitions(data, black, white, flash)


def token_model(tokens, fit, y, cost):
    # A linear margin on a sparse set of hash buckets complements the dense tree views.
    counts = np.zeros(1 + (1 << 20), np.int32)
    lengths = np.empty(len(fit), np.int32)
    for start in range(0, len(fit), 2048):
        batch = tokens[fit[start:start+2048]].astype(np.int32)
        counts += np.bincount(batch.ravel(), minlength=len(counts)).astype(np.int32)
        lengths[start:start+len(batch)] = np.count_nonzero(batch, axis=1)
    counts[0] = 0
    keep = counts >= 5
    remap = np.cumsum(keep, dtype=np.int32) - 1
    ptr = np.zeros(len(fit)+1, np.int32)
    indices = np.empty(lengths.sum(), np.int32)
    for start in range(0, len(fit), 2048):
        batch = tokens[fit[start:start+2048]].astype(np.int32)
        selected = keep[batch]
        end = start + len(batch)
        ptr[start+1:end+1] = ptr[start] + selected.sum(axis=1).cumsum()
        indices[ptr[start]:ptr[end]] = remap[batch[selected]]
    data = csr_matrix((np.ones(ptr[-1], np.float32), indices[:ptr[-1]], ptr), shape=(len(fit), int(keep.sum())))
    model = LinearSVC(C=cost, dual=True, random_state=1227, max_iter=1500, tol=.002).fit(data, y[fit])
    w = np.zeros(len(keep), np.float32)
    w[keep] = model.coef_.ravel()
    return w, float(model.intercept_[0])


def token_predict(tokens, ids, w, bias):
    return np.concatenate([w[tokens[batch].astype(np.int32)].sum(axis=1) for batch in np.array_split(ids, 32)]) + bias


def partitions(data, black, white, flash):
    labels = np.empty(len(data['Entries']), bool)
    buckets = np.empty(len(labels))
    for i, entry in enumerate(data['Entries']):
        path = PureWindowsPath(entry['SourcePath'])
        labels[i] = path.is_relative_to(black)
        if labels[i] == path.is_relative_to(white):
            raise ValueError(f'Expected exactly one matching class root at row {i}')
        key = str(path.relative_to(black if labels[i] else white))
        digest = hashlib.sha256(key.encode()).digest()
        buckets[i] = (int.from_bytes(digest[:8], 'little') >> 11) / (1 << 53)
    # Identical vectors stay on the same side of a split, with priority test > calibration > fit.
    keys = np.array([hashlib.sha256(row).digest() for row in flash], dtype='V32')
    test = buckets < .2
    cal = ~test & (buckets < .2 + .1) & ~np.isin(keys, keys[test])
    fit = (buckets >= .2 + .1) & ~np.isin(keys, keys[cal | test])
    if any(len(np.unique(labels[mask])) != 2 for mask in (fit, cal, test)):
        raise ValueError('Both classes are required for each split')
    return labels, *(np.flatnonzero(part) for part in (fit, cal, test))


def features(flash, context, ids, columns):
    x = np.empty((len(ids), len(columns)), np.float32)
    for start in range(0, len(ids), 2048):
        batch = ids[start:start+2048]
        x[start:start+len(batch)] = np.concatenate([flash[batch], context[batch]], axis=1)[:, columns]
    if not np.isfinite(x).all():
        raise ValueError('Non-finite input')
    return x


def train_head(data, y, rounds, leaves, fraction, seed, threads):
    params = dict(objective='binary', learning_rate=.068, num_leaves=leaves, max_depth=12,
                  feature_fraction=fraction, min_data_in_leaf=14, lambda_l1=.01, lambda_l2=.15,
                  max_bin=127, scale_pos_weight=1/2.65, seed=seed, num_threads=threads,
                  force_col_wise=True, deterministic=True, verbosity=-1)
    return lgb.train(params, lgb.Dataset(data, label=y), num_boost_round=rounds)


def heads():
    # Metadata and imports, then a joint model that can split across all views.
    return [('metadata', np.arange(496), (450, 95, .75, 43846)),
            ('joint', np.arange(752), (560, 127, .55, 1227))]


def stats(y, p, lower, upper):
    def errors(t):
        fn = int((p[y] < t).sum())
        fp = int((p[~y] >= t).sum())
        return dict(fn=fn, fp=fp, tpr=1-fn/int(y.sum()), fpr=fp/int((~y).sum()))
    return dict(positive=errors(lower), malware=errors(upper), auc=float(roc_auc_score(y, p)),
                suspicious_black=int(((p[y] >= lower) & (p[y] < upper)).sum()),
                suspicious_white=int(((p[~y] >= lower) & (p[~y] < upper)).sum()))


def fit_fusion(x, y, lower, upper, strength, smoothing):
    # Learn weights on unseen review rows. Cost increments for clean→suspicious→malware
    # are +12/+5 on black files and -13/-22 on white files. Add a false alarm penalty.
    a = np.column_stack((x, np.ones(len(y))))
    sign = np.where(y, -1., 1.)[:, None]
    costs = np.where(y[:, None], [12., 5.], [13. + strength, 22.])
    boundaries = logit(np.array([lower, upper]) / 100)

    def loss(beta):
        margin = sign * ((a @ beta)[:, None] - boundaries) / smoothing
        value = np.sum(costs * np.logaddexp(0, margin)) * smoothing
        gradient = a.T @ np.sum(costs * sign * expit(margin), axis=1)
        return value + .5 * beta[:-1] @ beta[:-1], gradient + np.r_[beta[:-1], 0.]

    result = minimize(loss, np.zeros(a.shape[1]), jac=True, method='L-BFGS-B',
                      bounds=[(0., None)] * x.shape[1] + [(None, None)])
    if not result.success:
        raise ValueError(result.message)
    return result.x


def train_branches(flash, review, fit, y, threads, out):
    models = []
    for name, columns, params in heads():
        print('Training', name, flush=True)
        data = features(flash, review[:, :624], fit, columns)
        model = train_head(data, y[fit], *params, threads=threads)
        model.save_model(str(out / (name + '.txt')))
        models.append(model)
        del data
        gc.collect()
    print('Training text classifier', flush=True)
    w, b = token_model(review[:, 624:], fit, y, .01)
    np.savez(out / 'token0.01.npz', w=w, b=b)
    return models, w, b


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(model, options, providers=['CPUExecutionProvider'])


def predict(model, data):
    inputs = {'Features': data, 'Label': np.zeros((len(data), 1), bool)}
    p = model.run(['Probability.output'], inputs)[0].ravel() * 100
    if not (np.isfinite(p).all() and np.all((p >= 0) & (p <= 100))):
        raise ValueError('Invalid ONNX output')
    return p


def margins(flash, review, ids, p, branches, threads):
    trees, w, b = branches
    # Match the invokers' percentage-to-unit float32 round trip before taking logits.
    rows = [logit(np.clip(p / 100, 1e-6, 1-1e-6).astype('f8'))]
    for model, (_, columns, _) in zip(trees, heads(), strict=True):
        data = features(flash, review[:, :624], ids, columns)
        rows.append(model.predict(data, raw_score=True, num_threads=threads))
    rows.append(token_predict(review[:, 624:], ids, w, b))
    return np.column_stack(rows)


def thresholds(folder, mode, fixed):
    path = folder / f'Xdows-Model-{mode}.threshold.json'
    manifest = json.loads(path.read_text(encoding='utf-8-sig'))
    lower = manifest['RecommendedThreshold']
    if manifest['ModelMode'] != mode or manifest['SchemaVersion'] != 1 or not 0 < lower <= fixed:
        raise ValueError(f'Invalid {mode} threshold manifest')
    return lower, fixed


def fit_and_verify(flash, review, splits, branches, folder, out, threads):
    y, fit, cal, test = splits
    baseline = (folder / 'Xdows-Model-Flash.onnx').read_bytes()
    flash_hash = hashlib.sha256(baseline).hexdigest()
    flash_model = session(baseline)
    flash_limits = thresholds(folder, 'Flash', 96.)
    review_limits = thresholds(folder, 'Pro', 94.)
    report = dict(flash_sha256=flash_hash, fit=len(fit), excluded=len(y)-len(fit)-len(cal)-len(test),
                  flash_thresholds=flash_limits, review_thresholds=review_limits)
    for name, ids in [('calibration', cal), ('holdout', test)]:
        p = np.concatenate([predict(flash_model, flash[ids[i:i+1024]]) for i in range(0, len(ids), 1024)])
        mask = p > 100 - flash_limits[1]
        selected = ids[mask]
        rows = margins(flash, review, selected, p[mask], branches, threads)
        if name == 'calibration':
            coefficients = fit_fusion(rows, y[selected], *review_limits, strength=135, smoothing=3)
            report['coefficients'] = coefficients.tolist()
            model = export(*branches, coefficients, flash_hash)
            report['adaptive_sha256'] = hashlib.sha256(model).hexdigest()
            runtime = session(model)

        reference = expit(rows @ coefficients[:-1] + coefficients[-1]) * 100
        actual = np.empty(len(selected), np.float32)
        probabilities = p[mask, None] / 100
        for start in range(0, len(selected), 512):
            batch = selected[start:start+512]
            data = np.column_stack((flash[batch], review[batch], probabilities[start:start+512]))
            actual[start:start+len(batch)] = predict(runtime, data)
        delta = float(np.max(abs(actual-reference)))
        if delta > .002 or any(not np.array_equal(reference >= t, actual >= t) for t in review_limits):
            raise ValueError(f'ONNX verification failed for {name}; max difference {delta} percentage points')
        scores = p.copy()
        scores[mask] = actual
        report[name] = dict(black=int(y[ids].sum()), white=int((~y[ids]).sum()), reviewed=len(selected),
                            max_delta=delta, flash=stats(y[ids], p, *flash_limits),
                            adaptive=stats(y[ids], scores, *review_limits))
        print(name, report[name], flush=True)
        np.savez(out / f'{name}.npz', indices=ids, labels=y[ids], flash=p, adaptive=scores)
    (out / 'Xdows-Model-Adaptive.onnx').write_bytes(model)
    (out / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True, help='Flash v5 index.json')
    parser.add_argument('--review', type=Path, required=True, help='AdaptiveDataset extraction directory')
    parser.add_argument('--models', type=Path, required=True, help='Flash ONNX and Flash/Pro threshold manifests')
    parser.add_argument('--black', type=PureWindowsPath, required=True)
    parser.add_argument('--white', type=PureWindowsPath, required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--out', type=Path, required=True, help='New candidate directory')
    args = parser.parse_args()
    if args.threads < 1 or args.out.exists():
        parser.error('Use a positive thread count and a new output directory')
    flash, review, splits = read_cache(args.index, args.review, args.black, args.white)
    y, fit, cal, test = splits
    print(f'Fit: {len(fit)}, calibration: {len(cal)}, holdout: {len(test)}', flush=True)
    args.out.mkdir(parents=True)
    branches = train_branches(flash, review, fit, y, args.threads, args.out)
    fit_and_verify(flash, review, splits, branches, args.models, args.out, args.threads)


if __name__ == '__main__':
    main()
