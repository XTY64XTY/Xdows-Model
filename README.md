# Xdows-Model V2.4-0102

此版本基于 LightGBM

## Native ONNX Runtime

`Xdows-Model-Native` exposes a C ABI for Xdows Security driver protection. The main app loads `Xdows-Model-Native.dll` directly through P/Invoke; it does not start `Xdows-Model-Caller.exe` in the protection path.

The managed `ModelMode`, native `XDOWS_MODEL_NATIVE_MODE` and caller share these modes:

| Value | Mode | Caller | Behavior |
| ---: | --- | --- | --- |
| 0 | Flash | `-f` (default) | Reads bounded regions and scores 128 features. |
| 1 | Pro | `-p` | Runs all five branches and the fusion model. |
| 2 | Adaptive | `-a` | Starts with Flash, clears high-confidence benign files, and reviews the rest using the same file windows. |

**Breaking change:** standalone Standard has been removed. Rebuild external callers and update persisted mode IDs. `XdowsModelNativeConfigureThresholds` takes two percentages in Flash, Pro order. `XDOWS_MODEL_NATIVE_SESSION_INFO` now has `FixedFlash`, `FixedPro`, `RecommendedFlash`, `RecommendedPro` followed by `ModelPath`. Use the new structure size. The old numeric IDs and `-s` are unsupported.

### BrewTotal engine protocol

The caller runs as a persistent BrewTotal engine process with no arguments — launch it the way the platform does:

```powershell
Xdows-Model-Caller.exe
```

Engine mode activates automatically when both stdin and stdout are redirected; `--engine` forces it and is only needed for manual console testing. In this mode stdout contains only BrewTotal NDJSON frames and nothing is written to stderr: startup failures are reported as `ERR_INITIALIZATION` frames with a non-zero exit code. The process emits an `engine_status.code=SUCCESS` ready frame, then accepts one JSON request per stdin line and writes one JSON response per line. Supported request fields are `task_info`, `target` (`LOCAL_PATH`), and `scan_options`; `target_info` is always returned in responses. Send `{"command":"EXIT"}` to stop the engine cleanly.

- Flash: `Models\Xdows-Model-Flash.onnx`
- Adaptive: Flash plus `Models\Xdows-Model-Adaptive.onnx` and the existing Flash/Pro threshold manifests. With no review model, older directories use Flash → Pro. A present but incompatible review model fails initialization.
- Pro: `Models\Xdows-Model-Pro.onnx`, the five branch models `Models\Xdows-Model-Pro-{Standard,Flash,RawStat,Structural,ImportBehavior}.onnx`, and `Models\Xdows-Model-Pro.manifest.json`
- Recommended-threshold manifests: `Models\*.threshold.json`

Pro is a five-branch stacking ensemble (Standard / Flash / RawStat / Structural / ImportBehavior). The mixed feature vector is 5203 dims (`299 + 128 + 120 + 32 + 4624`) and the fusion model takes 5 inputs. The manifest records the feature layout hash, each branch's file name / offset / dimension, the ImportBehavior hash algorithm (`Fnv1a32`), seed and bucket sizes, and the fixed / recommended thresholds. The invoker validates it on load and fails loudly on any mismatch. The 299-feature Standard branch is internal to Pro.

Use `Xdows-Model-Maker --train flash`, `--train pro`, or `--train-all` (Flash and Pro). Add `--no-copy` to keep the results in the training output directory. `Xdows-Model-Evaluator --mode all` evaluates Flash, Pro and Adaptive.

Training artifacts are copied back into `Xdows-Model-Invoker\Models\` by the maker's "复制产物到调用器" menu action.

### Adaptive review training

The review model reuses the 512 KiB Flash head, the 128 Flash features and the Flash probability. Two LightGBM margins and a sparse text classifier complement Flash. The `Features` input is `[N,1777]`: 128 Flash values, 624 structural/import/header/histogram values, 1024 token IDs, then the unit-scale Flash probability. `Label` is a `[N,1]` bool input for invoker compatibility. The only output is `Probability.output` (`float`, `[N,1]`). A fast exit reports `FinalMode=Flash`; windowed review reports `Adaptive`, legacy review `Pro`.

Use the Flash v5 index from the matching Flash training run and the same class roots. The extractor checks file size and modification time. Both output directories must be fresh. The Python trainer uses the 1226 split (70/10/20 before overlap removal), learns fusion on calibration rows reaching review, and checks ONNX predictions and both verdict boundaries on calibration and holdout. The existing Flash exit policy and Pro thresholds still apply. Retrain review when replacing the Flash model; its SHA-256 is recorded in the ONNX metadata and `metrics.json`.

```powershell
python -m pip install -r tools/AdaptiveDataset/requirements.txt
$flashIndex = 'D:\path\to\cache\data\Flash\index.json'
dotnet run --project tools/AdaptiveDataset -c Release -- $flashIndex x64/review-cache 4
python tools/AdaptiveDataset/train.py --index $flashIndex --review x64/review-cache `
  --black D:/Code/Model/Files/Black --white D:/Code/Model/Files/White `
  --models Xdows-Model-Invoker/Models --out x64/review-candidate
```

After checking `metrics.json`, copy `Xdows-Model-Adaptive.onnx` from the candidate directory to `Xdows-Model-Invoker/Models`. To build a dedicated caller whose no-argument engine mode defaults to Adaptive, use the following command. Ordinary builds default to Flash. Explicit `-f`, `-p` and `-a` override either default.

```powershell
dotnet publish Xdows-Model-Caller -c Release -r win-x64 --self-contained true `
  -p:AdaptiveDefault=true -o x64/AdaptiveCaller
```

Build:

```powershell
& 'D:\Visual-Studio\MSBuild\Current\Bin\amd64\MSBuild.exe' `
  'D:\Code\Xdows-Model\Xdows-Model.slnx' `
  /p:Configuration=Debug `
  /p:Platform=x64 `
  /m
```

Expected native output:

```text
D:\Code\Xdows-Model\x64\Debug\Xdows-Model-Native.dll
D:\Code\Xdows-Model\x64\Debug\onnxruntime.dll
D:\Code\Xdows-Model\x64\Debug\onnxruntime_providers_shared.dll
```

Consistency test:

```powershell
& 'D:\Code\Xdows-Model\tests\Invoke-NativeConsistency.ps1' -SkipBuild
```

The test scans the same safe PE sample through the managed caller and the native DLL for Flash, Pro, and Adaptive modes. Verdicts (Clean / Suspicious / Malware) and threat decisions must match, and probability delta must stay within the configured tolerance. Three-tier verdicts map `probability >= fixed threshold` to Malware, `fixed threshold > probability >= recommended threshold` to Suspicious (recommended thresholds come from `<model>.threshold.json` manifests), and lower probabilities to Clean.

Do not commit live malware samples. Safe sample guidance lives in `tests\samples\README.md`.
