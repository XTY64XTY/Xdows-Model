"""Export the four review margins as one batch-capable ONNX probability model."""
from collections import defaultdict

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def split_value(value):
    # Preserve LightGBM's double-precision <= comparison on float32 input.
    rounded = np.float32(value)
    if float(rounded) > value:
        rounded = np.nextafter(rounded, np.float32(-np.inf))
    return float(rounded)


def tree_sum(models, weights):
    fields = defaultdict(list)

    def visit(node, tree, start, weight):
        index = len(fields['nodes_nodeids'])
        node_id = index - start
        leaf = 'leaf_value' in node
        fields['nodes_treeids'].append(tree)
        fields['nodes_nodeids'].append(node_id)
        fields['nodes_modes'].append('LEAF' if leaf else 'BRANCH_LEQ')
        fields['nodes_featureids'].append(0 if leaf else node['split_feature'])
        fields['nodes_values'].append(0. if leaf else split_value(node['threshold']))
        fields['nodes_missing_value_tracks_true'].append(int(node.get('default_left', False)))
        fields['nodes_truenodeids'].append(0)
        fields['nodes_falsenodeids'].append(0)
        if leaf:
            fields['target_treeids'].append(tree)
            fields['target_nodeids'].append(node_id)
            fields['target_ids'].append(0)
            fields['target_weights'].append(float(weight * node['leaf_value']))
        else:
            if node['decision_type'] != '<=' or node['missing_type'] == 'Zero':
                raise ValueError('Unsupported LightGBM split')
            fields['nodes_truenodeids'][index] = visit(node['left_child'], tree, start, weight)
            fields['nodes_falsenodeids'][index] = visit(node['right_child'], tree, start, weight)
        return node_id

    tree_id = 0
    for model, weight in zip(models, weights, strict=True):
        for tree in model.dump_model()['tree_info']:
            visit(tree['tree_structure'], tree_id, len(fields['nodes_nodeids']), weight)
            tree_id += 1
    return helper.make_node('TreeEnsembleRegressor', ['Features'], ['Trees'], domain='ai.onnx.ml',
                            n_targets=1, aggregate_function='SUM', post_transform='NONE', **fields)


def export(models, token_weights, token_bias, coefficients, flash_sha256):
    # Fold the learned coefficients into the leaf values and token lookup table.
    # The zero token is padding and must contribute exactly zero.
    if token_weights.shape != (1 + (1 << 20),) or token_weights[0] != 0:
        raise ValueError('Invalid text model')
    constants = {
        'Start': np.array([752], np.int64), 'End': np.array([1776], np.int64),
        'Columns': np.array([1], np.int64),
        'TokenTable': np.asarray(token_weights * float(coefficients[3]), np.float32),
        'FlashWeight': np.float32(coefficients[0]), 'One': np.float32(1),
        'Lower': np.float32(1e-6), 'Upper': np.float32(1-1e-6),
        'Bias': np.float32(coefficients[-1] + coefficients[3] * token_bias),
    }
    node = helper.make_node
    nodes = [
        tree_sum(models, coefficients[1:3]),
        node('Slice', ['Features', 'Start', 'End', 'Columns'], ['Text']),
        node('Cast', ['Text'], ['Ids'], to=TensorProto.INT32),
        node('Gather', ['TokenTable', 'Ids'], ['Terms']),
        node('ReduceSum', ['Terms', 'Columns'], ['TextScore'], keepdims=1),
        node('Gather', ['Features', 'End'], ['Flash'], axis=1),
        node('Clip', ['Flash', 'Lower', 'Upper'], ['P']),
        node('Sub', ['One', 'P'], ['Q']),
        node('Div', ['P', 'Q'], ['Odds']),
        node('Log', ['Odds'], ['LogOdds']),
        node('Mul', ['LogOdds', 'FlashWeight'], ['FlashScore']),
        node('Sum', ['Trees', 'TextScore', 'FlashScore', 'Bias'], ['Margin']),
        node('Sigmoid', ['Margin'], ['Probability.output']),
    ]
    tensor = helper.make_tensor_value_info
    graph = helper.make_graph(nodes, 'AdaptiveReviewV1',
                              [tensor('Features', TensorProto.FLOAT, ['N', 1777]),
                               tensor('Label', TensorProto.BOOL, ['N', 1])],
                              [tensor('Probability.output', TensorProto.FLOAT, ['N', 1])],
                              [numpy_helper.from_array(np.asarray(value), key) for key, value in constants.items()])
    model = helper.make_model(graph, producer_name='Xdows Adaptive', ir_version=8,
                              opset_imports=[helper.make_opsetid('', 13), helper.make_opsetid('ai.onnx.ml', 3)])
    helper.set_model_props(model, {'adaptive.layout': 'v1:128+624+1024+1', 'flash.sha256': flash_sha256})
    onnx.checker.check_model(model)
    return model.SerializeToString()
