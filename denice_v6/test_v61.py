"""Regression cases for the T5 missing-profile bug and prototype evaluation."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'candle_v4_runtime'))
from fed_learning.training.denice_v61 import PrototypeRouter, build_router, predict, task_classes
from fed_learning.training.candle_v4_bank import fuse_scoped


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))
        self.active_adapters = {'old': 4}

    def get_context_activations_per_sample(self, x):
        return {'x': x}

    def set_active_context(self, task):
        self.active_adapters = {'task': task}

    def forward(self, x):
        logits = torch.arange(34, dtype=torch.float32).repeat(len(x), 1)
        logits[:, 0] = 1000  # wrong-task class that the old fallback allowed
        return logits


def detector():
    return SimpleNamespace(
        episode_classes={0: [0, 1], 2: [12, 13]},
        activation_memory={0: np.ones((2, 39))},
        binarize_layer_activations=lambda a: a['x'],
        predict_episodes_with_scores=lambda x: (np.zeros(len(x), dtype=int), None))


def test_strict_oracle_never_reopens_all_seen_classes():
    model = Model()
    d = detector()
    y, task, base, missing = predict(model, d, torch.ones(6, 39), 34, oracle_tasks=np.arange(6))
    assert task_classes(5, 34) == [30, 31, 32, 33]
    assert y.tolist() == [0, 11, 13, 23, 29, 33]
    assert np.array_equal(y // 6, task)
    assert not base.any() and missing.tolist() == [False, True, False, True, True, True]
    assert model.training and model.active_adapters == {'old': 4}
    assert d.episode_classes == {0: [0, 1], 2: [12, 13]}
    with pytest.raises(ValueError):
        predict(model, d, torch.ones(1, 39), 34, oracle_tasks=[6])
    for k in (6, 12, 18, 24, 30, 34):
        tasks = np.arange((k + 5) // 6)
        out, *_ = predict(model, None, torch.ones(len(tasks), 39), k, oracle_tasks=tasks)
        assert np.array_equal(out // 6, tasks)


def test_calibration_needs_support_and_precision():
    r = PrototypeRouter(np.zeros((2, 39)), [1, 6], 12, 'cpu')
    counts = np.zeros((2, len(r.grid), 2), dtype=int)
    counts[0, 0], counts[0, 1], counts[1, 0] = (100, 80), (52, 50), (20, 20)
    r.calibrate(counts)
    assert r.thresholds[0] == pytest.approx(.10) and r.thresholds[1] > 1
    # Identical means in different tasks must not create a confident route.
    assert r.propose(torch.zeros(2, 39))[1].tolist() == [0., 0.]


def test_prototypes_use_train_only_and_restore_scoped_fusion(tmp_path):
    for cid in range(2):
        y = np.repeat([1, 7, 13], 140)
        x = np.repeat(y[:, None].astype('float32'), 39, axis=1)
        np.savez(tmp_path / f'client_{cid}_train.npz', X_train=x, y_train=y)
    router, audit = build_router(tmp_path, [1, 0], 12, 'cpu')
    assert router.labels.tolist() == [1, 7, 1, 7]
    assert audit['clients'][0]['fit_rows'] == 224
    assert audit['clients'][0]['calibration_rows'] == 56
    assert audit['signature'] == build_router(tmp_path, [0, 1], 12, 'cpu')[1]['signature']
    json.dumps(audit, allow_nan=False)
    model = Model()
    x = torch.full((2, 39), 7.)
    original = predict(model, detector(), x, 12)[0]
    assert original.tolist() == [0, 0]
    native, routes, base, missing = predict(model, detector(), x, 12, router)
    assert missing.all() and not base.any()
    assert native.tolist() == [7, 7] and routes.tolist() == [1, 1]
    result, _ = fuse_scoped(native, [[.99, .51], [.99, .4]], [.5, .5], [0, 8], [0, 1], routes)
    assert result.tolist() == [8, 7]
    with pytest.raises(ValueError):
        predict(model, detector(), x, 12, router, oracle_tasks=[1, 1])


def test_notebook_defaults_and_provenance():
    nb = json.loads((HERE / 'DENICE_V61_100_EVAL_KAGGLE.ipynb').read_bytes())
    cells = [''.join(c['source']) for c in nb['cells']]
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            compile(cells[i], 'kaggle', 'exec')
    ns = {}
    exec(cells[1], ns)
    assert ns['POLICY'] == 'proto_guard' and ns['INPUT_VERSION'] == 'v5' and ns['RECOVER_V5']
    assert ns['TASKS'] == [5] and ns['ROUNDS'] == [] and ns['INCLUDE_BOUNDARIES']
    assert 'source_ref = "4d444b31' in cells[2] and '70ab07d8' in cells[2]
    assert 'router_cost_by_task' in cells[6]
