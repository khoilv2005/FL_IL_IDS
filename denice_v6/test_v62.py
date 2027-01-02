"""V6.2 calibration, paired inference, and metric accounting."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'candle_v4_runtime'))
from fed_learning.training import denice_v61 as prior
from fed_learning.training.denice_v62 import Forest, _thresholds, build_router, paired


def test_thresholds_require_both_raw_and_population_precision():
    counts = np.zeros((34, len(Forest.grid), 4))
    counts[1, 0] = 100, 99, 5000, 4985  # would admit too many attacks
    counts[1, 1] = 60, 59, 3500, 3498
    counts[12, 0] = 99, 98, 2000, 1600
    counts[32, 0] = 24, 24, 24, 24
    actual = _thresholds(counts, 5000, classes=True)
    assert actual[1] == pytest.approx(.45)
    assert actual[12] > 1 and actual[32] > 1
    tasks = counts[:6].copy()
    tasks[2, 0] = 80, 79, 200, 190
    tasks[5, 1] = 100, 98, 300, 290
    assert _thresholds(tasks, 5000, classes=False)[[2,5]] == pytest.approx([.35, .45])


def test_detector_veto_and_protection_of_benign():
    f = Forest(34)
    f.task_min = np.full(6, .5)
    f.class_min = np.full(34, .80)
    votes = np.array([[2,.70,12,.60], [2,.70,12,.60], [5,.94,32,.92],
                      [5,.99,32,.99], [0,.94,1,.90], [2,.62,6,.30]])
    base = np.array([0,0,0,0,1,0])
    scores = np.array([[.90,.10],[.60,.40],[.60,.40],[.60,.40],[.10,.90],[.60,.40]])
    route, _, override = f.choose(votes, base, base, scores, np.array([0,0,1,1,6,0]))
    assert route.tolist() == [0,2,0,5,0,2]
    assert override.tolist() == [False,False,False,True,True,False]


def test_forest_uses_seen_train_and_is_deterministic(tmp_path):
    y = np.repeat([1, 12, 32], 200)
    x = np.repeat(y[:, None].astype('float32'), 39, axis=1)
    for cid in (0,1):
        np.savez(tmp_path / f'client_{cid}_train.npz', X_train=x, y_train=y)
    legacy, info = prior.build_router(tmp_path, [0,1], 18, 'cpu')
    router, audit = build_router(tmp_path, [1,0], 18, 'cpu')
    assert audit['signature'] == build_router(tmp_path, [0,1], 18, 'cpu')[1]['signature']
    assert router.forest.model.classes_.tolist() == [1,12]
    assert audit['thresholds'] == info['thresholds']
    assert audit['class_min'][1] is not None
    assert audit['clients'][0]['estimated_upload_bytes'] > info['clients'][0]['estimated_upload_bytes']
    assert audit['attack_mass'] == 400
    assert np.array_equal(legacy.bank.numpy(), router.bank.numpy())
    json.dumps(audit, allow_nan=False)


def test_paired_reuses_v61_and_keeps_expert_separate(monkeypatch):
    model = torch.nn.Linear(39, 34)
    model.active_adapters = {}
    router = type('Router', (), {'forest': Forest(34)})()
    router.forest.task_min = np.full(6, .50)
    router.forest.class_min = np.full(34, .85)
    monkeypatch.setattr(prior, 'predict', lambda *a, **kw: (
        np.array([0,0,0]), np.zeros(3,int), np.zeros(3,int), np.zeros(3,bool), None))
    calls = []
    def infer(native, inputs, routes):
        calls.append(len(inputs))
        return routes*6, np.ones(len(inputs), dtype=int)
    evidence = np.array([[0,.99,1,.98],[5,.99,32,.97],[2,.40,12,.35]])
    native, routes, _, missing, final, _, fused, old = paired(
        model, None, torch.zeros(3,39), 34, router, evidence, infer)
    assert calls == [3,1]
    assert old.tolist() == [0,0,0] and routes.tolist() == [0,5,0]
    assert native.tolist() == [0,32,0] and missing.tolist() == [False,True,False]
    assert fused.tolist() == [0,30,0] and final.tolist() == [1,32,0]


def test_notebook_has_paired_defaults_and_exact_accounting():
    nb = json.loads((HERE / 'DENICE_V62_100_EVAL_KAGGLE.ipynb').read_bytes())
    cells = [''.join(c['source']) for c in nb['cells']]
    for i,c in enumerate(nb['cells']):
        if c['cell_type'] == 'code':
            compile(cells[i], 'kaggle', 'exec')
    ns = {'np':np, 'require':lambda ok, msg: ok or pytest.fail(msg)}
    exec(cells[1], ns)
    assert ns['POLICY']=='hybrid_guard' and ns['RECOVER_V5'] and ns['INPUT_VERSION']=='v5'
    assert ns['TASKS']==[5] and ns['ROUNDS']==[] and ns['INCLUDE_BOUNDARIES']
    assert 'v61_vs_v62_by_task' in cells[6] and 'denice_v62_' in cells[6]
    exec(cells[5].split('def restore_experts')[0], ns)
    cm = np.diag([2,2,0,0,0,0])
    old = cm.copy()
    old[1,:2] = [1,1]
    changes = dict(vs61_rescued=1, vs61_broken=0, benign_saved=1, benign_lost=0,
                   attack_saved=0, attack_lost=0, class_rescued=1, class_broken=0)
    m = ns['measured'](cm, np.array([[4,0]]), 1, 1, 0, changes, old)
    assert (m['native_accuracy'],m['post_expert_accuracy'],m['accuracy']) == (.50,.75,1.)
    assert m['binary_fpr']==0 and m['v61_binary_fpr']==.50
