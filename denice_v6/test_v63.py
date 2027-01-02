"""Regression tests for the specialist and the V6.2 control."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'candle_v4_runtime'))
from fed_learning.training import denice_v63 as v
from fed_learning.training import denice_v62 as old


def test_codec_preserves_duplicate_summaries_and_class_order():
    x = np.zeros((64, 39), np.float32)
    x[0, :3] = [-0., 1e-8, -10.]
    labels = np.arange(len(x), dtype=np.int32) % 34
    payload = v.pack_means(x, labels)
    assert len(payload) < 160*len(x)
    bank, ids = v.unpack_means(payload)
    assert bank.tobytes() == x.tobytes()
    assert np.array_equal(ids, labels)
    assert v.unpack_means(v.pack_means([], []))[0].shape == (0, 39)


def test_threshold_support_precision_and_attack_budget():
    counts = np.zeros((3, len(v.GRID), 4))
    counts[0, 0] = [80, 60, 1000, 510]
    counts[0, 1] = [70, 55, 900, 500]
    counts[0, 2] = [60, 50, 500, 330]
    counts[1, 0] = [29, 29, 300, 300]
    counts[2, 0] = [85, 82, 220, 210]
    counts[2, 1] = [40, 40, 104, 103]
    mass = np.array([100, 100, 500, 100, 100, 300, 230])
    limits = v.select_limits(counts, mass)
    assert limits == pytest.approx([.10, 2., .10])


def test_only_supported_sources_move_and_t5_and_benign_survive():
    reference = np.array([6, 18, 24, 0, 1, 32, 25, 6, 12, 3])
    previous = reference.copy()
    previous[6:8] = 32
    votes = np.zeros((len(reference), 9))
    votes[:, 4:6] = [12, 32]
    votes[[0, 1, 2, 7, 9], 6] = .8
    votes[[3, 4, 8], 7] = .9
    votes[[5, 9], 8] = .95
    votes[6, 7] = .40
    votes[7, 1] = .97
    route, _, benign, protected = v.decide(votes, np.full(3,.6), reference, previous)
    assert route.tolist() == [2,2,4,5,0,5,5,2,2,0]
    assert np.flatnonzero(benign).tolist() == [9]
    assert np.flatnonzero(protected).tolist() == [6]
    # Disabled specialist cannot invent a task even with a confident vote.
    fallback = v.decide(votes, np.full(3,2.), reference, reference)
    assert np.array_equal(fallback[0], reference//6)


def test_t5_fallback_never_undoes_t2_and_requires_support_when_available():
    votes = np.zeros((4,9))
    votes[:,1] = [.3,.4,.4,.96]
    ref, previous = np.array([12,0,24,24]), np.full(4,32)
    assert v.decide(votes, np.full(3,2.), ref, previous)[0].tolist() == [2,5,5,4]
    assert v.decide(votes, np.full(3,.5), ref, previous)[0].tolist() == [2,0,4,4]


def test_local_counts_ignore_unseen_classes_and_preserve_v62(tmp_path):
    y = np.repeat([1,7,13,19,32], 200)
    x = np.repeat(y[:,None].astype('float32'), 39, axis=1)
    for cid in (0,1):
        np.savez(tmp_path / f'client_{cid}_train.npz', X_train=x, y_train=y)
    router, audit = v.build_router(tmp_path, [1,0], 24, 'cpu')
    forest = router.forest
    assert forest.local_fit == {} and not forest.populations
    assert audit['specialist_population'] == pytest.approx([0,400,400,400,0,0,400])
    assert audit['specialist_limits']['T5'] is None
    assert audit['specialist_limits']['T2'] is not None
    assert audit['specialist_limits']['BENIGN'] is not None
    controls, baseline = old.build_router(tmp_path, [0,1], 24, 'cpu')
    assert audit['v62_signature'] == baseline['signature']
    assert np.array_equal(controls.forest.evidence(x), forest.evidence63(x)[:, :4])
    for c, ref in zip(audit['clients'], baseline['clients']):
        assert c['v62_payload_bytes'] == ref['estimated_upload_bytes']+ref['estimated_download_bytes']
        assert c['estimated_upload_bytes'] > c['histogram_bytes'] > 0
    x[y==32] = 0
    np.savez(tmp_path / 'client_0_train.npz', X_train=x, y_train=y)
    assert audit['signature'] == v.build_router(tmp_path, [0,1], 24, 'cpu')[1]['signature']
    json.dumps(audit, allow_nan=False)


def test_paired_runs_scoped_experts_only_on_changed_routes(monkeypatch):
    model = torch.nn.Linear(39, 34)
    model.active_adapters = {}
    router = type('Router', (), {'forest': v.Specialist(34)})()
    router.forest.limits = np.full(3, .5)
    ref = np.array([6,24,0,1,32])
    monkeypatch.setattr(old, 'paired', lambda *a: (
        ref.copy(),ref//6,ref//6,np.zeros(5,bool),ref.copy(),np.zeros(5,int),ref.copy(),ref.copy()))
    votes = np.zeros((5,9))
    votes[:,4:6] = [13,32]
    votes[0,6] = votes[1,7] = votes[2,8] = .9
    calls = []
    def infer(native, x, tasks):
        calls.append(tasks.tolist())
        return tasks*6, np.ones(len(x), dtype=int)
    native, route, _, missing, pred, active, fused, old_pred, _, _ = v.paired(
        model, None, torch.zeros(5,39),34,router,votes,infer)
    assert calls == [[2,5]]
    assert np.array_equal(old_pred,ref)
    assert native.tolist() == [13,32,0,1,32]
    assert pred.tolist() == [12,30,1,1,32]
    assert fused.tolist() == [12,30,0,1,32]
    assert np.array_equal(pred//6, route)
    assert missing.tolist() == [True,True,False,False,False]


def test_notebook_preserves_v5_recovery_and_paired_exports():
    nb = json.loads((HERE / 'DENICE_V63_100_EVAL_KAGGLE.ipynb').read_bytes())
    cells = [''.join(c['source']) for c in nb['cells']]
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':
            compile(cells[i], 'kaggle', 'exec')
    ns = {}
    exec(cells[1],ns)
    assert ns['RECOVER_V5'] and ns['INPUT_VERSION']=='v5' and ns['TASKS']==[5]
    assert ns['ROUNDS']==[] and ns['INCLUDE_BOUNDARIES'] and ns['POLICY']=='specialist_guard'
    assert 'source_ref = "4d444b31' in cells[2] and '70ab07d8' in cells[2]
    assert 'denice_v63_' in cells[6] and 'v62_vs_v63_routes' in cells[6]
    assert 'v62_vs_v63_by_task' in cells[6] and 'router_cost_client_task' in cells[6]
