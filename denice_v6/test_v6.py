"""CPU regression tests. Run from the repository root with python -m pytest denice_v6."""
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "candle_v4_runtime"))
from fed_learning.training import candle_cost_log as cost
from fed_learning.training.candle_v4_bank import base_predictions, fuse_scoped
from fed_learning.training.candle_v5_round_snapshot import save_round_snapshot
from fed_learning.training.denice_v6 import VERSION, candidates


def test_gap_is_independent_of_task_count():
    for n in (2, 6):
        scores = np.zeros((2, n))
        scores[:, :2] = [[.9, .87], [.9, .75]]
        probs = np.exp(scores) / np.exp(scores).sum(1, keepdims=True)
        assert candidates([0, 0], probs, range(34)).tolist() == [[0, 1], [0, 0]]
    assert candidates([0], [[1, 0]], range(12)).tolist() == [[0, 0]]
    assert candidates([0], [[.5, .5]], range(6)).tolist() == [[0, 0]]
    assert candidates([2], None, range(18)).tolist() == [[2, 2]]
    with pytest.raises(ValueError):
        candidates([0], [[float("nan")]], range(6))


def test_experts_cannot_jump_outside_candidates_or_override_benign_weakly():
    native = np.array([1, 1, 2, 2, 2, 2])
    scores = np.array([[.75, .85, .99], [.2, .95, .99], [.1, .79, .99],
                       [.1, .81, .99], [.6, .99, .99], [.98, .99, .99]])
    args = (native, scores, [.5]*3, [3, 6, 12], np.array([0, 1, 2]))
    routes = np.array([[0, 1]]*4 + [[0, 0], [-1, -1]])
    y, count = fuse_scoped(*args, routes)
    assert y.tolist() == [1, 6, 2, 6, 3, 2]
    assert count.tolist() == [0, 1, 0, 1, 1, 0]
    assert fuse_scoped(*args, routes[:, 0])[0].tolist() == [3, 1, 2, 2, 3, 2]
    with pytest.raises(ValueError):
        fuse_scoped(*args, np.full_like(routes, 6))
    with pytest.raises(ValueError):
        fuse_scoped(*args, np.full_like(routes, -2))


def test_adapter_mask_uses_only_close_seen_tasks_and_restores_state():
    class Model(torch.nn.Module):
        num_classes = 18

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.active_adapters = {'old': 7}

        def get_context_activations_per_sample(self, x):
            return {'a': x}

        def set_active_context(self, episode):
            self.active_adapters = {'active': episode}

        def clear_active_adapters(self):
            self.active_adapters = {}

        def forward(self, x):
            out = torch.zeros(len(x), 18)
            out[:, 1], out[:, 7], out[:, 17] = 1, 3, 8
            return out

    detector = SimpleNamespace(
        episode_classes={0: range(6), 1: range(6,12)},
        binarize_layer_activations=lambda x: x['a'],
        predict_episodes_with_scores=lambda _: (np.array([0,0]), np.array([[.51,.49],[.8,.2]])))
    model = Model()
    inputs = torch.zeros(2,39)
    hard, _ = base_predictions(model, detector, inputs, list(range(12)), True)
    adaptive, routes = base_predictions(model, detector, inputs, list(range(12)), True, 'margin_top2')
    assert hard.tolist() == [1,1]
    assert adaptive.tolist() == [7,1]
    assert routes.tolist() == [[0,1],[0,0]]
    assert model.training and model.active_adapters == {'old': 7}
    no_router = SimpleNamespace(episode_classes={})
    pred, routes = base_predictions(model, no_router, inputs, list(range(12)), True, 'margin_top2')
    assert pred.tolist() == [7,7] and (routes == -1).all()


def test_round_zip_loadable_and_excludes_replay(tmp_path):
    service = SimpleNamespace(arms=('coverage',), boundary=[1, 3],
                              spec=dict(version=VERSION, input_sha256='abc'),
                              status={'coverage': {}})
    save_round_snapshot(tmp_path, 1, 3, {'num_clients':100}, [4],
                        {4: {'weights': torch.ones(3)}}, {4: {}}, service)
    f = tmp_path / 'round_inference_checkpoints/denice_v6_task_1_round_03.zip'
    with zipfile.ZipFile(f) as archive:
        assert archive.testzip() is None
        assert archive.getinfo('inference.pt').compress_type == zipfile.ZIP_DEFLATED
        with archive.open('inference.pt') as stream:
            state = torch.load(stream, map_location='cpu', weights_only=False)
        assert state['manifest'] == json.loads(archive.read('round_manifest.json'))
        assert state['manifest']['version'] == VERSION
        assert 'local_replay_states' not in state
    assert not list(f.parent.glob('*.partial'))


def test_cost_conservation(tmp_path):
    cost.PEER.clear()
    cost.packet('native_dense', 0, 1, 4096)
    cost.packet('expert_gradient', 1, 0, 25)
    cost.PEER[1]['router_refresh_s'] = 0.25
    cost.finish_round(tmp_path, 0, 0, [0, 1], {i: dict(train_time=.5) for i in range(2)},
                      .1, 25, 4096, .2)
    cost.summarize(tmp_path)
    with (tmp_path / 'cost_by_round/t00_r00_system.csv').open() as stream:
        row = next(csv.DictReader(stream))
    assert row['native_dense_tx_bytes'] == row['native_dense_rx_bytes'] == '4096'
    assert row['expert_gradient_tx_bytes'] == row['expert_gradient_rx_bytes'] == '25'
    assert float(row['router_refresh_s']) == .25
    assert not cost.PEER


def test_notebooks_and_metrics():
    for name in ('TRAIN', 'EVAL'):
        book = json.loads((HERE / f'DENICE_V6_100_{name}_KAGGLE.ipynb').read_bytes())
        for cell in book['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), name, 'exec')
    ns = dict(np=np)
    exec(''.join(book['cells'][5]['source']), ns)
    cm = np.array([[7, 2, 1], [3, 6, 1], [0, 2, 8]])
    m, _ = ns['classification_metrics'](cm)
    assert m['binary_fpr'] == .4
    assert m['attack_recall'] == .8
    assert m['accuracy'] == .7
    assert m['binary_accuracy'] == pytest.approx(22/30)
    assert ns['classification_metrics'](np.zeros((6,6),dtype=int))[0]['binary_fpr'] is None
    json.dumps(m, allow_nan=False)
