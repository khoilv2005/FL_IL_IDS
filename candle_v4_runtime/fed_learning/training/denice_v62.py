"""Paired V6.1 and V6.2 inference, with a forest fitted on TRAIN summaries."""
from collections import Counter
import time

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
import torch

from . import denice_v61 as prior


def _thresholds(counts, attack_mass, *, classes):
    """Columns are raw selected, raw correct, population selected, population correct."""
    limits = np.full(len(counts), 2., dtype=np.float32)
    for k, levels in enumerate(counts):
        for cutoff, (n, hits, mass, right) in zip(Forest.grid, levels):
            if classes:
                valid = n >= 25 and hits >= .80*n and right >= .90*mass
                if k == 1:
                    # Bound newly permitted attack -> BENIGN errors on TRAIN calibration.
                    valid &= attack_mass > 0 and mass - right <= .002*attack_mass
            else:
                valid = n >= 40 and hits >= .75*n and right >= .82*mass
            if valid and mass > 0:
                limits[k] = cutoff
                break
    return limits


class Forest:
    """Each participant contributes means, then sends calibration counts."""
    grid = np.array([.35, .45, .55, .65, .75, .85, .90, .95, .98], dtype=np.float32)

    def __init__(self, size):
        self.size = size
        self.tasks = (size + 5) // 6
        self.centres, self.labels = [], []
        self.contributed = Counter()
        self.populations = {}
        self.counts = np.zeros((self.tasks + size, len(self.grid), 4), dtype=np.float64)
        self.attacks = 0

    def collect(self, cid):
        def add(label, rows, population):
            means = prior._split_centres(rows, depth=5)
            self.centres.extend(means)
            self.labels.extend([label] * len(means))
            self.contributed[cid] += len(means)
            self.populations[cid, label] = population
        return add

    def fit(self):
        start = time.perf_counter()
        self.model = ExtraTreesClassifier(n_estimators=64, max_features='sqrt',
                                          random_state=42, n_jobs=1)
        self.model.fit(np.asarray(self.centres, dtype=np.float32), self.labels)
        self.fit_s = time.perf_counter() - start

    def evidence(self, x):
        # Keep memory bounded even for a full client shard.
        result = np.empty((len(x), 4), dtype=np.float32)
        for i in range(0, len(x), 8192):
            batch = np.asarray(x[i:i+8192], dtype=np.float32)
            votes = np.zeros((len(batch), self.size), dtype=np.float64)
            votes[:, self.model.classes_] = self.model.predict_proba(np.arcsinh(batch))
            task_votes = np.add.reduceat(votes, np.arange(0, self.size, 6), axis=1)
            result[i:i+len(batch)] = np.column_stack((
                task_votes.argmax(1), task_votes.max(1), votes.argmax(1), votes.max(1)))
        return result

    def accumulate(self, cid, rows):
        if not rows:
            return
        y = np.concatenate([np.full(len(x), k) for k, x in rows])
        weights = np.concatenate([np.full(len(x), self.populations[cid, k] / len(x)) for k, x in rows])
        self.attacks += sum(self.populations.pop((cid, k)) for k, _ in rows if k != 1)
        self.populations.pop((cid, 1), None)
        t, p, label, q = self.evidence(np.concatenate([x for _, x in rows])).T
        for offset, proposed, conf, truth in ((0, t, p, y // 6), (self.tasks, label, q, y)):
            for k in np.unique(proposed):
                ids = proposed == k
                chosen = conf[ids, None] >= self.grid
                right = chosen & (truth[ids, None] == k)
                self.counts[offset + int(k)] += np.column_stack((
                    chosen.sum(0), right.sum(0), weights[ids] @ chosen, weights[ids] @ right))

    def finish(self, audit, digest):
        self.task_min = _thresholds(self.counts[:self.tasks], self.attacks, classes=False)
        self.class_min = _thresholds(self.counts[self.tasks:], self.attacks, classes=True)
        for c in audit['clients']:
            n = self.contributed[c['client_id']]
            c['forest_centres'] = n
            # Idealised single exchange. Clients reconstruct the same forest locally.
            c['estimated_upload_bytes'] += 160*n + self.counts.nbytes + 8
            c['estimated_download_bytes'] += (160*len(self.labels) + self.task_min.nbytes
                                               + self.class_min.nbytes)
        digest.update(sklearn.__version__.encode())
        for a in (np.asarray(self.centres, dtype='<f4'), np.asarray(self.labels, dtype='<i4'),
                  self.counts, self.task_min, self.class_min, np.asarray([self.attacks], dtype='<i8')):
            digest.update(a.tobytes())
        def display(values):
            return [round(float(v), 3) if v <= 1 else None for v in values]
        audit.update(signature=digest.hexdigest(), sklearn=sklearn.__version__,
                     forest_centres=len(self.labels), forest_fit_s=self.fit_s,
                     forest_grid=display(self.grid), task_min=display(self.task_min),
                     class_min=display(self.class_min), attack_mass=self.attacks,
                     forest_counts=self.counts.tolist())
        self.centres.clear()
        self.labels.clear()

    def choose(self, evidence, routes, base, scores, reference):
        task, p, label, q = evidence.T
        task, label = task.astype(int), label.astype(int)
        # Detector probability is used only for a conservative veto. A client
        # with a single episode cannot establish a meaningful margin.
        confident = np.zeros(len(base), dtype=bool)
        if scores is not None and np.ndim(scores) == 2 and scores.shape[1] >= 2:
            top = np.partition(scores, -2, axis=1)[:, -2:]
            confident = (top[:, 1] - top[:, 0] >= .50) & (base == routes)
        change = (p >= self.task_min[task]) & (~confident | (p >= .85))
        strong = (q >= self.class_min[label]) & (label // 6 == task)
        # Protect a previously benign prediction from a weak attack vote.
        protect = (reference == 1) & (label != 1) & (~strong | (q < .95))
        selected = np.where((change | strong) & ~protect, task, routes)
        return selected, label, strong & ~protect


def build_router(data, ids, size, device):
    forest = Forest(size)
    router, audit = prior.build_router(data, ids, size, device, extension=forest)
    router.forest = forest
    return router, audit


@torch.no_grad()
def paired(model, detector, inputs, size, router, evidence, infer):
    """Evaluate identical inputs once for unchanged routes. No TEST labels."""
    native, previous, base, missing, scores = prior.predict(
        model, detector, inputs, size, router, evidence=True)
    reference, active = infer(native, inputs, previous)
    routes, hint, strong = router.forest.choose(evidence, previous, base, scores, reference)
    fused = reference.copy()
    idx = np.flatnonzero(routes != previous)
    if len(idx):
        subset = inputs.index_select(0, torch.as_tensor(idx, device=inputs.device))
        x = subset.to(next(model.parameters()).device)
        native[idx], missing[idx] = prior.classify(model, detector, x, size, routes[idx], hint[idx])
        fused[idx], active[idx] = infer(native[idx], subset, routes[idx])
    final = np.where(strong, hint, fused)
    return native, routes, base, missing, final, active, fused, reference
