"""V6.3. Paired evaluation with V6.2 and a TRAIN-only routing specialist."""
import time
import zlib

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
import torch

from . import denice_v61 as prior
from . import denice_v62 as baseline


def pack_means(x, y):
    """Lossless column-wise encoding of 39 float32 coordinates and an int32 ID."""
    bank = np.asarray(x, dtype='<f4').reshape(-1, 39)
    labels = np.asarray(y, dtype='<i4')
    if len(bank) != len(labels):
        raise ValueError('Mismatched prototype counts')
    raw = bank.T.tobytes() + labels.tobytes()
    return zlib.compress(raw, level=6)


def unpack_means(payload):
    raw = zlib.decompress(payload)
    n, tail = divmod(len(raw), 160)
    if tail:
        raise ValueError('Truncated mean bank')
    return (np.frombuffer(raw, '<f4', count=n*39).reshape(39, n).T.copy(),
            np.frombuffer(raw, '<i4', offset=n*156).copy())


def _groups(labels):
    # 0..5 are tasks, excluding BENIGN which has its own output.
    return np.where(labels == 1, 6, labels // 6)


TARGETS = (2, 5, 6)
NAMES = ('T2', 'T5', 'BENIGN')
GRID = np.array([.05, .10, .15, .20, .25, .30, .35, .40, .45, .50,
                 .55, .60, .65, .70, .75, .80, .85, .90, .95, .98], dtype=np.float32)


def select_limits(counts, population):
    """Maximise weighted F1 over fixed candidates subject to minimum precision."""
    limits = np.full(3, 2., dtype=np.float32)
    for i, target in enumerate(TARGETS):
        best = 0.
        for limit, (n, hits, mass, tp) in zip(GRID, counts[i]):
            if n < 30 or hits < 15 or mass <= 0 or tp <= 0:
                continue
            if target == 6:
                attacks = population[:6].sum()
                if attacks <= 0 or mass - tp > .0015*attacks or tp < .65*mass:
                    continue
            elif tp < .55*mass:
                continue
            f1 = 2*tp/(population[target] + mass)
            if f1 >= best:
                best, limits[i] = f1, limit
    return limits


class Specialist(baseline.Forest):
    """Reuse the original mean bank. Local raw rows only contribute leaf counts."""

    def __init__(self, size):
        super().__init__(size)
        self.local_fit = {}
        self.stats = np.zeros((3, len(GRID), 4), dtype=np.float64)
        self.mass = np.zeros(7, dtype=np.float64)
        self.payloads = {}
        self.leaf_costs = {}

    def collect(self, cid):
        add = super().collect(cid)
        self.local_fit[cid] = []
        def collect_class(label, rows, population):
            add(label, rows, population)
            self.local_fit[cid].append((label, rows, population))
        return collect_class

    def encode_prototypes(self, centres, labels, costs):
        # The small prototype bank and the deeper V6.2 bank retain their exact order.
        self.download = 0
        for x, y, key in ((centres, labels, 'centres'), (self.centres, self.labels, None)):
            start = 0
            for c in costs:
                cid = c['client_id']
                end = start + (c[key] if key else self.contributed[cid])
                packet = pack_means(x[start:end], y[start:end])
                self.payloads[cid] = self.payloads.get(cid, 0) + len(packet) + 4
                start = end
            packet = pack_means(x, y)
            restored, ids = unpack_means(packet)
            if start != len(y) or not np.array_equal(restored, x) or not np.array_equal(ids, y):
                raise ValueError('Summary codec changed the V6.2 inputs')
            self.download += len(packet) + 4

    def fit(self):
        super().fit()
        start = time.perf_counter()
        self.trees = ExtraTreesClassifier(n_estimators=32, max_leaf_nodes=256,
                                         max_features=12, random_state=63, n_jobs=1)
        self.trees.fit(np.asarray(self.centres, dtype=np.float32), _groups(np.asarray(self.labels)))
        # Assign a contiguous ID to each leaf across all trees.
        width = max(t.tree_.node_count for t in self.trees.estimators_)
        self.leaf_ids = np.full((self.trees.n_estimators, width), -1, dtype=np.int32)
        leaves = 0
        for i, tree in enumerate(self.trees.estimators_):
            mask = np.flatnonzero(tree.tree_.children_left == -1)
            self.leaf_ids[i, mask] = np.arange(leaves, leaves + len(mask))
            leaves += len(mask)
        totals = np.zeros((leaves, 7), dtype=np.float64)
        for cid in sorted(self.local_fit):
            tick = time.perf_counter()
            local = self.local_fit.pop(cid)
            hist = np.zeros_like(totals, dtype='<f4')
            if local:
                x = np.concatenate([rows for _, rows, _ in local])
                ids = self._leaves(x)
                pos = 0
                for k, rows, population in local:
                    group = 6 if k == 1 else k // 6
                    chosen = ids[pos:pos + len(rows)].ravel()
                    hist[:, group] += np.bincount(chosen, minlength=leaves)*(population / len(rows))
                    pos += len(rows)
            packet = zlib.compress(hist.tobytes())
            totals += np.frombuffer(zlib.decompress(packet), dtype='<f4').reshape(hist.shape)
            self.leaf_costs[cid] = (len(packet) + 4, time.perf_counter() - tick)
        probability = totals / totals.sum(axis=1, keepdims=True).clip(min=1)
        self.prob = np.asarray(probability[:, TARGETS], dtype='<f4')
        self.table_bytes = len(zlib.compress(self.prob.tobytes())) + 4
        self.specialist_s = time.perf_counter() - start

    def _leaves(self, transformed):
        return self.leaf_ids[np.arange(self.trees.n_estimators), self.trees.apply(transformed)]

    def scores(self, x):
        ids = self._leaves(np.arcsinh(np.asarray(x, dtype=np.float32)))
        return self.prob[ids].mean(axis=1)

    def accumulate(self, cid, rows):
        if rows:
            x = np.concatenate([v for _, v in rows])
            groups = _groups(np.concatenate([np.full(len(v), k) for k, v in rows]))
            weights = np.concatenate([np.full(len(v), self.populations[cid, k]/len(v))
                                      for k, v in rows])
            self.mass += np.bincount(groups, weights=weights, minlength=7)
            for i, score in enumerate(self.scores(x).T):
                selected = score[:, None] >= GRID
                right = selected & (groups[:, None] == TARGETS[i])
                self.stats[i] += np.column_stack((selected.sum(0), right.sum(0),
                                                   weights @ selected, weights @ right))
        super().accumulate(cid, rows)

    def finish(self, audit, digest):
        super().finish(audit, digest)
        audit['v62_signature'] = audit['signature']
        self.limits = select_limits(self.stats, self.mass)
        for row in audit['clients']:
            cid = row['client_id']
            up, down = row['estimated_upload_bytes'], row['estimated_download_bytes']
            hist_bytes, hist_s = self.leaf_costs[cid]
            row.update(v62_payload_bytes=up+down, histogram_bytes=hist_bytes, histogram_s=hist_s,
                       encoded_summary_upload_bytes=self.payloads[cid],
                       encoded_summary_download_bytes=self.download)
            row['estimated_upload_bytes'] = (up - 160*(row['centres']+row['forest_centres'])
                                             + self.payloads[cid] + hist_bytes
                                             + self.stats.nbytes + self.mass.nbytes)
            row['estimated_download_bytes'] = (down - 160*(audit['centres']+audit['forest_centres'])
                                               + self.download + self.table_bytes + self.limits.nbytes)
        for a in (self.prob, self.mass, self.stats, self.limits):
            digest.update(a.tobytes())
        audit.update(signature=digest.hexdigest(), specialist_s=self.specialist_s,
                     specialist_leaves=len(self.prob), leaf_download_bytes=self.table_bytes,
                     specialist_grid=GRID.tolist(), specialist_population=self.mass.tolist(),
                     specialist_counts=self.stats.tolist(),
                     specialist_limits={name: round(float(v), 3) if v <= 1 else None
                                        for name, v in zip(NAMES, self.limits)})

    def evidence63(self, x):
        """First four columns match the original V6.2 forest votes."""
        batch = np.asarray(x, dtype=np.float32)
        votes = np.zeros((len(batch), self.size), dtype=np.float64)
        votes[:, self.model.classes_] = self.model.predict_proba(np.arcsinh(batch))
        tasks = np.add.reduceat(votes, np.arange(0, self.size, 6), axis=1)
        columns = [tasks.argmax(1), tasks.max(1), votes.argmax(1), votes.max(1)]
        for start in (12, 30):
            block = votes[:, start:start+6]
            if block.shape[1]:
                columns.append(np.where(block.max(1)>0, start+block.argmax(1), -1))
            else:
                columns.append(np.full(len(x), -1))
        return np.column_stack((*columns, self.scores(batch))).astype(np.float32)


def build_router(data, ids, size, device):
    forest = Specialist(size)
    router, audit = prior.build_router(data, ids, size, device, extension=forest)
    router.forest = forest
    return router, audit


def decide(votes, limits, reference, previous):
    """Resolve mutually exclusive proposals, preserving V6.2 BENIGN and T5."""
    old = reference // 6
    route = old.copy()
    hint = np.full(len(old), -1, dtype=np.int64)
    p2, p5, benign = votes[:, 6:9].T
    # Recovery of a displaced T5 is restricted to the two competing groups.
    # When a calibrated T5 score exists, require corroborating evidence.
    # Without a usable cutoff only restore a weak, unconfirmed switch.
    support = ((p5 >= .5*limits[1]) if limits[1] <= 1 else
               ((votes[:, 1] < .65) & (votes[:, 3] < .50)))
    protect = ((previous // 6 == 5) & np.isin(old, [0, 4]) & (reference != 1)
               & (votes[:, 1] < .90) & support & (benign < limits[2]))
    route[protect] = 5
    hint[protect] = previous[protect]
    to2 = np.isin(old, [1, 3]) & (p2 >= limits[0]) & ~protect
    to5 = np.isin(old, [0, 4]) & (reference != 1) & (p5 >= limits[1]) & ~protect
    route[to2], hint[to2] = 2, votes[to2, 4].astype(int)
    route[to5], hint[to5] = 5, votes[to5, 5].astype(int)
    to_benign = ((benign >= limits[2]) & (benign > np.maximum(p2, p5))
                 & (reference != 1) & (old != 5) & ~protect)
    route[to_benign], hint[to_benign] = 0, 1
    return route, hint, to_benign, protect


@torch.no_grad()
def paired(model, detector, inputs, size, router, evidence, infer):
    native, old, base, missing, reference, active, fused, previous = baseline.paired(
        model, detector, inputs, size, router, evidence[:, :4], infer)
    routes, hint, benign, protect = decide(evidence, router.forest.limits, reference, previous)
    if np.any(routes*6 >= size) or np.any(reference//6 != old):
        raise ValueError('Inconsistent or unseen route')
    changed = np.flatnonzero(old != routes)
    predicted = reference.copy()
    if len(changed):
        subset = inputs.index_select(0, torch.as_tensor(changed, device=inputs.device))
        x = subset.to(next(model.parameters()).device)
        native[changed], missing[changed] = prior.classify(
            model, detector, x, size, routes[changed], hint[changed])
        fused[changed], active[changed] = infer(native[changed], subset, routes[changed])
        predicted[changed] = fused[changed]
    predicted[protect] = previous[protect]
    predicted[benign] = 1
    return native, routes, base, missing, predicted, active, fused, reference, protect, benign
