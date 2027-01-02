"""Post-training evaluation for the 34-class, six-task DENICE checkpoints.

Only the explicit oracle path consumes task labels. The optional prototype
router is fitted on TRAIN independently of the frozen client predictors.
"""
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from .denice_eval import _preserve_inference_state, _route_episodes_with_scores


def task_classes(task, size):
    """Published task partition, including the last four-class task."""
    if size not in (6, 12, 18, 24, 30, 34) or not 0 <= task * 6 < size:
        raise ValueError('Task outside the seen class partition')
    return list(range(task * 6, min(size, task * 6 + 6)))


def local_classes(detector, task, size):
    allowed = task_classes(task, size)
    local = getattr(detector, 'episode_classes', {}).get(task, ())
    return [label for label in allowed if label in local]


def _split_centres(x, depth=2):
    """Split local groups into means of at least four rows."""
    if len(x) < 4:
        return []
    groups = [x]
    for _ in range(depth):
        children = []
        for group in groups:
            axis = group.var(axis=0).argmax()
            if len(group) < 8 or np.ptp(group[:, axis]) == 0:
                children.append(group)
                continue
            order = group[:, axis].argsort(kind='stable')
            children.extend(np.array_split(group[order], 2))
        groups = children
    return [g.mean(axis=0) for g in groups]


def _local_summary(path, cid, size, *, extra=None):
    # Stable disjoint indices per class. No inferred labels from activation order.
    with np.load(path, allow_pickle=False) as src:
        y = src['y_train'].reshape(-1)
        x = src['X_train'].reshape(len(y), 39) if len(y) else np.empty((0, 39))
        if not np.isin(y, np.arange(34)).all():
            raise ValueError(f'Invalid TRAIN class IDs at client {cid}')
        centres, labels, calibration = [], [], []
        fit_count = 0
        for label in range(size):
            idx = np.flatnonzero(y == label)
            if len(idx) < 5:
                continue
            rng = np.random.default_rng([42, int(cid), label])
            chosen = rng.choice(idx, min(len(idx), 200), replace=False)
            rows = np.asarray(x[chosen], dtype=np.float32)
            if not np.isfinite(rows).all():
                raise ValueError(f'Non-finite TRAIN features at client {cid}')
            cut = len(rows) // 5
            calibration.append((label, rows[:cut].copy()))
            fit = np.arcsinh(rows[cut:])
            if extra is not None:
                extra(label, fit, len(idx))
            local = _split_centres(fit)
            centres.extend(local)
            labels.extend([label] * len(local))
            fit_count += len(fit)
    return centres, labels, calibration, fit_count


class PrototypeRouter:
    """Share class means in a common input space, never private encoder coordinates."""
    grid = np.array([0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.85], dtype=np.float32)

    def __init__(self, centres, labels, size, device):
        task_classes(0, size)
        self.size = size
        self.device = device
        self.ntasks = (size + 5) // 6
        self.labels = torch.as_tensor(labels, dtype=torch.long, device=device)
        bank = torch.as_tensor(np.asarray(centres), dtype=torch.float32, device=device)
        if (bank.shape != (len(labels), 39) or not len(labels)
                or not torch.isfinite(bank).all() or min(labels) < 0 or max(labels) >= size):
            raise ValueError('Invalid or empty prototype bank')
        self.scale = bank.std(dim=0, unbiased=False).clamp_min(0.05)
        self.bank = bank / self.scale
        self.thresholds = np.full(self.ntasks, 2., dtype=np.float32)

    @torch.no_grad()
    def propose(self, inputs):
        x = torch.as_tensor(inputs, dtype=torch.float32, device=self.device)
        dist = torch.cdist(torch.asinh(x) / self.scale, self.bank)
        best, index = dist.min(dim=1)
        labels = self.labels[index]
        # Measure separation from the closest *different* task.
        dist.masked_fill_((self.labels[None, :] // 6) == (labels[:, None] // 6), torch.inf)
        other = dist.amin(dim=1)
        gap = (1 - best / other.clamp_min(1e-8)).clamp(0, 1)
        gap = torch.where(torch.isfinite(other) & (other > 1e-8), gap, 0.)
        return labels.cpu().numpy(), gap.cpu().numpy()

    def calibration_counts(self, rows):
        counts = np.zeros((self.ntasks, len(self.grid), 2), dtype=np.int64)
        if not rows:
            return counts
        x = np.concatenate([v for _, v in rows])
        truth = np.concatenate([np.full(len(v), label // 6) for label, v in rows])
        labels, gap = self.propose(x)
        task = labels // 6
        for i in range(self.ntasks):
            selected = (task[:, None] == i) & (gap[:, None] >= self.grid)
            counts[i, :, 0] = selected.sum(axis=0)
            counts[i, :, 1] = selected[truth == i].sum(axis=0)
        return counts

    def calibrate(self, counts):
        # Prefer coverage subject to fixed support and precision requirements.
        # Insufficient evidence leaves that task on the original V5 route.
        self.thresholds.fill(2.)
        for i, levels in enumerate(counts):
            for cutoff, (n, hits) in zip(self.grid, levels):
                if n >= 50 and hits >= .85 * n:
                    self.thresholds[i] = cutoff
                    break


def build_router(data, ids, size, device, *, extension=None):
    """Offline simulation. Only class-labelled summaries and counts cross clients."""
    started = time.perf_counter()
    centres, labels, held, costs = [], [], {}, []
    for cid in sorted(ids):
        tick = time.perf_counter()
        path = Path(data) / f'client_{cid}_train.npz'
        extra = extension.collect(cid) if extension is not None else None
        local, classes, held[cid], fit_n = _local_summary(path, cid, size, extra=extra)
        centres.extend(local)
        labels.extend(classes)
        costs.append(dict(client_id=int(cid), fit_rows=fit_n,
                          calibration_rows=sum(len(x) for _, x in held[cid]),
                          centres=len(local), fit_s=time.perf_counter() - tick))
    router = PrototypeRouter(centres, labels, size, device)
    if extension is not None:
        if hasattr(extension, 'encode_prototypes'):
            extension.encode_prototypes(centres, labels, costs)
        extension.fit()
    total = np.zeros((router.ntasks, len(router.grid), 2), dtype=np.int64)
    # float32 x 39 plus one int32 label. Costs estimate a single summary
    # exchange and global distribution, not measured traffic of the V5 run.
    for row in costs:
        tick = time.perf_counter()
        rows = held.pop(row['client_id'])
        counts = router.calibration_counts(rows)
        if extension is not None:
            extension.accumulate(row['client_id'], rows)
        total += counts
        row.update(calibration_s=time.perf_counter() - tick,
                   estimated_upload_bytes=160 * row['centres'] + counts.nbytes,
                   estimated_download_bytes=160 * len(labels) + router.thresholds.nbytes)
    router.calibrate(total)
    digest = hashlib.sha256()
    for arr in (np.asarray(centres, dtype='<f4'), np.asarray(labels, dtype='<i4'),
                total, router.thresholds):
        digest.update(arr.tobytes())
    audit = dict(source='TRAIN only, post-hoc', signature=digest.hexdigest(),
                 seen_classes=size, centres=len(labels), clients=costs,
                 absent_classes=sorted(set(range(size)) - set(labels)),
                 grid=router.grid.tolist(), calibration_counts=total.tolist(),
                 thresholds=[float(v) if v <= 1 else None for v in router.thresholds],
                 wall_s=time.perf_counter() - started)
    if extension is not None:
        extension.finish(audit, digest)
        audit['wall_s'] = time.perf_counter() - started
    return router, audit


@torch.no_grad()
@_preserve_inference_state
def predict(model, detector, inputs, size, router=None, *, oracle_tasks=None, evidence=False):
    """Select one task, then apply only that task's adapter and class mask."""
    if oracle_tasks is not None and router is not None:
        raise ValueError('Oracle and prototype modes are separate')
    model.eval()
    x = inputs.to(next(model.parameters()).device)
    n = len(x)
    base = np.full(n, -1, dtype=np.int64)
    scores = None
    if getattr(detector, 'episode_classes', {}) and getattr(detector, 'activation_memory', {}):
        base, scores = _route_episodes_with_scores(model, x, detector)
        base = base.astype(np.int64)
    routes = base.copy()
    hint = np.full(n, -1, dtype=np.int64)
    if oracle_tasks is not None:
        routes = np.asarray(oracle_tasks, dtype=np.int64).copy()
    elif router is not None:
        if router.size != size:
            raise ValueError('Prototype bank from a different task boundary')
        hint, gap = router.propose(inputs)
        prefer = gap >= router.thresholds[hint // 6]
        routes[prefer] = hint[prefer] // 6
    if routes.shape != (n,) or (routes < 0).any() or (routes * 6 >= size).any():
        raise ValueError('No supported task route. Check the detector and checkpoint.')
    prediction, missing = classify(model, detector, x, size, routes, hint if router is not None else None)
    result = prediction, routes, base, missing
    return (*result, scores) if evidence else result


@torch.no_grad()
@_preserve_inference_state
def classify(model, detector, x, size, routes, hint):
    """Run adapters only for the supplied input-derived routes."""
    model.eval()
    n = len(x)
    prediction = np.empty(n, dtype=np.int64)
    missing = np.zeros(n, dtype=bool)
    for task in np.unique(routes):
        idx = np.flatnonzero(routes == task)
        local = local_classes(detector, int(task), size)
        if not local:
            missing[idx] = True
            if hint is not None:
                use = hint[idx] // 6 == task
                prediction[idx[use]] = hint[idx[use]]
                idx = idx[~use]
        if not len(idx):
            continue
        allowed = local or task_classes(int(task), size)
        model.set_active_context(int(task))
        logits = model(x.index_select(0, torch.as_tensor(idx, device=x.device)))
        best = logits[:, allowed].argmax(dim=1).cpu().numpy()
        prediction[idx] = np.asarray(allowed)[best]
    return prediction, missing
