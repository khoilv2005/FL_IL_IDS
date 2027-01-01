"""DENICE V6. The router sees inputs only, never TEST labels."""
import numpy as np

VERSION = 'denice_v6_margin_top2'
LEGACY = 'candle_v4_predicted_task_scoped_v5'
BENIGN = 1  # CICIoT2023, zero-based class_names.txt
COSINE_GAP = 0.05
SECONDARY_MIN = 0.80
BENIGN_OVERRIDE_MIN = 0.90


def candidates(primary, probabilities, seen_classes):
    """Keep the adapter's top-1 and optionally one close, supported alternative.

    The binary-cosine router returns softmax(cosine). Its log probability
    ratio gives the cosine gap independent of the number of tasks.
    """
    primary = np.asarray(primary, dtype=np.int64)
    result = np.column_stack((primary, primary))
    if probabilities is None:
        return result
    p = np.asarray(probabilities, dtype=np.float64)
    if (p.ndim != 2 or len(p) != len(primary) or not np.isfinite(p).all()
            or (p < 0).any() or (primary < 0).any() or (primary >= p.shape[1]).any()):
        raise ValueError('Invalid task probabilities')
    if p.shape[1] < 2:
        return result
    rows = np.arange(len(primary))
    other = p.copy()
    other[rows, primary] = 0
    other[:, ~np.isin(np.arange(p.shape[1]), np.asarray(seen_classes) // 6)] = 0
    second = other.argmax(1)
    best, runner = p[rows, primary], other[rows, second]
    close = (best > 0) & (runner > 0) & (runner >= best * np.exp(-COSINE_GAP))
    result[close, 1] = second[close]
    return result


def gated_scores(native, scores, classes, tasks, routes):
    """Tighten eligibility without weakening any expert's locked threshold."""
    routes = np.asarray(routes)
    if (routes.shape != (len(native), 2) or routes.dtype.kind not in 'iu'
            or ((routes < -1) | (routes > 5)).any()
            or np.any((routes[:, 0] == -1) & (routes[:, 1] != -1))):
        raise ValueError('Expected primary and secondary tasks per sample')
    if not np.array_equal(np.asarray(classes) // 6, tasks):
        raise ValueError('Expert class outside its task')
    primary = routes[:, :1] == tasks[None, :]
    secondary = routes[:, 1:] == tasks[None, :]
    eligible = primary | (secondary & (scores >= SECONDARY_MIN))
    protect = (np.asarray(native)[:, None] == BENIGN) & (np.asarray(classes) != BENIGN)
    eligible &= ~protect | (scores >= BENIGN_OVERRIDE_MIN)
    return np.where(eligible, scores, -1.)
