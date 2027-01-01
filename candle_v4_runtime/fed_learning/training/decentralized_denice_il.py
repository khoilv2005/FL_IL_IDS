"""Decentralized DeNICE-IL runner.

This wires Phase 3 of ``DeNICE_micro_adapter_implementation_plan.md`` into a
real no-server simulation:

- every client owns its DeNICE model and context detector;
- clients build NICE Context Capsules after local training;
- Dynamic-K context clustering forms collaboration groups;
- age-aware masked aggregation updates only compatible parameters;
- adapter parameters are averaged only when adapter ids/shapes match.

The runner is intentionally sequential for reproducibility and low complexity.
It is a protocol runner, not a central FedAvg server: the coordinator only
simulates communication rounds and writes artifacts.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import OrderedDict
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from fed_learning.clients.denice_client import normalize_denice_imbalance_config
from fed_learning.strategies.incremental.denice_replay import LocalReplay, ReplayConfig
from fed_learning.strategies.incremental.denice_der import DERReplay
from fed_learning.strategies.incremental.denice_variants import variant_config, preserve_local_mature
from fed_learning.strategies.incremental.denice_cgofed import (
    append_task_basis,
    collect_task_features,
    ensure_projection_state,
    project_peer_fc2_correction,
)
from fed_learning.strategies.incremental.denice_ewc import consolidate_ewc
from fed_learning.strategies.incremental.denice_classifier import classifier_config, fit_local_classifier
from fed_learning.strategies.decentralized.denice_transfer import transfer_config, select_peer_transfer
from fed_learning.strategies.incremental.denice_router_replay import router_replay_config, refresh_replay_router
from fed_learning.training.denice_retention import retention_summary
from fed_learning.strategies.incremental.denice_normalization import calibrate_plastic_bn, balanced_calibration_inputs
from fed_learning.strategies.incremental.denice_plasticity import (
    plasticity_config, capacity_plan, allocate_capacity, consolidate)
from fed_learning.data.incremental_loader import IncrementalDataLoader
from fed_learning.factories.client_factory import create_client, update_client_data
from fed_learning.models.denice_model import DeNICEModel
from fed_learning.servers.nice_server import (
    ContextDetector,
    build_pooled_context_detector,
)
from fed_learning.strategies.decentralized import (
    AggregationConfig,
    ClusteringConfig,
    SimilarityWeights,
    age_aware_aggregate,
    aggregate_adapters,
    aggregation_weights,
    build_context_capsule,
    collaboration_group,
    context_similarity,
    dynamic_ap_cluster,
    label_overlap,
    merge_neuron_ages,
)
from fed_learning.strategies.fed_incremental.nice import (
    increase_unit_ranks,
    update_freeze_masks,
)
from fed_learning.strategies.incremental import get_incremental_strategy
from fed_learning.strategies.incremental.denice_capacity import (
    CANCConfig,
    CapacityController,
    compute_capacity_state,
    compute_consumption,
)
from fed_learning.strategies.incremental.denice_novelty import NoveltyEstimator
from fed_learning.strategies.incremental.denice_recycling import (
    apply_graceful_recycling,
    revive_due_recycled_neurons,
)
from fed_learning.training.denice_eval import (
    evaluate_denice_ensemble,
    evaluate_denice_model,
)
from fed_learning.training.denice_delta_checkpoint import (
    cpu_client_model_states,
    save_delta_round_checkpoint,
    save_task_base_checkpoint,
    update_checkpoint_index,
)
from fed_learning.training.denice_usage import compute_adapter_usage
from fed_learning.training.denice_checkpoint_archive import compress_checkpoint, seal_task_archive, storage_guard
from fed_learning.training.candle_v5_round_snapshot import save_round_snapshot
from fed_learning.training.checkpoint_state import (
    CHECKPOINT_SCHEMA_VERSION,
    restore_denice_state,
    restore_context_detector,
    snapshot_denice_state,
)
from fed_learning.training.local_task_loop import (
    _update_local_nice_context_memory,
)
from fed_learning.training.task_loop import _resolve_output_dir
from fed_learning.utils.seed import set_seed


DENICE_CONTINUATION_SCHEMA_VERSION = 1
DENICE_CONTINUATION_TYPE = "denice_decentralized_continuation"


def _split_local_validation(X, y, fraction, seed):
    if not 0 <= fraction < 1:
        raise ValueError('denice_validation_fraction must be in [0, 1).')
    generator = torch.Generator().manual_seed(int(seed))
    indices = []
    for label in torch.unique(y):
        rows = torch.nonzero(y == label, as_tuple=False).flatten()
        take = min(len(rows) - 1, max(1, int(len(rows) * fraction))) if fraction and len(rows) > 1 else 0
        if take:
            indices.extend(rows[torch.randperm(len(rows), generator=generator)[:take]].tolist())
    keep = torch.ones(len(y), dtype=torch.bool)
    keep[indices] = False
    return X[keep], y[keep], X[indices], y[indices]


def _state_dict(model: torch.nn.Module) -> "OrderedDict[str, torch.Tensor]":
    return OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())

def _cpu_state_dict(model: torch.nn.Module) -> "OrderedDict[str, torch.Tensor]":
    return OrderedDict(
        (k, v.detach().cpu().clone()) for k, v in model.state_dict().items()
    )

def _json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, OrderedDict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return value

def _write_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, indent=2, default=str)


def _append_jsonl(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(_json_safe(payload), separators=(",", ":"), default=str))
        f.write("\n")

def _count_histogram(y: torch.Tensor) -> Dict[int, int]:
    if y is None or len(y) == 0:
        return {}
    labels, counts = torch.unique(y.detach().cpu(), return_counts=True)
    return {int(c): int(n.item()) for c, n in zip(labels, counts)}


def _stratified_limit_client_task_data(
    X: torch.Tensor, y: torch.Tensor, max_samples: Optional[int], *, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Limit a debug/smoke client task without erasing rare local classes.

    The normal full run passes ``None`` and is unchanged.  A uniform random
    prefix on strongly non-IID intrusion labels can omit a whole task class,
    making a router-memory smoke test diagnose sampling noise instead of
    routing.  This deterministic allocation gives every locally present class
    a fair share before filling any remainder.
    """
    if max_samples is None or len(y) <= int(max_samples):
        return X, y
    limit = max(1, int(max_samples))
    labels = sorted(int(label) for label in torch.unique(y.detach().cpu()).tolist())
    if not labels:
        return X[:0], y[:0]
    generator = torch.Generator().manual_seed(int(seed))
    base, remainder = divmod(limit, len(labels))
    chosen: List[torch.Tensor] = []
    leftovers: List[torch.Tensor] = []
    for position, label in enumerate(labels):
        candidates = torch.nonzero(y.detach().cpu() == label, as_tuple=False).flatten()
        shuffled = candidates[torch.randperm(len(candidates), generator=generator)]
        quota = min(len(shuffled), base + (1 if position < remainder else 0))
        chosen.append(shuffled[:quota])
        leftovers.append(shuffled[quota:])
    selected = torch.cat(chosen) if chosen else torch.empty(0, dtype=torch.long)
    missing = limit - int(len(selected))
    if missing > 0:
        remaining = torch.cat(leftovers) if leftovers else torch.empty(0, dtype=torch.long)
        if len(remaining):
            remaining = remaining[torch.randperm(len(remaining), generator=generator)]
            selected = torch.cat([selected, remaining[:missing]])
    selected = selected[torch.randperm(len(selected), generator=generator)]
    return X[selected], y[selected]

def _param_max_abs_diff(
    left: "OrderedDict[str, torch.Tensor]",
    right: "OrderedDict[str, torch.Tensor]",
) -> float:
    max_diff = 0.0
    for key, value in left.items():
        other = right.get(key)
        if other is None or other.shape != value.shape:
            continue
        diff = (value.detach().cpu() - other.detach().cpu()).abs().max().item()
        max_diff = max(max_diff, float(diff))
    return max_diff

def _capacity_debug(model: DeNICEModel) -> Dict[str, Dict[str, float]]:
    return compute_capacity_state(model)


def _enforce_minimum_free_capacity(
    model: DeNICEModel,
    task_start_ages: Optional[Dict[str, np.ndarray]],
    minimum_free_ratio: float,
) -> Dict[str, int]:
    """Keep a deterministic reserve from neurons selected in the current task.

    NICE promotes all rank-1 units at task end.  In the decentralized setting
    that can leave no plastic capacity after the very first task, before CANC
    or adapters have a chance to react.  Only units that were free at the
    start of this task and remain learners are released back to free; mature
    knowledge from earlier tasks is never reopened.
    """
    if getattr(model, 'fixed_task_allocation', False):
        return {}  # Reserve is allocated before optimization, never reclaimed by index.
    ratio = float(minimum_free_ratio)
    if ratio <= 0.0 or not task_start_ages:
        return {}
    released: Dict[str, int] = {}
    for layer, start in task_start_ages.items():
        ranks = getattr(model, "unit_ranks", {}).get(layer)
        start = np.asarray(start)
        if ranks is None or np.asarray(ranks).shape != start.shape:
            continue
        required_free = int(np.ceil(ratio * len(ranks)))
        deficit = required_free - int((ranks == 0).sum())
        if deficit <= 0:
            continue
        eligible = np.flatnonzero((ranks == 1) & (start == 0))
        if not len(eligible):
            continue
        chosen = eligible[:deficit]
        ranks[chosen] = 0
        released[layer] = int(len(chosen))
    return released

def _round_float_stats(values: List[float]) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in values if np.isfinite(float(v))]
    if not clean:
        return {"min": None, "mean": None, "max": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "min": float(arr.min()),
        "mean": float(arr.mean()),
        "max": float(arr.max()),
    }


def _effective_cluster_assignment(
    cluster_result: Dict[str, Any],
    client_ids: List[int],
    previous_valid_cluster: Optional[Dict[str, Any]] = None,
    invalid_policy: str = "previous_valid_or_self_only",
) -> Tuple[np.ndarray, Optional[np.ndarray], str, Optional[str], Optional[Dict[str, Any]]]:
    """Resolve a safe collaboration assignment from a raw AP result.

    AP's ``valid`` flag is a control-flow signal, not merely diagnostic data.
    When a round is invalid, reusing labels is safe only when they were fitted
    for exactly the same ordered client set. Otherwise each client remains in
    a singleton group, avoiding invalid neighbor aggregation and age transfer.
    """
    raw_labels = np.asarray(cluster_result["labels"], dtype=np.int64)
    if raw_labels.shape != (len(client_ids),):
        raise ValueError("cluster labels must align with client_ids")

    if bool(cluster_result.get("valid", False)):
        next_state = {
            "client_ids": tuple(int(cid) for cid in client_ids),
            "labels": raw_labels.copy(),
        }
        return raw_labels, cluster_result.get("edges"), "raw_valid", None, next_state

    policy = str(invalid_policy or "previous_valid_or_self_only").lower()
    if policy not in {"previous_valid_or_self_only", "self_only"}:
        raise ValueError(f"Unsupported invalid cluster policy: {invalid_policy}")

    if policy == "previous_valid_or_self_only" and previous_valid_cluster is not None:
        previous_ids = tuple(int(cid) for cid in previous_valid_cluster.get("client_ids", ()))
        previous_labels = np.asarray(previous_valid_cluster.get("labels", []), dtype=np.int64)
        if previous_ids == tuple(int(cid) for cid in client_ids) and previous_labels.shape == raw_labels.shape:
            return (
                previous_labels.copy(),
                None,
                "previous_valid",
                "raw_cluster_invalid_reused_previous_valid_labels",
                previous_valid_cluster,
            )

    return (
        np.arange(len(client_ids), dtype=np.int64),
        None,
        "self_only",
        "raw_cluster_invalid_without_compatible_previous_valid_labels",
        previous_valid_cluster,
    )


def _update_collaboration_guard(
    cluster_summary: Dict[str, Any],
    active_client_count: int,
    previous_streak: int,
    config: Dict[str, Any],
) -> Tuple[Dict[str, Any], int]:
    """Track and optionally fail fast when decentralized sharing disappears."""
    mode = str(config.get("denice_collaboration_guard_mode", "warn")).lower()
    if mode not in {"off", "warn", "error"}:
        raise ValueError(
            "denice_collaboration_guard_mode must be 'off', 'warn', or 'error'"
        )
    max_streak = max(
        1, int(config.get("denice_max_consecutive_self_only_rounds", 2))
    )
    min_mean_peer_alpha = max(
        0.0, float(config.get("denice_min_mean_peer_alpha", 0.0))
    )
    effective_k = int(cluster_summary.get("effective_K_t", active_client_count))
    group_stats = cluster_summary.get("group_size_stats", {}) or {}
    peer_stats = cluster_summary.get("peer_alpha_sum_stats", {}) or {}
    group_mean = float(group_stats.get("mean") or 0.0)
    peer_mean = float(peer_stats.get("mean") or 0.0)
    peer_max = float(peer_stats.get("max") or 0.0)
    peer_clients = int(cluster_summary.get("peer_aggregated_client_count", 0))

    checks = {
        "effective_k_below_active_clients": effective_k < int(active_client_count),
        "mean_group_size_above_one": group_mean > 1.0,
        "has_positive_peer_weight": peer_clients > 0 and peer_max > 0.0,
        "mean_peer_alpha_above_threshold": peer_mean > min_mean_peer_alpha,
    }
    collaboration_required = int(active_client_count) > 1
    collapsed = collaboration_required and not all(checks.values())
    streak = int(previous_streak) + 1 if collapsed else 0
    triggered = mode == "error" and collapsed and streak >= max_streak
    guard = {
        "mode": mode,
        "collapsed": bool(collapsed),
        "triggered": bool(triggered),
        "consecutive_self_only_rounds": int(streak),
        "max_consecutive_self_only_rounds": int(max_streak),
        "min_mean_peer_alpha": float(min_mean_peer_alpha),
        "active_client_count": int(active_client_count),
        "effective_K_t": int(effective_k),
        "mean_group_size": float(group_mean),
        "mean_peer_alpha": float(peer_mean),
        "max_peer_alpha": float(peer_max),
        "peer_aggregated_client_count": int(peer_clients),
        "checks": checks,
        "failed_checks": [name for name, passed in checks.items() if not passed],
    }
    return guard, streak


def _bootstrap_source_client(
    models: Dict[int, DeNICEModel],
    context_detectors: Dict[int, ContextDetector],
    exclude_client: Optional[int] = None,
) -> Optional[int]:
    """Choose a deterministic current representative for a late joiner.

    More covered contexts are preferred; remaining ties prefer a model with
    more free capacity and finally the smallest id for reproducibility.
    """
    if not models:
        return None

    def score(cid: int) -> Tuple[int, int, float, int]:
        detector = context_detectors.get(int(cid))
        covered = {
            int(label)
            for labels in getattr(detector, "episode_classes", {}).values()
            for label in labels
        }
        capacity = _capacity_debug(models[cid])
        free = float(np.mean([v["rho0"] for v in capacity.values()])) if capacity else 0.0
        return (len(covered), len(getattr(detector, "episode_classes", {})), free, -int(cid))

    candidates = [int(cid) for cid in models if int(cid) != exclude_client]
    return max(candidates, key=score) if candidates else None


def _bootstrap_denice_model(
    source_model: DeNICEModel,
    config: Dict[str, Any],
    device: torch.device,
) -> DeNICEModel:
    """Clone a compatible DeNICE representative, including adapter structure."""
    if getattr(source_model,'appliance_guarded_head_entries',None):
        # Receiver-bound packets cannot silently become another client's
        # installed capabilities through representative bootstrap.
        import copy
        from appliance.guarded_head import put_head
        source_model=copy.deepcopy(source_model)
        for cid,entry in source_model.appliance_guarded_head_entries.items():
            put_head(source_model,int(cid),entry['backup'])
        update_freeze_masks(source_model)
        delattr(source_model,'appliance_guarded_head_entries')
        if hasattr(source_model,'imported_registry'):delattr(source_model,'imported_registry')
    model = _make_model(config, device)
    # A state_dict clone alone reopens pruned connections. Bootstrap must use
    # the same complete model-state contract as checkpoint continuation.
    restore_denice_state(model, None, snapshot_denice_state(source_model))
    # Receiver-local class summaries are not participation evidence for a late joiner.
    if hasattr(model,'appliance_mature_profile_state'):
        delattr(model,'appliance_mature_profile_state')
    # Owned BASE support belongs to the originating client, not a clone.
    if hasattr(model,'appliance_base_support_moment_state'):
        delattr(model,'appliance_base_support_moment_state')
    if hasattr(model,'appliance_base_sketch_shield_state'):
        delattr(model,'appliance_base_sketch_shield_state')
    if hasattr(model,'appliance_runtime_scope'):
        delattr(model,'appliance_runtime_scope')
    if hasattr(model,'appliance_imported_profile_state'):
        delattr(model,'appliance_imported_profile_state')
    model.local_classifier = None  # A new client must fit only its own head.
    model.elastic_state = {}  # Consolidation anchors belong to the donor's local history.
    model.ewc_state = {}
    # Subspace protection is private to the donor's local history. A newly
    # bootstrapped client must collect its own task basis before thawing mature rows.
    model.cgofed_projection_state = {
        "schema_version": 1, "completed_local_tasks": 0, "tasks": []
    }
    model.load_state_dict(_state_dict(source_model), strict=True)
    update_freeze_masks(model)
    if hasattr(model, "freeze_bn_for_mature"):
        model.freeze_bn_for_mature()
    model.clear_active_adapters()
    return model.to(device)


def _catch_up_rejoining_model(
    target_model: DeNICEModel,
    source_model: DeNICEModel,
    device: torch.device,
) -> float:
    """Synchronize only target-plastic parameters from a current representative."""
    for source_key, meta in source_model.get_adapter_registry_state().items():
        if source_key not in target_model.adapters:
            key = target_model.add_adapter(
                int(meta["context_id"]),
                str(meta["layer_name"]),
                rank=int(meta["rank"]),
                set_active=False,
                mode=meta.get('mode', 'legacy_output'),
                architecture_version=meta.get('architecture_version', 1),
            )
            for attribute in ('adapter_input_masks', 'adapter_output_masks'):
                source_masks = getattr(source_model, attribute)
                if source_key in source_masks:
                    getattr(target_model, attribute)[key] = source_masks[source_key].clone()
    before = _state_dict(target_model)
    source = _state_dict(source_model)
    updated = age_aware_aggregate(
        before,
        target_model.get_neuron_ages_state(),
        [_delta_to_target(before, source)],
        np.asarray([1.0]),
        AggregationConfig(eta=1.0, protect_mature=True),
    )
    target_model.load_state_dict(updated, strict=False)
    target_model.clear_active_adapters()
    target_model.to(device)
    return _param_max_abs_diff(before, updated)

def _select_eval_clients(
    client_ids: List[int],
    max_clients: Optional[int],
    context_detectors: Optional[Dict[int, ContextDetector]] = None,
    seen_classes: Optional[List[int]] = None,
    require_full_coverage: bool = True,
) -> List[int]:
    ordered = list(client_ids)
    if context_detectors is not None and seen_classes is not None:
        required = {int(c) for c in seen_classes}

        def coverage(cid: int) -> float:
            detector = context_detectors.get(int(cid))
            episode_classes = getattr(detector, "episode_classes", {}) if detector else {}
            known = {
                int(cls_id)
                for classes in episode_classes.values()
                for cls_id in classes
            }
            if not required:
                return 1.0
            return len(required & known) / max(1, len(required))

        full = [cid for cid in ordered if coverage(cid) >= 1.0]
        partial = sorted(
            [cid for cid in ordered if cid not in full],
            key=lambda cid: (-coverage(cid), int(cid)),
        )
        ordered = full if require_full_coverage and full else [*full, *partial]
    if max_clients is None or int(max_clients) <= 0:
        return ordered
    return ordered[: int(max_clients)]

def _limit_eval_samples(
    X: torch.Tensor,
    y: torch.Tensor,
    max_samples: Optional[int],
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    total = int(len(y))
    if max_samples is None or int(max_samples) <= 0 or total <= int(max_samples):
        return X, y, {"limited": False, "total": total, "used": total}
    used = int(max_samples)
    generator = torch.Generator().manual_seed(int(seed))
    labels = torch.unique(y.detach().cpu(), sorted=True)
    # Keep the fast diagnostic representative of every class instead of
    # letting a random prefix hide late/rare incremental-task classes.
    per_class = used // max(1, len(labels))
    selected_by_class: Dict[int, int] = {}
    available_by_class: Dict[int, torch.Tensor] = {}
    selected_chunks: List[torch.Tensor] = []
    for label in labels.tolist():
        class_idx = torch.nonzero(y.detach().cpu() == label, as_tuple=False).flatten()
        class_idx = class_idx[torch.randperm(len(class_idx), generator=generator)]
        available_by_class[int(label)] = class_idx
        take = min(per_class, len(class_idx))
        selected_by_class[int(label)] = int(take)
        if take:
            selected_chunks.append(class_idx[:take])
    remaining = used - sum(selected_by_class.values())
    # Distribute the remainder round-robin across classes with unused samples.
    while remaining > 0:
        progressed = False
        for label in labels.tolist():
            label = int(label)
            class_idx = available_by_class[label]
            if selected_by_class[label] >= len(class_idx):
                continue
            chosen = class_idx[selected_by_class[label]]
            selected_chunks.append(chosen.reshape(1))
            selected_by_class[label] += 1
            remaining -= 1
            progressed = True
            if remaining == 0:
                break
        if not progressed:
            break
    idx = torch.cat(selected_chunks)
    idx = idx[torch.randperm(len(idx), generator=generator)]
    return X[idx], y[idx], {"limited": True, "total": total, "used": used}


class _IndexedEvalFeatures:
    """Materialize only one inference batch from a shared full-test tensor."""
    def __init__(self,data,indices):
        self.data=data
        self.indices=indices
        self.shape=(len(indices),*data.shape[1:])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self,item):
        indices=self.indices[item].to(self.data.device)
        return self.data[indices]


def _partition_test_data_by_client(
    X: torch.Tensor,
    y: torch.Tensor,
    client_ids: List[int],
    seed: int,
    lazy_features: bool = False,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[str, Any]]:
    """Create deterministic, disjoint, approximately class-balanced test shards."""
    ordered_clients = list(dict.fromkeys(int(cid) for cid in client_ids))
    if not ordered_clients:
        return {}, {
            "strategy": "global_test_class_stratified_disjoint_shards",
            "seed": int(seed),
            "global_test_sample_count": int(len(y)),
            "client_count": 0,
            "per_client_sample_count": {},
            "per_client_class_counts": {},
        }

    labels = y.detach().cpu().long().reshape(-1)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    assignments: Dict[int, List[torch.Tensor]] = {
        cid: [] for cid in ordered_clients
    }
    class_counts: Dict[int, Dict[int, int]] = {
        cid: {} for cid in ordered_clients
    }
    offset = 0
    for label in torch.unique(labels, sorted=True).tolist():
        indices = torch.nonzero(labels == int(label), as_tuple=False).flatten()
        indices = indices[torch.randperm(len(indices), generator=generator)]
        # Same round-robin assignment/order as the original implementation,
        # without constructing a Python Tensor object for every test row.
        for position,cid in enumerate(ordered_clients):
            first=(position-offset)%len(ordered_clients)
            selected=indices[first::len(ordered_clients)]
            if selected.numel():
                assignments[cid].append(selected)
                class_counts[cid][int(label)]=int(selected.numel())
        offset = (offset + len(indices)) % len(ordered_clients)

    shards: Dict[int, Dict[str, torch.Tensor]] = {}
    sample_counts: Dict[str, int] = {}
    for cid in ordered_clients:
        indices = (
            torch.cat(assignments[cid])
            if assignments[cid]
            else torch.empty(0, dtype=torch.long)
        )
        if indices.numel():
            indices = indices[torch.randperm(len(indices), generator=generator)]
        shards[cid] = {
            "X_test": _IndexedEvalFeatures(X,indices) if lazy_features else X.index_select(0, indices.to(X.device)),
            "y_test": y.index_select(0, indices.to(y.device)),
        }
        sample_counts[str(cid)] = int(indices.numel())

    audit = {
        "strategy": "global_test_class_stratified_disjoint_shards",
        "seed": int(seed),
        "global_test_sample_count": int(len(y)),
        "client_count": int(len(ordered_clients)),
        "lazy_feature_shards": bool(lazy_features),
        "assigned_row_count": sum(sample_counts.values()),
        "all_rows_assigned_once": sum(sample_counts.values()) == len(y),
        "per_client_sample_count": sample_counts,
        "per_client_class_counts": {
            str(cid): {str(label): int(count) for label, count in sorted(class_counts[cid].items())}
            for cid in ordered_clients
        },
    }
    if not audit['all_rows_assigned_once']:
        raise RuntimeError('Client partition did not cover the full supplied evaluation set')
    return shards, audit


def _should_run_post_task_eval(
    task_id: int,
    config: Dict[str, Any],
    last_task_id: Optional[int] = None,
) -> bool:
    """Return whether this task is selected for the lightweight post-task eval.

    ``denice_eval_final_task_only`` restricts this pass to the final task.
    ``denice_post_task_eval_tasks`` is optional so existing experiments retain
    their previous behaviour.  An empty list explicitly disables every
    post-task evaluation; a non-empty list restricts it to those task IDs.
    """
    if config.get("denice_eval_final_task_only", False):
        return last_task_id is not None and int(task_id) == int(last_task_id)
    selected_tasks = config.get("denice_post_task_eval_tasks")
    if selected_tasks is None:
        return True
    return int(task_id) in {int(value) for value in selected_tasks}


def _router_update_schedule(config: Dict[str, Any]) -> str:
    schedule = str(config.get("denice_router_update_schedule", "every_round")).lower()
    if schedule not in {"every_round", "task_end"}:
        raise ValueError(
            "denice_router_update_schedule must be 'every_round' or 'task_end'"
        )
    return schedule


def _should_update_local_router_context(round_id: int, schedule: str) -> bool:
    return str(schedule).lower() == "every_round" or int(round_id) == 0


def _should_refresh_router_after_aggregation(
    round_id: int,
    rounds_per_task: int,
    eval_every: int,
    schedule: str,
) -> bool:
    is_final_round = int(round_id) == int(rounds_per_task) - 1
    is_mid_eval_round = (
        not is_final_round and (int(round_id) + 1) % max(1, int(eval_every)) == 0
    )
    return (
        str(schedule).lower() == "every_round"
        or is_final_round
        or is_mid_eval_round
    )

def _sample_reference_with_labels(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    classes: List[int],
    per_class: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a small labeled reference set for capsule prototypes."""
    if X_train is None or y_train is None or len(y_train) == 0:
        return torch.empty(0), torch.empty(0, dtype=torch.long)
    y_cpu = y_train.detach().cpu()
    x_chunks = []
    y_chunks = []
    for cls_id in classes:
        idx = torch.nonzero(y_cpu == int(cls_id), as_tuple=False).flatten()
        if len(idx) == 0:
            continue
        take = min(max(1, int(per_class)), len(idx))
        selected = idx[torch.randperm(len(idx))[:take]]
        x_chunks.append(X_train[selected].detach().cpu())
        y_chunks.append(y_train[selected].detach().cpu())
    if not x_chunks:
        return torch.empty(0), torch.empty(0, dtype=torch.long)
    return torch.cat(x_chunks, dim=0).to(device), torch.cat(y_chunks, dim=0).to(device)


def _delta_to_target(
    target: "OrderedDict[str, torch.Tensor]",
    neighbor: "OrderedDict[str, torch.Tensor]",
) -> "OrderedDict[str, torch.Tensor]":
    delta = OrderedDict()
    for key, value in target.items():
        other = neighbor.get(key)
        if other is None or other.shape != value.shape:
            continue
        delta[key] = other.to(value.device) - value
    return delta


def _label_histogram(y: torch.Tensor) -> Dict[int, float]:
    if y is None or len(y) == 0:
        return {}
    labels, counts = torch.unique(y.detach().cpu(), return_counts=True)
    total = float(counts.sum().item())
    if total <= 0:
        return {}
    return {int(c): float(n.item() / total) for c, n in zip(labels, counts)}

def _cosine_distance_to_centroid(vectors: Dict[int, np.ndarray]) -> Dict[int, float]:
    """Cosine distance from each vector to the group centroid."""
    if not vectors:
        return {}
    width = max(int(np.asarray(v).size) for v in vectors.values())
    if width <= 0:
        return {int(k): 0.0 for k in vectors}
    rows = {}
    for cid, vec in vectors.items():
        arr = np.asarray(vec, dtype=np.float64).ravel()
        if arr.size < width:
            arr = np.pad(arr, (0, width - arr.size))
        rows[int(cid)] = arr
    centroid = np.mean(np.stack(list(rows.values()), axis=0), axis=0)
    centroid_norm = float(np.linalg.norm(centroid))
    distances: Dict[int, float] = {}
    for cid, arr in rows.items():
        denom = float(np.linalg.norm(arr)) * centroid_norm
        if denom <= 1e-12:
            distances[int(cid)] = 0.0
        else:
            distances[int(cid)] = float(1.0 - np.dot(arr, centroid) / denom)
    return distances


def _seen_classes(data_loader: IncrementalDataLoader, task_id: int) -> List[int]:
    seen: List[int] = []
    for tid in range(task_id + 1):
        seen.extend(int(c) for c in data_loader.get_task_classes(tid))
    return sorted(set(seen))

def _round_checkpoint_path(output_dir: str, task_id: int, round_id: int) -> str:
    return os.path.join(output_dir, f"checkpoint_task_{task_id}_round_{round_id}.pt")

def _base_checkpoint_path(output_dir: str, task_id: int) -> str:
    return os.path.join(output_dir, f"checkpoint_task_{task_id}_base.pt")

def _client_algorithm_states(
    client_ids: List[int],
    models: Dict[int, DeNICEModel],
    context_detectors: Dict[int, ContextDetector],
) -> Dict[int, Dict[str, Any]]:
    return {
        int(cid): snapshot_denice_state(models[cid], context_detectors.get(cid))
        for cid in client_ids
    }

def _adapter_states(model: DeNICEModel, full_state=None) -> Dict[str, "OrderedDict[str, torch.Tensor]"]:
    return {
        key: OrderedDict((k, (v if full_state is None else full_state[f'adapters.{key}.{k}']).detach().clone())
                         for k, v in adapter.state_dict().items())
        for key, adapter in getattr(model, "adapters", {}).items()
    }

def _inject_adapter_states(
    full_state: "OrderedDict[str, torch.Tensor]",
    adapter_states: Dict[str, "OrderedDict[str, torch.Tensor]"],
) -> None:
    for adapter_id, state in adapter_states.items():
        for name, value in state.items():
            full_state[f"adapters.{adapter_id}.{name}"] = value.detach().clone()

def _save_round_artifacts(
    *,
    output_dir: str,
    task_id: int,
    round_id: int,
    client_ids: List[int],
    models: Dict[int, DeNICEModel],
    context_detectors: Dict[int, ContextDetector],
    capsules: Dict[int, Any],
    cluster_summary: Dict[str, Any],
    adapter_usage: Dict[int, Dict[str, Any]],
    config: Dict[str, Any],
    seen_classes: List[int],
    round_record: Dict[str, Any],
    save_checkpoint: bool,
) -> None:
    _write_json(
        os.path.join(output_dir, f"context_capsule_task_{task_id}_round_{round_id}.json"),
        {"task": task_id, "round": round_id, "clients": capsules},
    )
    _write_json(
        os.path.join(output_dir, f"cluster_snapshot_task_{task_id}_round_{round_id}.json"),
        cluster_summary,
    )
    _write_json(
        os.path.join(output_dir, f"adapter_registry_task_{task_id}_round_{round_id}.json"),
        {"task": task_id, "round": round_id, "clients": adapter_usage},
    )

    if not save_checkpoint:
        return

    ckpt_path = _round_checkpoint_path(output_dir, task_id, round_id)
    torch.save(
        {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "mode": "decentralized",
            "algorithm": "denice",
            "task_id": int(task_id),
            "round_id": int(round_id),
            "client_model_states": {
                int(cid): _cpu_state_dict(models[cid]) for cid in client_ids
            },
            "client_algorithm_states": _client_algorithm_states(
                client_ids, models, context_detectors
            ),
            "config": config,
            "seen_classes": list(seen_classes),
            "cluster": _json_safe(cluster_summary),
            "metrics": _json_safe(round_record),
        },
        ckpt_path,
    )
    print(f"   Round checkpoint saved: {ckpt_path}")

def _write_phase_outputs(
    output_dir: str,
    history: Dict[str, Any],
    cluster_history: List[Dict[str, Any]],
    adapter_history: List[Dict[str, Any]],
    debug_history: List[Dict[str, Any]],
    config: Dict[str, Any],
    completed_task_id: int,
) -> None:
    _write_json(os.path.join(output_dir, "training_history.json"), history)
    _write_json(os.path.join(output_dir, "results.json"), history)
    _write_json(os.path.join(output_dir, "round_metrics.json"), history.get("round_metrics", []))
    _write_json(os.path.join(output_dir, 'validation_metrics.json'), history.get('validation_task_accuracies', []))
    _write_json(os.path.join(output_dir, "task_metrics.json"), history.get("task_accuracies", []))
    _write_json(os.path.join(output_dir, "cluster_history.json"), cluster_history)
    _write_json(os.path.join(output_dir, "denice_debug_history.json"), debug_history)
    _write_json(os.path.join(output_dir, "denice_adapter_usage_summary.json"), {"clients": adapter_history})
    _write_json(os.path.join(output_dir, "all_task_metrics.json"), history.get("task_accuracies", []))
    _write_json(os.path.join(output_dir, "all_cluster_metrics.json"), cluster_history)
    _write_json(os.path.join(output_dir, "all_adapter_metrics.json"), adapter_history)
    _write_json(
        os.path.join(output_dir, "phase_summary.json"),
        {
            "algorithm": "denice",
            "mode": "decentralized",
            "task_start": int(config.get("task_start", 0)),
            "task_end": int(config.get("task_end", completed_task_id)),
            "completed_task": int(completed_task_id),
            "num_task_records": len(history.get("task_accuracies", [])),
            "num_round_records": len(history.get("round_metrics", [])),
            "num_cluster_records": len(cluster_history),
            "num_adapter_records": len(adapter_history),
            "num_debug_records": len(debug_history),
        },
    )
    _write_json(
        os.path.join(output_dir, "final_report.json"),
        {
            "algorithm": "denice",
            "mode": "decentralized",
            "completed_task": int(completed_task_id),
            "final_metrics": (
                history.get("task_accuracies", [{}])[-1]
                if history.get("task_accuracies")
                else {}
            ),
        },
    )


def _make_model(config: Dict[str, Any], device: torch.device) -> DeNICEModel:
    model = DeNICEModel(config["input_shape"], config["num_classes"]).to(device)
    model.structural_protection = bool(config.get('denice_structural_protection', False))
    model.fixed_task_allocation = bool(config.get('denice_fixed_task_allocation', False))
    model.allocation_policy = config.get('denice_allocation_policy', 'class_blocks')
    model.capacity_per_class = dict(config.get('denice_capacity_per_class', {}))
    model.configure_adapter_mode(config.get('denice_adapter_mode', 'legacy_output'))
    model.configure_continual_head(config.get('denice_continual_width', 0))
    return model

def _compute_reference_ce_loss(
    model: DeNICEModel,
    ref_bank: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    device: torch.device,
    batch_size: int = 8192,
) -> Optional[float]:
    """Local old-reference CE loss for CANC ``Delta L_val``.

    The reference bank stays inside each simulated client. Only the scalar delta
    is used by CANC; raw reference tensors are never placed in capsules.
    """
    if not ref_bank:
        return None
    was_training = model.training
    active_adapters = dict(getattr(model, "active_adapters", {}))
    total_loss = 0.0
    total_count = 0
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    model.eval()
    with torch.no_grad():
        for context_id, pair in sorted(ref_bank.items()):
            if not pair:
                continue
            X_ref, y_ref = pair
            if X_ref is None or y_ref is None or len(y_ref) == 0:
                continue
            if hasattr(model, "set_active_context"):
                model.set_active_context(int(context_id))
            X_ref = X_ref.to(device)
            y_ref = y_ref.to(device).long()
            for start in range(0, len(y_ref), max(1, int(batch_size))):
                xb = X_ref[start : start + batch_size]
                yb = y_ref[start : start + batch_size]
                logits = model(xb)
                total_loss += float(criterion(logits, yb).item())
                total_count += int(len(yb))
    model.active_adapters = active_adapters
    if was_training:
        model.train()
    if total_count <= 0:
        return None
    return float(total_loss / total_count)

def _compute_val_loss_delta(
    model: DeNICEModel,
    ref_bank: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    baseline: Optional[float],
    device: torch.device,
    batch_size: int,
) -> float:
    current = _compute_reference_ce_loss(model, ref_bank, device, batch_size=batch_size)
    if current is None or baseline is None:
        return 0.0
    return float(max(0.0, current - float(baseline)))


def _nice_loss_semantics_diagnostic(
    model: DeNICEModel,
    X: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    *,
    max_samples: int = 64,
) -> Dict[str, Any]:
    """Measure the full-output NICE CE semantics without changing training.

    ``forward_output`` zeroes non-learner logits but keeps them in the softmax
    denominator.  This diagnostic makes that distinction observable before any
    objective-changing episode-only CE ablation is considered.
    """
    if X is None or y is None or len(y) == 0:
        return {"sample_count": 0}
    n = min(int(len(y)), max(1, int(max_samples)))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        logits = model.forward_output(X[:n].to(device))
        targets = y[:n].to(device).long()
        learner_mask = torch.as_tensor(
            (np.asarray(model.unit_ranks.get("fc2", [])) == 1).tolist(),
            dtype=torch.bool,
            device=device,
        )
        if learner_mask.numel() != logits.shape[1]:
            learner_mask = torch.ones(logits.shape[1], dtype=torch.bool, device=device)
        probs = torch.softmax(logits, dim=1)
        nonlearner_mass = probs[:, ~learner_mask].sum(dim=1)
        full_ce = torch.nn.functional.cross_entropy(logits, targets)
        learner_ids = torch.nonzero(learner_mask, as_tuple=False).flatten()
        target_is_learner = learner_mask[targets] if len(targets) else torch.empty(0, dtype=torch.bool)
        learner_ce = None
        if learner_ids.numel() and bool(target_is_learner.all()):
            remap = torch.full((logits.shape[1],), -1, dtype=torch.long, device=device)
            remap[learner_ids] = torch.arange(len(learner_ids), device=device)
            learner_ce = float(
                torch.nn.functional.cross_entropy(logits[:, learner_ids], remap[targets]).item()
            )
    if was_training:
        model.train()
    return {
        "sample_count": int(n),
        "learner_output_count": int(learner_mask.sum().item()),
        "nonlearner_output_count": int((~learner_mask).sum().item()),
        "mean_nonlearner_probability_mass": float(nonlearner_mass.mean().item()),
        "full_output_ce": float(full_ce.item()),
        "learner_only_ce": learner_ce,
        "all_targets_are_learner_outputs": bool(target_is_learner.all().item()),
    }


def _prepare_client_task(
    *,
    cid: int,
    task_id: int,
    num_tasks: int,
    new_classes: List[int],
    model: DeNICEModel,
    client,
    trainer,
    config: Dict[str, Any],
    device: torch.device,
    context_detector: ContextDetector,
    novelty_estimator: NoveltyEstimator,
    prev_ages: Optional[Dict[str, np.ndarray]],
    old_ref_bank: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    old_ref_loss_baseline: Optional[float] = None,
) -> Dict[str, Any]:
    """Run DeNICE prepare_task / novelty / CANC / adapter activation."""
    model.task_freeze_layers = []
    paper_canc = config.get('denice_canc_mode') == 'paper'
    task_classes = list(new_classes)
    if paper_canc:
        # Eq. (12): new to this participant, not just declared in the task.
        supported = set(int(c) for c in client.y_train.detach().cpu().tolist())
        task_classes = sorted(supported.intersection(new_classes))
        new_classes = [c for c in task_classes if model.unit_ranks['fc2'][c] == 0]
    if hasattr(trainer, "set_task"):
        trainer.set_task(task_id, new_classes)

    for cls_id in new_classes:
        if 0 <= int(cls_id) < model.num_classes:
            model.unit_ranks["fc2"][int(cls_id)] = 1
    context_detector.episode_classes[task_id] = list(int(c) for c in task_classes)

    per_class = max(1, int(config.get("nice_memo_per_class", config.get("memo_per_class", 50))))
    ref_data, ref_labels = _sample_reference_with_labels(
        client.X_train, client.y_train, task_classes, per_class, device
    )
    revived = revive_due_recycled_neurons(model, task_id, config)

    # A client joining late is not at the global first incremental task.  It
    # must therefore be eligible for CANC decisions even if no local novelty
    # baseline could be recovered.  With no baseline, ``compute_novelty``
    # returns its documented fully-novel value (1.0) instead of silently
    # forcing the task-0 NICE-only branch.
    is_global_first_task = int(task_id) == 0
    has_novelty_baseline = novelty_estimator.has_history()
    novelty = 0.0
    if ref_data.numel() > 0 and not paper_canc:
        model.eval()
        if novelty_estimator.thresholds is None:
            novelty_estimator.calibrate_thresholds(model, ref_data)
        if not is_global_first_task:
            novelty = float(novelty_estimator.compute_novelty(model, ref_data)["novelty"])

    start_ages = model.get_neuron_ages_state()
    capacity_state = compute_capacity_state(model)
    consumption = compute_consumption(prev_ages, start_ages)
    val_loss_delta = _compute_val_loss_delta(
        model,
        old_ref_bank,
        old_ref_loss_baseline,
        device,
        batch_size=int(config.get("denice_val_delta_batch_size", config.get("eval_batch_size", 8192))),
    )
    controller = CapacityController(CANCConfig.from_dict(config))
    plan = controller.plan_task(
        capacity_state,
        novelty,
        consumption,
        val_loss_delta=val_loss_delta,
        is_first_task=is_global_first_task,
    )
    if paper_canc:
        plan = {'layers': {}, 'adapters_to_add': [], 'recycle_layers': [],
                'freeze_low_layers': False, 'novelty': 0., 'action': 'Reuse',
                'controller': 'candle_eq21', 'reserve_to_promote': {}}
    if config.get('denice_canc_schedule') == 'task_end' and getattr(model, 'pending_canc_plan', None):
        plan = _resume_clone(model.pending_canc_plan)
        novelty = float(plan['novelty'])
        val_loss_delta = float(plan.get('val_loss_delta', 0.0))
        plan['applied_at_task'] = int(task_id)
    if paper_canc and not new_classes:
        # Eq. (12) explicitly carries the mask unchanged when no new class
        # arrives. A previously queued expansion must not bypass that rule.
        plan.update(action='Reuse', adapters_to_add=[], recycle_layers=[],
                    reserve_to_promote={}, no_new_local_classes=True)
    if config.get('denice_plasticity_enabled', False):
        plan = capacity_plan(model, new_classes, task_id, config['_denice_num_tasks'],
                             plasticity_config(config))
    plan["novelty"] = novelty
    plan["is_global_first_task"] = bool(is_global_first_task)
    plan["has_novelty_baseline"] = bool(has_novelty_baseline)
    plan["val_loss_delta"] = val_loss_delta
    plan["start_ages"] = start_ages
    plan["revived"] = revived

    model.clear_active_adapters()
    for layer in plan["adapters_to_add"]:
        model.add_adapter(task_id, layer, set_active=True)
    if paper_canc:
        from fed_learning.strategies.incremental.denice_recycling import apply_candle_recycling
        plan['recycling'] = apply_candle_recycling(
            model, plan, getattr(context_detector, 'stable_feature_mask', None),
            config.get('denice_canc_recycle_percentile', 2.0))
    else:
        apply_graceful_recycling(model, ref_data, task_id, plan, config)

    if plan["freeze_low_layers"]:
        model.task_freeze_layers = ['conv1', 'conv2']
        for low in ("conv1", "conv2"):
            ranks = model.unit_ranks.get(low)
            if ranks is not None:
                model.freeze_masks[low] = np.ones(len(ranks), dtype=bool)

    if model.fixed_task_allocation:
        from fed_learning.strategies.incremental.nice import drop_young_to_learner
        plan['allocation'] = (allocate_capacity(model, plan) if 'adaptive_allocation' in plan
                              else model.allocate_task_neurons(new_classes))
        plan['new_local_classes'] = list(new_classes)
        if paper_canc:
            extra = {}
            for layer, count in plan.get('reserve_to_promote', {}).items():
                free = np.flatnonzero(model.unit_ranks[layer] == 0)
                selected = free[:int(count)]
                model.unit_ranks[layer][selected] = 1
                extra[layer] = len(selected)
            plan['canc_extra_allocation'] = extra
        drop_young_to_learner(model)
        model.protect_task_connections(
            provisional_gru=np.flatnonzero(start_ages['gru'] == 1)
            if config.get('denice_plasticity_enabled', False) else None)
        model.protect_active_adapter_inputs()
    update_freeze_masks(model)

    return {"plan": plan, "ref_data": ref_data, "ref_labels": ref_labels}


def _resume_clone(value: Any) -> Any:
    """Deep-copy a continuation value while moving tensors to CPU."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, OrderedDict):
        return OrderedDict((k, _resume_clone(v)) for k, v in value.items())
    if isinstance(value, dict):
        return {k: _resume_clone(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resume_clone(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_resume_clone(v) for v in value)
    if isinstance(value, set):
        return {_resume_clone(v) for v in value}
    return value


def _snapshot_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().detach().cpu().clone(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = [item.detach().cpu().clone() for item in torch.cuda.get_rng_state_all()]
    return state


def _restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch_cpu") is not None:
        torch.set_rng_state(state["torch_cpu"].detach().cpu())
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all([item.detach().cpu() for item in state["torch_cuda"]])


def _build_denice_continuation_state(
    *,
    task_id: int,
    config: Dict[str, Any],
    models: Dict[int, DeNICEModel],
    context_detectors: Dict[int, ContextDetector],
    novelty_estimators: Dict[int, NoveltyEstimator],
    prev_ages: Dict[int, Optional[Dict[str, np.ndarray]]],
    old_ref_banks: Dict[int, Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    old_ref_loss_baselines: Dict[int, Optional[float]],
    last_active_task: Dict[int, int],
    history: Dict[str, Any],
    cluster_history: List[Dict[str, Any]],
    adapter_history: List[Dict[str, Any]],
    debug_history: List[Dict[str, Any]],
    replay_memories=None,
    appliance_service=None,
    row_overlay=None,
    v4_shadow=None,
    round_state=None,
    clients=None,
) -> Dict[str, Any]:
    """Build a complete task/round boundary continuation (old schema compatible)."""
    from fed_learning.training.denice_overlay_resume import snapshot as overlay_snapshot
    client_ids = sorted(int(cid) for cid in models)
    return {
        "denice_appliance_state": overlay_snapshot(row_overlay) if row_overlay else None,
        "continuation_type": DENICE_CONTINUATION_TYPE,
        "denice_continuation_schema_version": DENICE_CONTINUATION_SCHEMA_VERSION,
        "meta": {
            "mode": "decentralized",
            "algorithm": "denice",
            "completed_task": int(task_id) if round_state is None else int(task_id) - 1,
            "resume_from_task": int(task_id) + 1 if round_state is None else int(task_id),
            "boundary": "task" if round_state is None else "round",
        },
        "config": _resume_clone(config),
        "client_ids": client_ids,
        "client_model_states": {
            int(cid): _cpu_state_dict(models[cid]) for cid in client_ids
        },
        "client_algorithm_states": _client_algorithm_states(
            client_ids, models, context_detectors
        ),
        "novelty_states": {
            int(cid): estimator.get_state()
            for cid, estimator in novelty_estimators.items()
        },
        "prev_ages": _resume_clone(prev_ages),
        "old_ref_banks": _resume_clone(old_ref_banks),
        "old_ref_loss_baselines": _resume_clone(old_ref_loss_baselines),
        "last_active_task": _resume_clone(last_active_task),
        "history": _resume_clone(history),
        "cluster_history": _resume_clone(cluster_history),
        "adapter_history": _resume_clone(adapter_history),
        "debug_history": _resume_clone(debug_history),
        "rng_state": _snapshot_rng_state(),
        "local_replay_states": {int(cid): memory.state_dict()
                                for cid, memory in (replay_memories or {}).items()},
        "candle_v4_shadow_state": v4_shadow.state_dict() if v4_shadow else None,
        "appliance_service_state": appliance_service.state_dict() if appliance_service else None,
        "round_state": _resume_clone(round_state),
        "client_runtime_states": {int(cid): {'grad_scaler': client._nice_grad_scaler.state_dict()}
            for cid, client in (clients or {}).items() if getattr(client, '_nice_grad_scaler', None) is not None},
    }


def _load_denice_continuation_state(path: str) -> Dict[str, Any]:
    if str(path).endswith('.zip'):
        import io
        import zipfile
        with zipfile.ZipFile(path) as archive:
            manifest=json.loads(archive.read('checkpoint_archive_manifest.json'))
            member=manifest.get('continuation_checkpoint')
            if not member:raise ValueError('Archive has no task-boundary continuation state')
            state=torch.load(io.BytesIO(archive.read(member)),map_location='cpu',weights_only=False)
    else:
        state = None
    try:
        if state is None:state = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if state.get("continuation_type") != DENICE_CONTINUATION_TYPE:
        raise ValueError(
            "DeNICE decentralized resume requires a full continuation_state file; "
            "raw evaluation/round checkpoints do not contain lifecycle, novelty, "
            "reference-bank, and RNG state."
        )
    if int(state.get("denice_continuation_schema_version", -1)) != DENICE_CONTINUATION_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported DeNICE continuation schema "
            f"{state.get('denice_continuation_schema_version')}; expected "
            f"{DENICE_CONTINUATION_SCHEMA_VERSION}."
        )
    meta = state.get("meta") or {}
    if meta.get("algorithm") != "denice" or meta.get("mode") != "decentralized":
        raise ValueError("Resume state is not a decentralized DeNICE continuation.")
    required = (
        "client_model_states", "client_algorithm_states", "novelty_states",
        "history", "rng_state",
    )
    missing = [name for name in required if name not in state]
    if missing:
        raise ValueError(f"Incomplete DeNICE continuation state; missing {missing}.")
    boundary = meta.get('boundary', 'task')
    if boundary == 'round':
        saved_round = state.get('round_state') or {}
        next_round = saved_round.get('next_round')
        active = saved_round.get('active_ids')
        first_round = 0 if (state.get('config', {}).get('candle_v4_native_fixture', {}).get('version') ==
                            'candle_v4_graph_transition_v1' and saved_round.get('prepared_before_optimizer')) else 1
        if (saved_round.get('version') != 'denice_round_boundary_v1' or
                type(next_round) is not int or not first_round <= next_round <= int(state['config']['rounds_per_task']) or
                not isinstance(active, list) or active != sorted(set(active)) or
                not set(active).issubset(state['client_ids']) or
                not (state.get('appliance_service_state') or state.get('candle_v4_shadow_state') or state.get('config', {}).get('candle_v4_native_fixture')) or
                int(meta['resume_from_task']) != int(meta['completed_task']) + 1):
            raise ValueError('Incomplete or inconsistent round-boundary continuation')
        for field in ('canc_plans', 'ref_data', 'ref_labels', 'previous_valid_cluster',
                      'consecutive_self_only_rounds', 'task_final_round_eval_metrics', 'cluster_summary', 'losses'):
            if field not in saved_round:
                raise ValueError(f'Round continuation missing {field}')
    elif boundary != 'task' or state.get('round_state') is not None:
        raise ValueError('Unknown or inconsistent continuation boundary')
    return state


def _build_round_capsule(
    *,
    cid: int,
    task_id: int,
    round_id: int,
    model: DeNICEModel,
    client,
    context_detector: ContextDetector,
    ref_data: torch.Tensor,
    ref_labels: Optional[torch.Tensor],
    loss: float,
    config: Optional[Dict[str, Any]] = None,
) -> Any:
    config = config or {}
    reliability = 1.0 / (1.0 + max(0.0, float(loss)))
    labels = sorted(set(int(c) for c in client.y_train.detach().cpu().tolist()))
    sample_count = int(len(client.y_train))
    thresholds = getattr(context_detector, "binarize_thresholds", None)
    device = next(model.parameters()).device
    capsule_data = ref_data if ref_data.numel() > 0 else client.X_train[: min(32, len(client.y_train))]
    capsule_data = capsule_data.to(device)
    if ref_labels is not None and ref_labels.numel() == len(capsule_data):
        capsule_labels = ref_labels.to(device)
    else:
        capsule_labels = client.y_train[: len(capsule_data)].to(device)
    if config.get('denice_capsule_mode') == 'paper' and len(getattr(client, 'y_validation', [])):
        capsule_data = client.X_validation.to(device)
        capsule_labels = client.y_validation.to(device)
        # Bound prototype/Fisher work and represent rare validation classes.
        capsule_data, capsule_labels = _sample_reference_with_labels(
            capsule_data, capsule_labels, labels,
            int(config.get('memo_per_class', 50)), device,
        )
    return build_context_capsule(
        model,
        capsule_data,
        client_id=int(cid),
        task_id=int(task_id),
        round_id=int(round_id),
        label_histogram=_label_histogram(client.y_train),
        label_set=labels,
        sample_count=sample_count,
        reliability=reliability,
        thresholds=thresholds,
        context_detector=context_detector,
        labels=capsule_labels,
        capsule_mode=str(config.get('denice_capsule_mode', 'legacy')),
        fisher_samples=int(config.get('denice_fisher_samples', 8)),
    )


def _finalize_candle_task(model, capsule, start_ages, task_id, config):
    """Finalize post-aggregation descriptors before young-to-mature transition."""
    from fed_learning.strategies.incremental.denice_capacity import candle_prototype_drift, candle_capacity_plan
    from fed_learning.strategies.decentralized.denice_aggregation import build_compatible_mask
    previous = model.candle_state
    drift = candle_prototype_drift(previous.get('prototypes', {}), capsule.penultimate_prototypes)
    consumption = compute_consumption(start_ages, model.get_neuron_ages_state())
    plan = candle_capacity_plan(compute_capacity_state(model), drift, consumption, config,
                                previous_consumption=previous.get('consumption', {}))
    fisher = _resume_clone(previous.get('fisher', {}))
    current = OrderedDict((name, torch.as_tensor(value)) for name, value in capsule.parameter_fisher.items())
    ages = {name: np.where(np.asarray(age) == 1, 1, 2) for name, age in model.unit_ranks.items()}
    masks = build_compatible_mask(current, ages)
    for name, value in current.items():
        old = fisher.get(name, np.zeros_like(value.numpy()))
        fisher[name] = np.where(masks[name].numpy().astype(bool), value.numpy(), old)
    model.candle_state = {'task_id': int(task_id), 'prototypes': _resume_clone(capsule.penultimate_prototypes),
                          'fisher': fisher, 'consumption': consumption}
    plan.update(measured_at_task=int(task_id), novelty_definition='shared_class_penultimate_euclidean',
                val_loss_delta=0.0)
    model.pending_canc_plan = plan
    return plan


def _protect_plastic_fc2_rows_from_unsupported_peers(
    *,
    target_state: "OrderedDict[str, torch.Tensor]",
    aggregated_state: "OrderedDict[str, torch.Tensor]",
    target_ages: Dict[str, np.ndarray],
    deltas: List["OrderedDict[str, torch.Tensor]"],
    alphas: np.ndarray,
    group_ids: List[int],
    receiver_id: int,
    capsules: Dict[int, Any],
    eta: float,
) -> Tuple["OrderedDict[str, torch.Tensor]", List[Dict[str, Any]]]:
    """Reaggregate only plastic ``fc2`` class rows with supporting peers.

    The generic DeNICE aggregation is kept for every other parameter.  For a
    plastic output row ``c``, however, a peer without local class ``c`` support
    cannot contribute its delta.  The remaining self/supporting-peer weights
    are renormalized so blocked alpha becomes an explicit self update rather
    than an unintended learning-rate reduction.
    """
    protected = OrderedDict((name, value.detach().clone()) for name, value in aggregated_state.items())
    ranks = np.asarray(target_ages.get("fc2", []))
    if not ranks.size:
        return protected, []
    self_positions = [pos for pos, gid in enumerate(group_ids) if int(gid) == int(receiver_id)]
    if len(self_positions) != 1:
        raise ValueError(f"D2 requires exactly one receiver in group; got {group_ids} for {receiver_id}")
    self_position = self_positions[0]
    audit: List[Dict[str, Any]] = []
    for class_id in np.flatnonzero(ranks == 1).tolist():
        supported_positions = [
            pos for pos, gid in enumerate(group_ids)
            if int(gid) == int(receiver_id)
            or int(class_id) in {int(label) for label in capsules[int(gid)].label_set}
        ]
        blocked_positions = [pos for pos in range(len(group_ids)) if pos not in supported_positions]
        normalizer = float(sum(float(alphas[pos]) for pos in supported_positions))
        if normalizer <= 0.0:
            # The receiver is always eligible; this only protects against an
            # externally supplied malformed alpha vector.
            row_alphas = {self_position: 1.0}
            normalizer = 0.0
        else:
            row_alphas = {pos: float(alphas[pos]) / normalizer for pos in supported_positions}
        for parameter_name in ("fc2.weight", "fc2.bias"):
            target = target_state.get(parameter_name)
            if target is None or target.ndim < 1 or int(class_id) >= target.shape[0]:
                continue
            update = torch.zeros_like(target[int(class_id)])
            for pos, weight in row_alphas.items():
                delta = deltas[pos].get(parameter_name)
                if delta is not None and delta.shape == target.shape:
                    update = update + float(weight) * delta[int(class_id)].to(target.device)
            protected[parameter_name][int(class_id)] = target[int(class_id)] + float(eta) * update
        supported_peer_ids = [
            int(group_ids[pos]) for pos in supported_positions if int(group_ids[pos]) != int(receiver_id)
        ]
        blocked_peer_ids = [int(group_ids[pos]) for pos in blocked_positions]
        audit.append({
            "class_id": int(class_id),
            "supported_peer_ids": supported_peer_ids,
            "blocked_peer_ids": blocked_peer_ids,
            "peer_alpha_before": float(sum(float(alphas[pos]) for pos, gid in enumerate(group_ids) if int(gid) != int(receiver_id))),
            "supported_peer_alpha_after": float(sum(weight for pos, weight in row_alphas.items() if int(group_ids[pos]) != int(receiver_id))),
            "blocked_peer_alpha_before": float(sum(float(alphas[pos]) for pos in blocked_positions)),
            "weight_normalizer": float(normalizer),
            "blocked": bool(blocked_peer_ids),
        })
    return protected, audit


from fed_learning.training import candle_cost_log as _cost


def _aggregate_round(
    *,
    client_ids: List[int],
    models: Dict[int, DeNICEModel],
    capsules: Dict[int, Any],
    config: Dict[str, Any],
    device: torch.device,
    previous_valid_cluster: Optional[Dict[str, Any]] = None,
    before_local_states: Optional[Dict[int, OrderedDict]] = None,
    clients=None,
    replay_memories=None,
) -> Dict[str, Any]:
    """Cluster capsules and apply age-aware decentralized aggregation."""
    aggregate_round_start = time.perf_counter()
    ordered_caps = [capsules[cid] for cid in client_ids]
    # Context graph E_ij = 1 iff clients are context-compatible (proposal section 6).
    # delta<=0 lets clustering derive an adaptive threshold and mutual top-k graph.
    delta_sim = float(config.get("denice_cluster_delta_sim", 0.0))
    cluster_config = ClusteringConfig(
        delta_sim=delta_sim,
        theta_s=float(config.get("denice_cluster_theta_s", 0.20)),
        edge_top_k=int(config.get("denice_cluster_edge_top_k", 20)),
        edge_quantile=float(config.get("denice_cluster_edge_quantile", 0.40)),
        min_signal_std=float(config.get("denice_cluster_min_signal_std", 0.02)),
    )
    sim_weights = SimilarityWeights()
    clustering_start = time.perf_counter()
    paper_graph = config.get('denice_clustering_mode', 'adaptive_ap') == 'paper'
    if paper_graph:
        from fed_learning.strategies.decentralized.denice_clustering import paper_context_cluster
        cluster_result = paper_context_cluster(
            ordered_caps, beta=float(config.get('denice_similarity_beta', 0.5)),
            threshold=float(config.get('denice_similarity_threshold', 0.5)),
        )
    else:
        cluster_result = dynamic_ap_cluster(ordered_caps, config=cluster_config, weights=sim_weights)
    raw_labels = np.asarray(cluster_result["labels"], dtype=np.int64)
    labels, context_edges, cluster_policy, fallback_reason, next_valid_cluster = (
        _effective_cluster_assignment(
            cluster_result,
            client_ids,
            previous_valid_cluster,
            invalid_policy=str(
                config.get(
                    "denice_cluster_invalid_policy", "previous_valid_or_self_only"
                )
            ),
        )
    )
    clustering_time = time.perf_counter() - clustering_start
    # ``similarity`` is sparse by design and contains LARGE_NEG for non-edges.
    # Aggregation must instead consume the dense score matrix emitted by the
    # same adaptive-weight clustering pass.  A legacy fallback remains only
    # for external/test monkeypatches that still return the old result shape.
    effective_similarity = np.asarray(
        cluster_result.get("effective_similarity", cluster_result.get("similarity")),
        dtype=np.float64,
    )
    has_effective_similarity = (
        effective_similarity.shape == (len(client_ids), len(client_ids))
    )
    # When enabled, restrict each collaboration group to context neighbors
    # (s_ij > delta), i.e. G_i = {j | C[j]=C[i] AND s_ij > delta} (Đề xuất §6).
    use_context_edges = bool(config.get("denice_collab_use_context_edges", True))
    require_label_overlap = bool(config.get("denice_require_label_overlap", True))
    aggregation_mode = str(config.get("denice_aggregation_mode", "peer")).lower()
    if aggregation_mode not in {"peer", "self_only"}:
        raise ValueError("denice_aggregation_mode must be 'peer' or 'self_only'")
    centroid_gate_threshold = float(config.get("denice_centroid_gate_threshold", 0.75))
    cgofed_active = str(config.get('denice_cl_method', 'legacy')).lower() == 'cgofed'
    cgofed_controls = variant_config(config).get('cgofed') if cgofed_active else None
    agg_config = AggregationConfig(
        eta=float(config.get("denice_aggregation_eta", 1.0)),
        protect_mature=bool(config.get("denice_protect_mature", True)),
        method=str(config.get("denice_aggregation_method", "weighted_mean")),
        trim_ratio=float(config.get("denice_aggregation_trim_ratio", 0.1)),
    )

    old_states = {cid: _state_dict(models[cid]) for cid in client_ids}
    local_delta_mode = config.get('denice_aggregation_update_mode', 'model_mix') == 'local_delta'
    if local_delta_mode and (before_local_states is None or any(cid not in before_local_states for cid in client_ids)):
        raise ValueError('Local-delta aggregation requires each client pre-training snapshot.')
    old_ages = {cid: models[cid].get_neuron_ages_state() for cid in client_ids}
    old_adapter_states = {cid: _adapter_states(models[cid]) for cid in client_ids}
    before_adapter_states = ({cid: _adapter_states(models[cid], before_local_states[cid])
                              for cid in client_ids} if local_delta_mode else {})
    new_states: Dict[int, OrderedDict] = {}
    new_ages: Dict[int, Dict[str, np.ndarray]] = {}
    groups: Dict[int, List[int]] = {}
    alpha_debug: Dict[int, Dict[str, Any]] = {}
    age_peer_promotions: Dict[int, Dict[str, int]] = {}
    group_sizes: List[int] = []
    alpha_values: List[float] = []
    peer_alpha_sums: List[float] = []
    peer_aggregated_client_count = 0
    selective_fc2_enabled = bool(config.get("denice_selective_fc2_peer_rows", False))
    selective_fc2_row_audit: Dict[int, List[Dict[str, Any]]] = {}
    cgofed_peer_audit: Dict[int, Dict[str, Any]] = {}

    for idx, cid in enumerate(client_ids):
        cost_start = time.perf_counter()
        neighbors = None
        if (
            use_context_edges
            and context_edges is not None
            and getattr(context_edges, "shape", (0,))[0] == len(client_ids)
        ):
            neighbors = [
                j for j in range(len(client_ids)) if int(context_edges[idx, j]) == 1
            ]
        group_indices = collaboration_group(idx, labels, neighbors=neighbors)
        group_ids = [client_ids[g] for g in group_indices]
        # D1 control: keep local training, capsules, and clustering fixed while
        # excluding every peer parameter, adapter, and neuron-age contribution.
        # This is not equivalent to eta=0, which still merges peer state.
        if aggregation_mode == "self_only":
            group_ids = [cid]
        # Eq. (19) normalizes over the Eq. (18) neighborhood. Disjoint-label
        # senders contribute zero through pair masks, without renormalization.
        if require_label_overlap and not paper_graph:
            group_ids = [
                gid
                for gid in group_ids
                if gid == cid
                or label_overlap(capsules[cid].label_set, capsules[gid].label_set) > 0.0
            ]
            if cid not in group_ids:
                group_ids.append(cid)
            group_ids = sorted(set(int(gid) for gid in group_ids))
        centroid_distances = _cosine_distance_to_centroid(
            {gid: capsules[gid].proto_vector() for gid in group_ids}
        )
        if not paper_graph and centroid_gate_threshold > 0 and len(group_ids) > 2:
            group_ids = [
                gid
                for gid in group_ids
                if gid == cid
                or centroid_distances.get(int(gid), 0.0) <= centroid_gate_threshold
            ]
            if cid not in group_ids:
                group_ids.append(cid)
            group_ids = sorted(set(int(gid) for gid in group_ids))
        groups[int(cid)] = [int(x) for x in group_ids]
        group_sizes.append(len(group_ids))

        sims = []
        counts = []
        rels = []
        for gid in group_ids:
            if gid == cid:
                sims.append(1.0)
            else:
                gid_idx = client_ids.index(gid)
                if has_effective_similarity:
                    score = float(effective_similarity[idx, gid_idx])
                    # Invalid/non-finite pairs must never gain peer weight.
                    sims.append(max(0.0, score) if np.isfinite(score) else 0.0)
                else:
                    # Compatibility only; normal runs always take the branch
                    # above and therefore cannot drift from clustering weights.
                    sims.append(
                        max(
                            0.0,
                            context_similarity(capsules[cid], capsules[gid], sim_weights),
                        )
                    )
            counts.append(float(capsules[gid].sample_count))
            if config.get('denice_aggregation_rho', 'validation') == 'reserve':
                ranks = np.concatenate([np.asarray(v).reshape(-1) for v in old_ages[gid].values()])
                rels.append(float(np.mean(ranks == 0)))
            else:
                rels.append(float(capsules[gid].reliability))
        self_index = group_ids.index(cid)
        alphas = aggregation_weights(
            [1.0] * len(sims) if paper_graph else sims,
            counts,
            rels,
            self_index=self_index,
            count_transform=str(config.get("denice_aggregation_count_transform", 'raw' if paper_graph else "log")),
            self_floor=float(config.get("denice_aggregation_self_floor", 0.0 if paper_graph else 0.25)),
        )
        alpha_values.extend(float(a) for a in alphas)
        peer_alpha_sum = float(
            sum(float(alphas[pos]) for pos, gid in enumerate(group_ids) if gid != cid)
        )
        peer_alpha_sums.append(peer_alpha_sum)
        if peer_alpha_sum > 0.0:
            peer_aggregated_client_count += 1
        alpha_debug[int(cid)] = {
            "group_ids": [int(x) for x in group_ids],
            "similarities": [float(x) for x in sims],
            "sample_counts": [float(x) for x in counts],
            "reliabilities": [float(x) for x in rels],
            "alphas": [float(x) for x in alphas],
            "peer_alpha_sum": peer_alpha_sum,
            "centroid_distances": {
                int(gid): float(centroid_distances.get(int(gid), 0.0))
                for gid in group_ids
            },
            "centroid_gate_threshold": float(centroid_gate_threshold),
            "similarity_source": (
                "clustering_effective_similarity"
                if has_effective_similarity
                else "legacy_recomputed_similarity"
            ),
        }

        target_state = before_local_states[cid] if local_delta_mode else old_states[cid]
        deltas = ([_delta_to_target(before_local_states[gid], old_states[gid]) for gid in group_ids]
                  if local_delta_mode else [_delta_to_target(target_state, old_states[gid]) for gid in group_ids])
        new_states[cid] = age_aware_aggregate(
            target_state,
            old_ages[cid],
            deltas,
            alphas,
            agg_config,
            neighbor_ages=([old_ages[gid] for gid in group_ids]
                           if config.get('denice_pairwise_young_mask', True) else None),
            neighbor_labels=[capsules[gid].label_set for gid in group_ids],
            target_labels=capsules[cid].label_set,
            frozen_layers=getattr(models[cid], 'task_freeze_layers', []),
        )
        if local_delta_mode:
            # Eq. (19) exchanges parameter updates. BN statistics/counters are
            # local observations, not gradients; retain their post-local values.
            for name, _ in models[cid].named_buffers():
                new_states[cid][name] = old_states[cid][name].clone()
            if (config.get('denice_cl_method', 'legacy') != 'legacy'
                    and config.get('denice_cl_train_mature', True)):
                new_states[cid] = preserve_local_mature(new_states[cid], old_states[cid], old_ages[cid])
        elif cgofed_active:
            new_states[cid] = preserve_local_mature(new_states[cid], old_states[cid], old_ages[cid])
        if cgofed_active and cgofed_controls and cgofed_controls['peer_projection']:
            # Form peer-only corrections around the receiver's post-local model.
            # The normal DeNICE aggregation path above remains unchanged; only
            # mature fc2 rows receive this optional receiver-projected correction.
            peer_deltas = []
            for gid, delta in zip(group_ids, deltas):
                if gid == cid:
                    peer_deltas.append(OrderedDict((
                        ('fc2.weight', torch.zeros_like(delta['fc2.weight'])),
                    )))
                else:
                    peer_deltas.append(OrderedDict((
                        ('fc2.weight', delta['fc2.weight']),
                    )))
            peer_candidate = age_aware_aggregate(
                OrderedDict((('fc2.weight', old_states[cid]['fc2.weight']),)),
                old_ages[cid],
                peer_deltas,
                alphas,
                AggregationConfig(eta=agg_config.eta, protect_mature=False, method='weighted_mean'),
                neighbor_ages=([old_ages[gid] for gid in group_ids]
                               if config.get('denice_pairwise_young_mask', True) else None),
                # Mature head rows belong to historical classes. Current-task
                # capsule labels would mask every such peer correction to zero.
                neighbor_labels=[np.flatnonzero(np.asarray(old_ages[gid]['fc2']) > 0).tolist()
                                 for gid in group_ids],
                target_labels=np.flatnonzero(np.asarray(old_ages[cid]['fc2']) > 0).tolist(),
                frozen_layers=getattr(models[cid], 'task_freeze_layers', []),
                ignore_age_mask_layers=['fc2'],
            )
            local_weight = old_states[cid]['fc2.weight'].to(new_states[cid]['fc2.weight'].device)
            correction = peer_candidate['fc2.weight'] - local_weight
            filtered, audit = project_peer_fc2_correction(
                models[cid], correction, cgofed_controls
            )
            mature_rows = torch.as_tensor(
                models[cid].unit_ranks['fc2'] >= 2,
                dtype=torch.bool,
                device=local_weight.device,
            )
            protected_candidate = local_weight + filtered
            new_states[cid]['fc2.weight'] = torch.where(
                mature_rows[:, None], protected_candidate, new_states[cid]['fc2.weight']
            )
            audit.update({
                'mature_rows': int(mature_rows.sum().item()),
                'mature_correction_norm_before': float(correction[mature_rows].norm().item()),
                'mature_correction_norm_after': float(filtered[mature_rows].norm().item()),
                'peer_alpha_sum': float(peer_alpha_sum),
            })
            cgofed_peer_audit[int(cid)] = audit
        if selective_fc2_enabled:
            new_states[cid], selective_fc2_row_audit[int(cid)] = (
                _protect_plastic_fc2_rows_from_unsupported_peers(
                    target_state=target_state,
                    aggregated_state=new_states[cid],
                    target_ages=old_ages[cid],
                    deltas=deltas,
                    alphas=alphas,
                    group_ids=group_ids,
                    receiver_id=cid,
                    capsules=capsules,
                    eta=agg_config.eta,
                )
            )
        neighbor_adapter_states = []
        neighbor_adapter_weights = []
        neighbor_adapter_references = []
        for pos, gid in enumerate(group_ids):
            if gid == cid:
                continue
            compatible = {}
            for key, state in old_adapter_states[gid].items():
                if not set(capsules[cid].label_set).intersection(capsules[gid].label_set):
                    continue
                supports_match = True
                for attribute in ('adapter_input_masks', 'adapter_output_masks'):
                    target_mask = getattr(models[cid], attribute).get(key)
                    sender_mask = getattr(models[gid], attribute).get(key)
                    if ((target_mask is None) != (sender_mask is None) or
                            target_mask is not None and not torch.equal(target_mask.cpu(), sender_mask.cpu())):
                        supports_match = False
                        break
                if not supports_match:
                    continue
                compatible[key] = state
            neighbor_adapter_states.append(compatible)
            neighbor_adapter_weights.append(float(alphas[pos]))
            if local_delta_mode:
                neighbor_adapter_references.append(before_adapter_states[gid])
        merged_adapters = aggregate_adapters(
            old_adapter_states[cid],
            neighbor_adapter_states,
            neighbor_adapter_weights,
            target_weight=float(alphas[self_index]),
            target_reference=before_adapter_states.get(cid),
            neighbor_references=(neighbor_adapter_references if local_delta_mode else None),
            eta=agg_config.eta,
        )
        # Consolidated episode adapters must never be averaged in a later task.
        current_task = int(getattr(capsules[cid], 'task_id', -1))
        for key in list(merged_adapters):
            meta = getattr(models[cid], 'adapter_registry', {}).get(key, {})
            if int(meta.get('context_id', -1)) != current_task:
                merged_adapters[key] = old_adapter_states[cid][key]
        age_merge_policy = str(config.get("denice_age_merge_policy", "none"))
        age_consensus_threshold = float(
            config.get("denice_age_merge_consensus_threshold", 0.5)
        )
        _inject_adapter_states(new_states[cid], merged_adapters)
        new_ages[cid] = merge_neuron_ages(
            old_ages[cid],
            [old_ages[gid] for gid in group_ids if gid != cid],
            neighbor_weights=neighbor_adapter_weights,
            policy=age_merge_policy,
            consensus_threshold=age_consensus_threshold,
        )
        age_peer_promotions[int(cid)] = {
            layer: int(
                ((np.asarray(new_ages[cid][layer]) >= 2)
                 & (np.asarray(old_ages[cid][layer]) < 2)).sum()
            )
            for layer in old_ages[cid]
            if layer in new_ages[cid]
            and np.asarray(new_ages[cid][layer]).shape == np.asarray(old_ages[cid][layer]).shape
        }

        _cost.PEER[cid]['native_peer_aggregate_s'] += time.perf_counter() - cost_start

    transfer_audit = {}
    transfer_controls = transfer_config(config)
    if transfer_controls['enabled']:
        if clients is None:
            raise ValueError('Transfer selection requires client-local validation data')
        for cid in client_ids:
            models[cid].to(device)
            new_states[cid], transfer_audit[cid] = select_peer_transfer(
                models[cid], old_states[cid], new_states[cid],
                getattr(clients[cid], 'X_validation', None),
                getattr(clients[cid], 'y_validation', None),
                (replay_memories or {}).get(cid), transfer_controls,
                seed=int(config.get('seed', 42)) + int(cid),
            )
            models[cid].cpu()

    for cid in client_ids:
        cost_start = time.perf_counter()
        models[cid].load_state_dict(new_states[cid], strict=False)
        models[cid].set_neuron_ages_state(new_ages[cid])
        update_freeze_masks(models[cid])
        if hasattr(models[cid], "freeze_bn_for_mature"):
            models[cid].freeze_bn_for_mature()
        models[cid].to(device)
        _cost.PEER[cid]['native_peer_aggregate_s'] += time.perf_counter() - cost_start

    capacity_after_aggregation = {
        int(cid): _capacity_debug(models[cid]) for cid in client_ids
    }
    plastic_fc2_row_audit: Dict[int, List[Dict[str, Any]]] = {}
    if bool(config.get("denice_d1_row_drift_audit", False)):
        for cid in client_ids:
            ranks = np.asarray(old_ages[cid].get("fc2", []))
            if not ranks.size:
                continue
            old_weight = old_states[cid].get("fc2.weight")
            new_weight = new_states[cid].get("fc2.weight")
            old_bias = old_states[cid].get("fc2.bias")
            new_bias = new_states[cid].get("fc2.bias")
            if old_weight is None or new_weight is None:
                continue
            entries: List[Dict[str, Any]] = []
            group_ids = groups.get(int(cid), [int(cid)])
            alphas = alpha_debug[int(cid)]["alphas"]
            for cls_id in np.flatnonzero(ranks == 1).tolist():
                peer_weights = [
                    (int(gid), float(alphas[position]))
                    for position, gid in enumerate(group_ids)
                    if int(gid) != int(cid)
                ]
                supported = [
                    (gid, weight)
                    for gid, weight in peer_weights
                    if int(cls_id) in set(int(x) for x in capsules[gid].label_set)
                ]
                unsupported = [
                    (gid, weight) for gid, weight in peer_weights if gid not in {x[0] for x in supported}
                ]
                drift = float(torch.linalg.vector_norm(
                    new_weight[int(cls_id)].detach().float().cpu()
                    - old_weight[int(cls_id)].detach().float().cpu()
                ).item())
                if old_bias is not None and new_bias is not None:
                    drift += abs(float(new_bias[int(cls_id)].detach().cpu()) - float(old_bias[int(cls_id)].detach().cpu()))
                entries.append({
                    "class_id": int(cls_id),
                    "row_drift_l2": drift,
                    "peer_alpha_supported": float(sum(weight for _gid, weight in supported)),
                    "peer_alpha_unsupported": float(sum(weight for _gid, weight in unsupported)),
                    "supported_peer_ids": [gid for gid, _weight in supported],
                    "unsupported_peer_ids": [gid for gid, _weight in unsupported],
                })
            plastic_fc2_row_audit[int(cid)] = entries
    capacity_guardrails: Dict[int, Dict[str, Any]] = {}
    for cid, state in capacity_after_aggregation.items():
        free_by_layer = {layer: float(info.get("rho0", 0.0)) for layer, info in state.items()}
        min_free = min(free_by_layer.values()) if free_by_layer else 1.0
        level = (
            "critical" if min_free < 0.01 else
            "severe" if min_free < 0.05 else
            "warning" if min_free < 0.10 else
            None
        )
        if level is not None:
            capacity_guardrails[int(cid)] = {
                "level": level,
                "min_rho0": float(min_free),
                "layers": [layer for layer, rho0 in free_by_layer.items() if rho0 < 0.10],
            }

    label_map = {int(cid): int(labels[i]) for i, cid in enumerate(client_ids)}
    cluster_sizes = {
        int(label): int((labels == label).sum())
        for label in sorted(set(int(x) for x in labels.tolist()))
    }
    sim_matrix = np.asarray(cluster_result.get("similarity", np.zeros((0, 0))))
    finite_sim = sim_matrix[(sim_matrix > -1e8) & np.isfinite(sim_matrix)]
    aggregation_apply_time = max(
        0.0, time.perf_counter() - aggregate_round_start - clustering_time
    )
    selective_rows = [
        row for rows in selective_fc2_row_audit.values() for row in rows
    ]
    selective_fc2_summary = {
        "enabled": selective_fc2_enabled,
        "plastic_row_count": int(len(selective_rows)),
        "blocked_row_count": int(sum(bool(row["blocked"]) for row in selective_rows)),
        "blocked_row_ratio": (
            0.0 if not selective_rows else float(sum(bool(row["blocked"]) for row in selective_rows) / len(selective_rows))
        ),
        "blocked_peer_alpha_before_sum": float(sum(row["blocked_peer_alpha_before"] for row in selective_rows)),
        "clients": selective_fc2_row_audit,
    }
    peer_counts = [max(0,len(group)-1) for group in groups.values()]
    positive_counts = [sum(int(gid)!=int(cid) and float(alpha)>0
                           for gid,alpha in zip(item['group_ids'],item['alphas']))
                       for cid,item in alpha_debug.items()]
    peer_stats = dict(mean=float(np.mean(peer_counts)) if peer_counts else 0.,
                      median=float(np.median(peer_counts)) if peer_counts else 0.,
                      p90=float(np.quantile(peer_counts,.9)) if peer_counts else 0.,
                      max=max(peer_counts,default=0),zero_peer_fraction=float(np.mean(np.asarray(peer_counts)==0)) if peer_counts else 0.)
    state_bytes={cid:sum(t.numel()*t.element_size() for t in state.values()) for cid,state in old_states.items()}
    for receiver, group in groups.items():
        for sender in group:
            if sender != receiver:
                _cost.packet('native_dense', sender, receiver, state_bytes[sender])
    return {
        "training_cluster_mode": 'threshold_neighborhood' if paper_graph else 'adaptive_ap',
        "global_cluster_K": None if paper_graph else int(len(set(labels.tolist()))),
        "training_peer_count_stats": peer_stats,
        "positive_alpha_peer_count_stats": _round_float_stats([float(x) for x in positive_counts]),
        "training_edge_density": float(sum(peer_counts)/(len(client_ids)*(len(client_ids)-1))) if len(client_ids)>1 else 0.,
        "dense_model_transfer_upper_bound_bytes": int(sum(state_bytes[gid] for cid,group in groups.items() for gid in group if gid!=cid)),
        "communication_estimate_policy": 'dense state_dict payload; excludes masks, compression, capsules and transport overhead',
        "K_t": int(len(set(int(x) for x in labels.tolist()))),
        "raw_K_t": int(cluster_result["K_t"]),
        "effective_K_t": int(len(set(int(x) for x in labels.tolist()))),
        "silhouette": (
            None
            if not np.isfinite(cluster_result["silhouette"])
            else float(cluster_result["silhouette"])
        ),
        "valid": bool(cluster_result["valid"]),
        "raw_valid": bool(cluster_result["valid"]),
        "aggregation_mode": aggregation_mode,
        "local_transfer_selection": transfer_audit,
        "accepted_peer_client_count": (sum(v['weight'] > 0 for v in transfer_audit.values())
                                       if transfer_audit else None),
        "effective_policy": cluster_policy,
        "fallback_reason": fallback_reason,
        "labels": label_map,
        "groups": groups,
        "cluster_sizes": cluster_sizes,
        "similarity_stats": _round_float_stats(finite_sim.tolist()),
        "group_size_stats": _round_float_stats([float(x) for x in group_sizes]),
        "alpha_stats": _round_float_stats(alpha_values),
        "peer_alpha_sum_stats": _round_float_stats(peer_alpha_sums),
        "peer_aggregated_client_count": int(peer_aggregated_client_count),
        "alpha_debug": alpha_debug,
        "effective_weights": cluster_result.get("effective_weights"),
        "similarity_threshold": cluster_result.get("similarity_threshold"),
        "age_peer_promotions": age_peer_promotions,
        "capacity_after_aggregation": capacity_after_aggregation,
        "capacity_guardrails": capacity_guardrails,
        "plastic_fc2_row_audit": plastic_fc2_row_audit,
        "selective_fc2_row_protection": selective_fc2_summary,
        "cgofed_peer_projection": cgofed_peer_audit,
        "clustering_time": float(clustering_time),
        "aggregation_apply_time": float(aggregation_apply_time),
        "next_valid_cluster": next_valid_cluster,
    }


def _build_shared_context_detector(
    context_detectors: Dict[int, ContextDetector],
    memo_per_class: int,
    max_per_episode: Optional[int],
    seed: int,
    client_ids: Optional[List[int]] = None,
    router_mode: str = "chained",
    require_compatible_calibration: bool = True,
) -> Optional[ContextDetector]:
    """Pool selected clients' per-episode sketches into a context bank.

    ``client_ids=None`` keeps the old global behavior. Passing a collaboration
    group implements the proposal's neighbor/cluster capsule sharing: a client
    routes with context sketches from its decentralized group, not the whole
    system.
    """
    selected = (
        list(context_detectors.values())
        if client_ids is None
        else [context_detectors[cid] for cid in client_ids if cid in context_detectors]
    )
    detectors = [
        det
        for det in selected
        if getattr(det, "activation_memory", None)
    ]
    if not detectors:
        return None
    shared = build_pooled_context_detector(
        detectors,
        memo_per_class=memo_per_class,
        max_per_episode=max_per_episode,
        seed=seed,
        router_mode=router_mode,
        require_compatible_calibration=require_compatible_calibration,
    )
    if shared is None or not shared.activation_memory:
        return None
    return shared


def _evaluate_clients(
    *,
    client_ids: List[int],
    models: Dict[int, DeNICEModel],
    context_detectors: Dict[int, ContextDetector],
    test_data: Dict[str, torch.Tensor],
    per_client_test_data: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
    seen_classes: List[int],
    batch_size: int,
    device: torch.device,
    label: str = "eval",
    progress_every_clients: int = 1,
    progress_every_batches: int = 0,
    use_shared_context: bool = True,
    shared_context_scope: str = "cluster",
    context_groups: Optional[Dict[int, List[int]]] = None,
    shared_context_max_per_episode: Optional[int] = None,
    shared_context_memo_per_class: int = 50,
    shared_context_seed: int = 0,
    router_mode: str = "chained",
    require_compatible_calibration: bool = True,
    route_mode: str = "hard",
    route_topk: int = 1,
    report_nomask: bool = True,
    report_representative_ensemble: bool = True,
) -> Dict[str, Any]:
    metrics = []
    per_client = {}
    total_samples = int(len(test_data.get("y_test", [])))
    eval_start = time.time()

    # Context routing bank. The proposal uses capsule exchange inside
    # decentralized groups, so the default is cluster/neighbor pooling. Global
    # pooling is kept only for ablation/debug because it is slower and less
    # decentralized.
    shared_detector: Optional[ContextDetector] = None
    detector_cache: Dict[Tuple[int, ...], Optional[ContextDetector]] = {}
    shared_context_scope = str(shared_context_scope or "cluster").lower()
    if use_shared_context and shared_context_scope == "global":
        shared_detector = _build_shared_context_detector(
            context_detectors,
            memo_per_class=shared_context_memo_per_class,
            max_per_episode=shared_context_max_per_episode,
            seed=shared_context_seed,
            router_mode=router_mode,
            require_compatible_calibration=require_compatible_calibration,
        )
    if not use_shared_context or shared_context_scope == "local":
        routing_mode = "per-client"
    elif shared_context_scope == "global" and shared_detector is not None:
        routing_mode = "global"
    elif shared_context_scope == "cluster":
        routing_mode = "cluster"
    else:
        routing_mode = "per-client"

    print(
        f"  DeNICE eval start [{label}]: clients={len(client_ids)}, "
        f"test_samples={total_samples}, batch_size={batch_size}, "
        f"routing={routing_mode}, "
        f"episodes={sorted(shared_detector.episode_classes) if shared_detector else 'group/local'}, "
        f"seen_classes={list(seen_classes)}",
        flush=True,
    )
    for pos, cid in enumerate(client_ids, start=1):
        client_start = time.time()
        client_test_data = (per_client_test_data or {}).get(int(cid), test_data)
        detector = context_detectors[cid]
        if routing_mode == "global" and shared_detector is not None:
            detector = shared_detector
        elif routing_mode == "cluster":
            group_ids = (context_groups or {}).get(int(cid), [int(cid)])
            if int(cid) not in group_ids:
                group_ids = [int(cid), *group_ids]
            group_key = tuple(sorted(set(int(x) for x in group_ids)))
            if group_key not in detector_cache:
                detector_cache[group_key] = _build_shared_context_detector(
                    context_detectors,
                    memo_per_class=shared_context_memo_per_class,
                    max_per_episode=shared_context_max_per_episode,
                    seed=shared_context_seed + int(cid),
                    client_ids=list(group_key),
                    router_mode=router_mode,
                    require_compatible_calibration=require_compatible_calibration,
                )
            detector = detector_cache[group_key] or context_detectors[cid]
        client_metrics = evaluate_denice_model(
            models[cid],
            client_test_data,
            device=str(device),
            context_detector=detector,
            seen_classes=seen_classes,
            batch_size=batch_size,
            progress_label=f"eval cid={cid}",
            progress_every_batches=progress_every_batches,
            route_mode=route_mode,
            route_topk=route_topk,
            include_route_diagnostics=True,
        )
        if report_nomask and str(route_mode).lower() != "nomask":
            nomask_metrics = evaluate_denice_model(
                models[cid],
                client_test_data,
                device=str(device),
                context_detector=detector,
                seen_classes=seen_classes,
                batch_size=batch_size,
                route_mode="nomask",
                route_topk=route_topk,
            )
            for key in (
                "loss", "accuracy", "precision_macro", "recall_macro",
                "precision_weighted", "recall_weighted", "f1_macro", "f1_weighted",
            ):
                client_metrics[f"nomask_{key}"] = float(nomask_metrics[key])
        if str(route_mode).lower() == 'local_lda':
            client_metrics['classifier_weight'] = float(
                models[cid].local_classifier.get('blend_weight', 1.))
            # Paired diagnostic on exactly the same test samples, never used
            # for training, model selection or selecting the primary prediction.
            hard_metrics = evaluate_denice_model(
                models[cid], client_test_data, device=str(device), context_detector=detector,
                seen_classes=seen_classes, batch_size=batch_size, route_mode='hard')
            for key in ('accuracy', 'f1_macro', 'recall_macro'):
                client_metrics['hard_' + key] = float(hard_metrics[key])
                client_metrics['gain_vs_hard_' + key] = float(client_metrics[key] - hard_metrics[key])
        metrics.append(client_metrics)
        client_metrics["eval_sample_count"] = int(
            len(client_test_data.get("y_test", []))
        )
        per_client[int(cid)] = client_metrics
        client_elapsed = time.time() - client_start
        should_print = (
            pos == 1
            or pos == len(client_ids)
            or (progress_every_clients > 0 and pos % progress_every_clients == 0)
        )
        if should_print:
            print(
                f"    Eval client {pos}/{len(client_ids)} cid={cid} done: "
                f"samples={client_metrics['eval_sample_count']}, "
                f"acc={client_metrics['accuracy'] * 100:.2f}%, "
                f"f1={client_metrics['f1_macro'] * 100:.2f}%, "
                f"route_acc={client_metrics.get('route_accuracy', 0.0) * 100:.2f}%, "
                + (f"hard_acc={client_metrics['hard_accuracy'] * 100:.2f}%, "
                   f"gain={client_metrics['gain_vs_hard_accuracy'] * 100:+.2f}pp, "
                   if 'hard_accuracy' in client_metrics else '') +
                f"time={client_elapsed:.1f}s, total_elapsed={time.time() - eval_start:.1f}s",
                flush=True,
            )
    if not metrics:
        return {
            "loss": 0.0,
            "accuracy": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "precision_weighted": 0.0,
            "recall_weighted": 0.0,
            "f1_macro": 0.0,
            "f1_weighted": 0.0,
            "route_accuracy": 0.0,
            "route_coverage": 0.0,
            "routing_mode": routing_mode,
            "per_client": {},
            "per_client_accuracy_stats": {"min": None, "mean": None, "max": None},
        }
    numeric_keys = [
        key for key, value in metrics[0].items()
        if isinstance(value, (int, float, np.floating, np.integer))
        and key != 'accuracy_on_covered_classes'
    ]
    averaged = {key: float(np.mean([m[key] for m in metrics])) for key in numeric_keys}
    # Keep the historical client-mean benchmark and additionally expose
    # sample-pooled diagnostics with explicit numerators/denominators.
    coverage_counts = {
        key: sum(int(m.get("coverage_counts", {}).get(key, 0)) for m in metrics)
        for key in ("total", "correct", "covered", "covered_correct",
                    "correct_route", "correct_on_correct_route")
    }
    def coverage_ratio(numerator, denominator):
        count = coverage_counts[denominator]
        return coverage_counts[numerator] / count if count else None
    averaged["coverage_counts"] = coverage_counts
    averaged["pooled_diagnostics"] = {
        "accuracy": coverage_ratio("correct", "total"),
        "route_coverage": coverage_ratio("covered", "total"),
        "accuracy_on_covered_classes": coverage_ratio("covered_correct", "covered"),
        "route_accuracy": coverage_ratio("correct_route", "covered"),
        "accuracy_given_correct_route": coverage_ratio("correct_on_correct_route", "correct_route"),
    }
    route_confusion: Dict[str, Dict[str, int]] = {}
    for metric in metrics:
        for true_ep, row in metric.get("route_confusion", {}).items():
            total_row = route_confusion.setdefault(str(true_ep), {})
            for pred_ep, count in row.items():
                total_row[str(pred_ep)] = int(total_row.get(str(pred_ep), 0) + int(count))
    averaged["per_client"] = per_client
    averaged["routing_mode"] = routing_mode
    averaged["route_mode"] = str(route_mode)
    averaged["route_topk"] = int(route_topk)
    averaged["route_confusion"] = route_confusion
    averaged["per_client_accuracy_stats"] = _round_float_stats(
        [float(m.get("accuracy", 0.0)) for m in metrics]
    )
    averaged["per_client_route_accuracy_stats"] = _round_float_stats(
        [float(m.get("route_accuracy", 0.0)) for m in metrics]
    )
    if report_representative_ensemble:
        representative_ids: List[int] = []
        seen_groups = set()
        for cid in client_ids:
            group = tuple(
                sorted(set(int(x) for x in (context_groups or {}).get(int(cid), [int(cid)])))
            )
            if group in seen_groups:
                continue
            seen_groups.add(group)
            representative_ids.append(min(group))
        representative_ids = [
            cid for cid in representative_ids
            if cid in models and cid in context_detectors
        ]
        if representative_ids:
            averaged["representative_ensemble"] = evaluate_denice_ensemble(
                [(models[cid], context_detectors[cid]) for cid in representative_ids],
                test_data,
                device=str(device),
                seen_classes=seen_classes,
                batch_size=batch_size,
                route_mode=route_mode,
                route_topk=route_topk,
            )
    print(
        f"  DeNICE eval done [{label}]: "
        f"accuracy={averaged['accuracy'] * 100:.2f}%, "
        f"f1={averaged['f1_macro'] * 100:.2f}%, "
        f"route_acc={averaged.get('route_accuracy', 0.0) * 100:.2f}% "
        f"(routing={routing_mode}), "
        f"elapsed={time.time() - eval_start:.1f}s",
        flush=True,
    )
    print(f"  DeNICE coverage audit: {averaged['pooled_diagnostics']}; counts={coverage_counts}", flush=True)
    return averaged


def run_decentralized_denice_il(config: Dict[str, Any]) -> Dict[str, Any]:
    """Run DeNICE with decentralized capsule clustering and age-aware aggregation."""
    from fed_learning.strategies.decentralized.denice_appliance import ApplianceProtocol
    appliance = ApplianceProtocol(config) if config.get("denice_appliance_enabled", False) else None
    set_seed(config.get("random_seed", config.get("seed", 42)))
    output_dir = _resolve_output_dir(config, "decentralized", "denice")
    os.makedirs(output_dir, exist_ok=True)
    from fed_learning.training.denice_provenance import source_identity
    config.update(source_identity())
    source_audit = {key: config.get(key) for key in (
        'source_sha256', 'git_commit', 'denice_continual_width', 'denice_eval_route_mode',
        'denice_router_replay_enabled', 'denice_calibrate_plastic_bn',
        'denice_plasticity_enabled', 'denice_capacity_frontload', 'denice_mature_fraction',
        'denice_elastic_strength', 'denice_elastic_decay',
        'denice_cl_method', 'denice_cl_train_mature', 'denice_cl_logit_scope',
        'denice_der_alpha', 'denice_der_beta', 'denice_der_reduction',
        'denice_ewc_lambda', 'denice_ewc_mode', 'denice_ewc_fisher_samples', 'denice_ewc_fisher_labels',
        'denice_ewc_decay', 'denice_eval_local_validation', 'denice_eval_final_task_only',
        'denice_eval_split_test_by_client', 'denice_eval_require_full_coverage',
        'denice_eval_report_nomask',
        'denice_eval_representative_ensemble', 'denice_validation_fraction',
        'denice_replay_capacity', 'round_checkpoint_every', 'denice_checkpoint_format',
        'denice_cgofed_optimizer', 'denice_cgofed_mu',
        'denice_cgofed_decay', 'denice_cgofed_energy', 'denice_cgofed_max_samples',
        'denice_cgofed_peer_projection', 'seed', 'random_seed')}
    from fed_learning.training.denice_run_audit import method_manifest, optimizer_health
    source_audit.update(method_manifest(config))
    source_audit['runner_file'] = os.path.abspath(__file__)
    source_audit['appliance_enabled'] = bool(config.get('appliance_enabled', False))
    if config.get('appliance_enabled', False):
        source_audit['appliance_guard'] = 'appliance_signature_mature_margin_BASE_veto_v1'
        source_audit['appliance_CAL_policy'] = 'current own task only; no historical raw recertification'
    _write_json(os.path.join(output_dir, 'source_audit.json'), source_audit)
    print(f"DENICE source/config audit: {source_audit}", flush=True)
    if config.get('denice_memory_policy') in ('sketches', 'local_replay'):
        if not (config.get('denice_structural_protection') and config.get('denice_fixed_task_allocation')):
            raise ValueError('Sketch-only routing requires protected structure and fixed allocation.')
        if config.get('denice_refresh_router_memory_after_aggregation', False):
            raise ValueError('Sketch-only protocol cannot refresh historical raw inputs.')

    print("\n" + "=" * 80)
    print("DECENTRALIZED DeNICE-IL")
    print("=" * 80)

    if config.get('candle_v4_original_train'):
        from fed_learning.training.candle_v4_original_train import validate_original_config
        validate_original_config(config)
    if config.get('denice_clean_roles_dir'):
        from fed_learning.data.denice_clean_roles import CleanRoleIncrementalDataLoader, validate_clean_training_config
        validate_clean_training_config(config)
        loader_type = CleanRoleIncrementalDataLoader
        loader_options = {}
        if config.get('appliance_enabled', False):
            from appliance.training_data import ApplianceIncrementalDataLoader
            loader_type = ApplianceIncrementalDataLoader
            loader_options = dict(base_store=config['appliance_base_store'],
                                  role_sha256=config['denice_data_roles_sha256'])
        data_loader = loader_type(config['denice_clean_roles_dir'],
            validation_max_samples=config.get('denice_eval_max_samples',50000) or 50000,
            evaluation_role=config.get('denice_evaluation_data_role','validation'),source_data_dir=config.get('data_dir'),
            **loader_options)
        print(f"Clean roles: backbone=BASE; evaluation={data_loader.evaluation_role.upper()}.",flush=True)
    else:
        data_loader = IncrementalDataLoader(data_dir=config["data_dir"])
    if config.get('candle_v4_original_train'):
        if config.get('denice_clean_roles_dir'):
            raise ValueError('Original TRAIN V4 cannot use clean data roles')
        # Known preprocessing contract; prevent the loader fallback from opening TEST.
        data_loader._input_shape = (39, 1)
    config["input_shape"] = data_loader.input_shape
    config["num_classes"] = config["total_classes"]
    imbalance_controls = normalize_denice_imbalance_config(config)
    config.update(imbalance_controls)
    resume_state = None
    if config.get("resume_state_path"):
        resume_state = _load_denice_continuation_state(str(config["resume_state_path"]))
        if config.get('denice_clean_roles_dir'):
            previous_config=resume_state.get('config',{})
            if (previous_config.get('denice_data_roles_sha256')!=config['denice_data_roles_sha256']
                    or int(previous_config.get('random_seed',42))!=int(config.get('random_seed',42))):
                raise ValueError('Resume must use the same clean role manifest and original training seed; legacy checkpoints forbidden')
            if float(previous_config.get('denice_similarity_threshold',0.5))!=config['denice_similarity_threshold']:
                raise ValueError('Fresh training required to change denice_similarity_threshold; resume must retain the original xi')
        saved_config = resume_state.get("config") or {}
        saved_allocation = saved_config.get('denice_allocation_policy', 'legacy_sequential')
        if config.get('denice_allocation_policy', saved_allocation) != saved_allocation:
            raise ValueError('Fresh training required to change denice_allocation_policy.')
        config['denice_allocation_policy'] = saved_allocation
        for key, default in (('denice_canc_mode', 'legacy'), ('denice_capacity_per_class', {}),
                             ('denice_adapter_mode', 'legacy_output')):
            saved_value = saved_config.get(key, default)
            if config.get(key, saved_value) != saved_value:
                raise ValueError(f'Fresh training required to change {key}.')
            config[key] = saved_value
        for key in ("total_classes", "input_shape", "num_clients", "denice_structural_protection",
                    "denice_fixed_task_allocation", "denice_memory_policy"):
            if key in saved_config and key in config and saved_config[key] != config[key]:
                raise ValueError(
                    f"DeNICE resume config mismatch for {key}: "
                    f"{saved_config[key]!r} != {config[key]!r}"
                )
        for key in ('denice_structural_protection', 'denice_fixed_task_allocation', 'denice_memory_policy'):
            if key in config and key not in saved_config and config[key] not in (False, 'references'):
                raise ValueError(f'Fresh training required to enable {key}; legacy continuation has no such invariant.')
        print(
            "  Restoring DeNICE continuation: "
            f"completed task {resume_state['meta']['completed_task']}, "
            f"resume at task {resume_state['meta']['resume_from_task']}"
        )
    config.setdefault('denice_allocation_policy', 'class_blocks')
    # Replay state is local algorithm state, never model/capsule/peer state.
    if resume_state is not None:
        saved_replay = ReplayConfig.from_dict(saved_config)
        for key, value in asdict(saved_replay).items():
            name = 'denice_replay_' + key
            if name in config and config[name] != value:
                raise ValueError(f'Fresh training required to change {name}.')
            config[name] = value
    replay_config = ReplayConfig.from_dict(config)
    continual_controls = variant_config(config)
    if config.get('denice_eval_local_validation', False) and not 0 < float(config.get('denice_validation_fraction', 0.)) < 1:
        raise ValueError('Local validation reporting requires denice_validation_fraction in (0,1)')
    if resume_state is not None and variant_config(saved_config) != continual_controls:
        raise ValueError('Fresh training required to change DeNICE continual-learning controls')
    stream_replay = continual_controls['method'] in ('der', 'derpp')
    def make_replay():
        return DERReplay(replay_config, continual_controls) if stream_replay else LocalReplay(replay_config)
    continual_width = config.get('denice_continual_width', 0)
    plasticity_controls = plasticity_config(config)
    if plasticity_controls['enabled'] and (
            not replay_config.capacity or config.get('denice_canc_mode') != 'paper'
            or not config.get('denice_fixed_task_allocation', False)):
        raise ValueError('DENICE plasticity requires replay, paper CANC and fixed task allocation')
    if resume_state is not None and plasticity_config(saved_config) != plasticity_controls:
        raise ValueError('Cannot change plasticity controls during continuation; start a fresh run')
    if isinstance(continual_width, bool) or int(continual_width) != continual_width or continual_width < 0:
        raise ValueError('denice_continual_width must be a nonnegative integer')
    if continual_width and not replay_config.capacity:
        raise ValueError('Plastic continual branch requires private replay')
    if resume_state is not None and saved_config.get('denice_continual_width', 0) != continual_width:
        raise ValueError('Fresh training required to change continual branch width')
    if resume_state is not None and bool(saved_config.get('denice_calibrate_plastic_bn', False)) != bool(config.get('denice_calibrate_plastic_bn', False)):
        raise ValueError('Fresh training required to change BN calibration policy')
    classifier_controls = classifier_config(config)
    transfer_controls = transfer_config(config)
    if resume_state is not None and transfer_config(saved_config) != transfer_controls:
        raise ValueError('Fresh training required to change local transfer configuration.')
    router_replay_controls = router_replay_config(config)
    if resume_state is not None and router_replay_config(saved_config) != router_replay_controls:
        raise ValueError('Fresh training required to change router replay configuration.')
    if classifier_controls['enabled'] and not replay_config.capacity:
        raise ValueError('Incremental local classifier requires replay capacity for old-class support.')
    if config.get('denice_eval_route_mode') == 'local_lda' and not classifier_controls['enabled']:
        raise ValueError('local_lda evaluation requires denice_classifier_enabled=true.')
    if resume_state is not None:
        if classifier_config(saved_config) != classifier_controls:
            raise ValueError('Fresh training required to change local classifier configuration.')
    if replay_config.capacity and config.get('denice_memory_policy') == 'sketches':
        raise ValueError('DENICE replay retains local training inputs; use denice_memory_policy=local_replay.')
    if config.get('denice_memory_policy') == 'local_replay' and not replay_config.capacity:
        raise ValueError('local_replay policy requires a positive replay capacity.')
    if resume_state is not None and replay_config.capacity:
        if 'local_replay_states' not in resume_state:
            raise ValueError('Continuation is missing DENICE replay local replay state.')
        replay_memories = {int(cid): (DERReplay.from_state(replay_config, continual_controls, state)
                                     if stream_replay else LocalReplay.from_state(replay_config, state))
                           for cid, state in resume_state['local_replay_states'].items()}
        if set(replay_memories) != set(int(c) for c in resume_state['client_ids']):
            raise ValueError('Continuation replay clients do not match model clients.')
    else:
        replay_memories = {}
    if config.get('denice_canc_mode', 'legacy') not in ('legacy', 'paper'):
        raise ValueError('denice_canc_mode must be legacy or paper.')
    if config['denice_allocation_policy'] not in ('class_blocks', 'legacy_sequential', 'fixed_per_class'):
        raise ValueError('Unknown denice_allocation_policy.')
    if config.get('denice_canc_mode') == 'paper':
        required = {'denice_fixed_task_allocation': True, 'denice_canc_schedule': 'task_end',
                    'denice_capsule_mode': 'paper'}
        for key, expected in required.items():
            if config.get(key) != expected:
                raise ValueError(f'CANDLE paper controller requires {key}={expected!r}.')
    _write_json(
        os.path.join(output_dir, "config_phase_resume.json" if resume_state else "config.json"),
        config,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = get_incremental_strategy(
        "denice",
        **{k: v for k, v in config.items() if k != "algorithm"},
    )
    rounds_per_task = max(1, int(config.get("rounds_per_task", 5)))
    eval_every = max(1, int(config.get("eval_every", rounds_per_task)))
    checkpoint_every = config.get("round_checkpoint_every", 1)
    if checkpoint_every is not None:
        checkpoint_every = max(1, int(checkpoint_every))
    save_round_artifacts = bool(config.get("denice_save_round_artifacts", False))
    checkpoint_format = str(config.get("denice_checkpoint_format", "full")).lower()
    if checkpoint_format not in {"full", "delta"}:
        raise ValueError("denice_checkpoint_format must be 'full' or 'delta'.")
    archive_interval = rounds_per_task if config.get('candle_v5_round_snapshots') else 1
    if config.get('denice_archive_checkpoints',False) and (checkpoint_format!='delta' or checkpoint_every!=archive_interval):
        raise ValueError('Task ZIP archiving requires delta checkpoints every round')
    batch_size = int(config.get("batch_size", 128))
    eval_batch_size = int(config.get("eval_batch_size", 8192))
    post_task_eval = bool(config.get("denice_post_task_eval", True))
    router_update_schedule = _router_update_schedule(config)
    denice_debug = bool(config.get("denice_debug", False))
    denice_debug_store_client_details = bool(
        config.get("denice_debug_store_client_details", False)
    )
    eval_progress_every_clients = max(
        1, int(config.get("denice_eval_progress_every_clients", 1))
    )
    eval_progress_every_batches = max(
        0, int(config.get("denice_eval_progress_every_batches", 0))
    )
    eval_max_clients_raw = config.get("denice_eval_max_clients")
    denice_eval_max_clients = (
        None if eval_max_clients_raw is None else int(eval_max_clients_raw)
    )
    eval_max_samples_raw = config.get("denice_eval_max_samples")
    denice_eval_max_samples = (
        None if eval_max_samples_raw is None else int(eval_max_samples_raw)
    )
    max_clients = config.get("denice_max_clients")
    max_clients = None if max_clients is None else int(max_clients)
    max_train_samples_raw = config.get("denice_max_train_samples_per_client")
    denice_max_train_samples_per_client = (
        None if max_train_samples_raw is None else max(1, int(max_train_samples_raw))
    )
    use_shared_context = bool(config.get("denice_shared_context_eval", True))
    shared_context_scope = str(config.get("denice_shared_context_scope", "cluster")).lower()
    denice_router_mode = str(config.get("denice_router_mode", "chained")).lower()
    router_reference_per_class = max(
        1,
        int(
            config.get(
                "denice_router_reference_per_class",
                config.get("nice_memo_per_class", config.get("memo_per_class", 50)),
            )
        ),
    )
    router_refresh_batch_size = max(
        1, int(config.get("denice_router_refresh_batch_size", 2048))
    )
    shared_context_require_compatible_calibration = bool(
        config.get("denice_shared_context_require_compatible_calibration", True)
    )
    denice_eval_route_mode = str(config.get("denice_eval_route_mode", "hard")).lower()
    denice_eval_route_topk = max(1, int(config.get("denice_eval_route_topk", 1)))
    denice_eval_report_nomask = bool(config.get("denice_eval_report_nomask", True))
    denice_eval_representative_ensemble = bool(
        config.get("denice_eval_representative_ensemble", True)
    )
    shared_ctx_cap_raw = config.get("denice_shared_context_max_per_episode")
    shared_context_max_per_episode = (
        None if shared_ctx_cap_raw is None else int(shared_ctx_cap_raw)
    )
    shared_context_memo_per_class = int(
        config.get("nice_memo_per_class", config.get("memo_per_class", 50))
    )
    initial_template = _make_model(config, device)
    initial_model_state = _cpu_state_dict(initial_template)
    del initial_template

    models: Dict[int, DeNICEModel] = {}
    clients: Dict[int, Any] = {}
    context_detectors: Dict[int, ContextDetector] = {}
    novelty_estimators: Dict[int, NoveltyEstimator] = {}
    prev_ages: Dict[int, Optional[Dict[str, np.ndarray]]] = {}
    ref_data: Dict[int, torch.Tensor] = {}
    ref_labels: Dict[int, torch.Tensor] = {}
    old_ref_banks: Dict[int, Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {}
    old_ref_loss_baselines: Dict[int, Optional[float]] = {}
    canc_plans: Dict[int, Dict[str, Any]] = {}
    last_active_task: Dict[int, int] = {}

    history = {"task_accuracies": [], "task_forgetting": [], "round_metrics": []}
    cluster_history: List[Dict[str, Any]] = []
    adapter_history: List[Dict[str, Any]] = []
    debug_history: List[Dict[str, Any]] = []

    num_tasks = data_loader.get_num_tasks()
    config['_denice_num_tasks'] = num_tasks
    task_start = int(config.get("task_start", 0))
    task_end = int(config.get("task_end", num_tasks - 1))

    if resume_state is not None:
        algorithm_states = resume_state["client_algorithm_states"]
        for cid_raw in resume_state.get("client_ids", []):
            cid = int(cid_raw)
            model_state = resume_state["client_model_states"].get(
                cid, resume_state["client_model_states"].get(str(cid))
            )
            algorithm_state = algorithm_states.get(cid, algorithm_states.get(str(cid), {}))
            denice_state = (algorithm_state or {}).get("denice", algorithm_state or {})
            if model_state is None:
                raise ValueError(f"Continuation missing model state for client {cid}.")
            model = _make_model(config, device)
            detector = ContextDetector(
                memo_per_class=int(config.get("nice_memo_per_class", config.get("memo_per_class", 50))),
                router_mode=denice_router_mode,
                router_reference_per_class=router_reference_per_class,
            )
            # Recreate adapter modules before their tensor state can load.
            restore_denice_state(model, detector, denice_state)
            if continual_controls['method'] == 'cgofed' and int(resume_state['meta']['completed_task']) >= 0:
                projection_state = getattr(model, 'cgofed_projection_state', None)
                if (
                    not isinstance(projection_state, dict)
                    or int(projection_state.get('schema_version', -1)) != 1
                    or int(projection_state.get('completed_local_tasks', 0)) < 1
                ):
                    raise ValueError(
                        f"DeNICE+CGoFed continuation is missing the client-local projection bank for client {cid}. "
                        "Use the matching full continuation checkpoint or start a fresh run."
                    )
            missing, unexpected = model.load_state_dict(model_state, strict=False)
            if missing or unexpected:
                raise ValueError(
                    f"Continuation model mismatch for client {cid}: "
                    f"missing={list(missing)}, unexpected={list(unexpected)}"
                )
            if hasattr(model, "freeze_bn_for_mature"):
                model.freeze_bn_for_mature()
            models[cid] = model.to(device)
            context_detectors[cid] = detector
            novelty_state = resume_state["novelty_states"].get(
                cid, resume_state["novelty_states"].get(str(cid))
            )
            novelty = NoveltyEstimator(
                layer_weights=(novelty_state or {}).get(
                    "layer_weights", getattr(trainer, "novelty_layer_weights", None)
                )
            )
            novelty.load_state(novelty_state)
            novelty_estimators[cid] = novelty

        prev_ages = _resume_clone(resume_state.get("prev_ages") or {})
        old_ref_banks = _resume_clone(resume_state.get("old_ref_banks") or {})
        old_ref_loss_baselines = _resume_clone(
            resume_state.get("old_ref_loss_baselines") or {}
        )
        last_active_task = {
            int(cid): int(task)
            for cid, task in (resume_state.get("last_active_task") or {}).items()
        }
        history = _resume_clone(resume_state.get("history") or history)
        cluster_history = _resume_clone(resume_state.get("cluster_history") or [])
        adapter_history = _resume_clone(resume_state.get("adapter_history") or [])
        debug_history = _resume_clone(resume_state.get("debug_history") or [])
        requested_task = task_start
        task_start = int(resume_state["meta"]["resume_from_task"])
        if config.get('candle_v4_original_train') and task_start != requested_task:
            raise ValueError(f'Checkpoint resumes at Task {task_start}, requested Task {requested_task}')
        if not 0 <= task_start <= task_end < num_tasks:
            raise ValueError("Checkpoint resume task is outside requested task range")
        _restore_rng_state(resume_state.get("rng_state"))

    if resume_state and appliance:
        from fed_learning.training.denice_overlay_resume import restore as restore_overlay
        recovery_rng = _snapshot_rng_state()
        try:
            recovery = restore_overlay(appliance, resume_state, data_loader,
                                       _split_local_validation, _stratified_limit_client_task_data)
        finally:
            _restore_rng_state(recovery_rng)
        _write_json(os.path.join(output_dir, 'overlay_recovery.json'), {
            'source': config['resume_state_path'], 'recovery': recovery,
            'resume_from_task': task_start,
            'private_state_in_checkpoint': True})
        print(f'  Row overlay restored: {recovery}', flush=True)
    elif resume_state and resume_state.get('config', {}).get('denice_appliance_enabled'):
        raise ValueError('Cannot silently disable row overlay when resuming')

    appliance_service = None
    if config.get('appliance_enabled', False):
        from appliance.training_service import ApplianceTrainingService
        appliance_service = ApplianceTrainingService(config,
            (resume_state or {}).get('appliance_service_state'))
    elif (resume_state or {}).get('appliance_service_state'):
        raise ValueError('Cannot silently disable APPLIANCE while resuming its checkpoint')
    v4_shadow = None
    if config.get('candle_v4_full_service'):
        if config['candle_v4_full_service'].get('version') == 'denice_v6_margin_top2':
            from fed_learning.training.candle_v4_original_train import OriginalTrainService
            service_type = OriginalTrainService
        else:
            from fed_learning.training.candle_v4_service import FullCoverageService
            service_type = FullCoverageService
        v4_shadow = service_type(config['candle_v4_full_service'],
            (resume_state or {}).get('candle_v4_shadow_state'))
    elif config.get('candle_v4_expert_bank'):
        from fed_learning.training.candle_v4_bank import ExpertBank
        v4_shadow = ExpertBank(config['candle_v4_expert_bank'],
                              (resume_state or {}).get('candle_v4_shadow_state'))
    elif config.get('candle_v4_shadow'):
        from fed_learning.training.candle_v4_shadow import ShadowService
        v4_shadow = ShadowService(config['candle_v4_shadow'],
                                  (resume_state or {}).get('candle_v4_shadow_state'))
    elif (resume_state or {}).get('candle_v4_shadow_state'):
        raise ValueError('Cannot silently disable a resumed V4 draft bank')
    round_resume = (resume_state or {}).get('round_state')
    if round_resume:
        for key in ('rounds_per_task', 'batch_size', 'nice_phase_epochs', 'denice_max_train_samples_per_client',
                    'denice_amp_enabled', 'denice_max_batches_per_epoch'):
            if config.get(key) != saved_config.get(key):
                raise ValueError(f'Round resume training configuration changed: {key}')
        if round_resume.get('version') != 'denice_round_boundary_v1':
            raise ValueError('Unsupported round boundary state')

    appliance_probe=None
    if config.get('appliance_current_native_manifest'):
        if config.get('appliance_native_probe_manifest'):
            raise ValueError('Choose current-only lifecycle or historical diagnostic, not both')
        from appliance.current_native_lifecycle import CurrentNativeLifecycleObserver
        appliance_probe=CurrentNativeLifecycleObserver(config)
        appliance_probe.observe('resume_restored',models,context_detectors,task_start,-1,[])
    elif config.get('appliance_native_probe_manifest'):
        from appliance.native_lifecycle import NativeLifecycleObserver
        appliance_probe=NativeLifecycleObserver(config)
        appliance_probe.observe('resume_restored',models,context_detectors,task_start,-1,[])

    for task_id in range(task_start, task_end + 1):
        print(f"\n{'=' * 80}\nTASK {task_id}/{num_tasks - 1} - Decentralized DeNICE-IL\n{'=' * 80}")
        new_classes = data_loader.get_task_classes(task_id)
        active_ids = []
        new_model_init_diffs: List[float] = []
        bootstrap_events: List[Dict[str, Any]] = []
        task_debug = {
            "type": "task_start",
            "task": int(task_id),
            "new_classes": [int(c) for c in new_classes],
            "client_data": {},
        }
        for cid in data_loader.get_all_client_ids():
            if config.get('candle_v4_native_fixture') and cid not in config['candle_v4_native_fixture']['client_ids']:
                continue
            X, y = data_loader.get_client_data(cid, task_id)
            if (
                denice_max_train_samples_per_client is not None
                and len(y) > denice_max_train_samples_per_client
            ):
                X, y = _stratified_limit_client_task_data(
                    X,
                    y,
                    denice_max_train_samples_per_client,
                    seed=(
                        int(config.get("random_seed", config.get("seed", 42)))
                        + 10_000 * int(task_id)
                        + int(cid)
                    ),
                )
            if len(y) > 0:
                # Apply the smoke/debug client cap before constructing models
                # and client state; the previous post-loop slice allocated
                # unused models for every active client.
                if max_clients is not None and len(active_ids) >= max_clients:
                    continue
                active_ids.append(int(cid))
                task_debug["client_data"][int(cid)] = {
                    "num_samples": int(len(y)),
                    "class_hist": _count_histogram(y),
                    "labels": sorted(int(c) for c in set(y.detach().cpu().tolist())),
                }
                fraction = float(config.get('denice_validation_fraction', 0.0))
                X, y, validation_X, validation_y = _split_local_validation(
                    X, y, fraction, int(config.get('seed', 42)) + task_id * 10000 + int(cid))
                data = {"X_train": X, "y_train": y}
                if cid not in clients:
                    clients[cid] = create_client(cid, X, y, {**config, "algorithm": "denice"})
                    saved_scaler = ((resume_state or {}).get('client_runtime_states', {}).get(int(cid), {})
                                    .get('grad_scaler'))
                    if saved_scaler is not None:
                        clients[cid]._nice_grad_scaler = torch.amp.GradScaler('cuda', enabled=True)
                        clients[cid]._nice_grad_scaler.load_state_dict(saved_scaler)
                else:
                    update_client_data(clients[cid], data, task_id, new_classes)
                if cid not in models:
                    source_id = (
                        _bootstrap_source_client(models, context_detectors)
                        if task_id > 0
                        else None
                    )
                    if source_id is None:
                        models[cid] = _make_model(config, device)
                        models[cid].load_state_dict(
                            {k: v.to(device) for k, v in initial_model_state.items()},
                            strict=False,
                        )
                        context_detectors[cid] = ContextDetector(
                            memo_per_class=int(config.get("nice_memo_per_class", config.get("memo_per_class", 50))),
                            router_mode=denice_router_mode,
                            router_reference_per_class=router_reference_per_class,
                        )
                        bootstrap_events.append(
                            {
                                "client_id": int(cid),
                                "bootstrap_policy": "initial_template",
                                "bootstrap_source": None,
                                "param_distance_to_initial": 0.0,
                            }
                        )
                    else:
                        models[cid] = _bootstrap_denice_model(
                            models[source_id], config, device
                        )
                        source_detector_state = snapshot_denice_state(
                            models[source_id], context_detectors[source_id]
                        ).get("context_detector")
                        # Binary descriptors may travel; raw inputs never cross clients.
                        if source_detector_state:
                            source_detector_state['reference_input_memory'] = {}
                        context_detectors[cid] = ContextDetector(
                            memo_per_class=int(config.get("nice_memo_per_class", config.get("memo_per_class", 50))),
                            router_mode=denice_router_mode,
                            router_reference_per_class=router_reference_per_class,
                        )
                        # The new model is an exact clone at this point, so the
                        # source detector's sketches/calibration are compatible.
                        restore_context_detector(
                            context_detectors[cid], source_detector_state
                        )
                        bootstrap_events.append(
                            {
                                "client_id": int(cid),
                                "bootstrap_policy": "representative_clone",
                                "bootstrap_source": int(source_id),
                                "param_distance_to_source": _param_max_abs_diff(
                                    _cpu_state_dict(models[cid]),
                                    _cpu_state_dict(models[source_id]),
                                ),
                                "param_distance_to_initial": _param_max_abs_diff(
                                    _cpu_state_dict(models[cid]), initial_model_state
                                ),
                            }
                        )
                    new_model_init_diffs.append(
                        _param_max_abs_diff(_cpu_state_dict(models[cid]), initial_model_state)
                    )
                    if source_id is not None and source_id in novelty_estimators:
                        novelty_estimators[cid] = novelty_estimators[source_id].clone()
                        bootstrap_events[-1]["novelty_bootstrap"] = "source_clone"
                        bootstrap_events[-1]["novelty_source_has_history"] = bool(
                            novelty_estimators[source_id].has_history()
                        )
                    else:
                        novelty_estimators[cid] = NoveltyEstimator(
                            layer_weights=getattr(trainer, "novelty_layer_weights", None)
                        )
                        bootstrap_events[-1]["novelty_bootstrap"] = "empty_initial"
                    prev_ages[cid] = None
                    old_ref_banks[cid] = {}
                    old_ref_loss_baselines[cid] = None
                elif last_active_task.get(int(cid), task_id - 1) < task_id - 1:
                    source_id = _bootstrap_source_client(
                        models, context_detectors, exclude_client=int(cid)
                    )
                    if source_id is not None:
                        updated_distance = _catch_up_rejoining_model(
                            models[cid], models[source_id], device
                        )
                        bootstrap_events.append(
                            {
                                "client_id": int(cid),
                                "bootstrap_policy": "rejoining_plastic_catch_up",
                                "bootstrap_source": int(source_id),
                                "missed_tasks": int(task_id - last_active_task[int(cid)] - 1),
                                "catch_up_param_distance": float(updated_distance),
                            }
                        )
                last_active_task[int(cid)] = int(task_id)

                clients[cid].X_validation = validation_X
                clients[cid].y_validation = validation_y
                if appliance is not None:
                    appliance.add_local_task(int(cid), validation_X, validation_y, y)

        active_ids = sorted(active_ids)
        if appliance_probe:
            appliance_probe.observe('task_membership',models,context_detectors,task_id,-1,active_ids)
        print(f"  Active DeNICE clients: {len(active_ids)}")
        if not active_ids:
            continue
        task_debug["new_model_count"] = len(new_model_init_diffs)
        # ``False`` when no model was created in this task; reporting ``True``
        # for an empty list previously looked like a late client had silently
        # been initialized from the random template.
        task_debug["new_model_shared_init"] = bool(
            new_model_init_diffs and max(new_model_init_diffs) <= 1e-12
        )
        task_debug["new_model_max_init_param_diff"] = (
            max(new_model_init_diffs) if new_model_init_diffs else None
        )
        task_debug["active_client_count"] = len(active_ids)
        task_debug["total_samples"] = int(
            sum(v["num_samples"] for v in task_debug["client_data"].values())
        )
        task_debug["bootstrap_events"] = bootstrap_events
        if not (round_resume is not None and task_id == task_start):
            debug_history.append(task_debug)
        if denice_debug:
            print(
                "  DeNICE debug: "
                f"new_model_shared_init={task_debug['new_model_shared_init']}, "
                f"new_model_max_init_param_diff={task_debug['new_model_max_init_param_diff']}, "
                f"samples={task_debug['total_samples']}"
            )

        resuming_round = round_resume is not None and task_id == task_start
        if appliance_service:
            appliance_service.begin_task(task_id, active_ids, models)
        if v4_shadow and hasattr(v4_shadow, 'begin_task'):
            v4_shadow.begin_task(task_id)
        if resuming_round:
            if active_ids != round_resume['active_ids']:
                raise ValueError('Round resume active client membership changed')
            canc_plans = _resume_clone(round_resume['canc_plans'])
            ref_data = {int(cid): value.to(device) for cid,value in round_resume['ref_data'].items()}
            ref_labels = {int(cid): value.to(device) for cid,value in round_resume['ref_labels'].items()}
            for cid in active_ids:
                scaler = round_resume.get('client_scalers', {}).get(cid)
                if scaler is not None:
                    clients[cid]._nice_grad_scaler = torch.amp.GradScaler('cuda', enabled=True)
                    clients[cid]._nice_grad_scaler.load_state_dict(scaler)
            _restore_rng_state(resume_state['rng_state'])
        else:
            for cid in active_ids:
                old_ref_banks.setdefault(cid, {})
                old_ref_loss_baselines.setdefault(cid, None)
                prep = _prepare_client_task(
                    cid=cid,
                    task_id=task_id,
                    num_tasks=num_tasks,
                    new_classes=new_classes,
                    model=models[cid],
                    client=clients[cid],
                    trainer=trainer,
                    config=config,
                    device=device,
                    context_detector=context_detectors[cid],
                    novelty_estimator=novelty_estimators[cid],
                    prev_ages=prev_ages.get(cid),
                    old_ref_bank=old_ref_banks.get(cid),
                    old_ref_loss_baseline=old_ref_loss_baselines.get(cid),
                )
                if appliance_probe:
                    appliance_probe.observe_client('task_prepared',cid,models,context_detectors,task_id,-1,active_ids,
                        extra={'canc_plan':prep['plan']})
                canc_plans[cid] = prep["plan"]
                # Task preparation changes the feature space. Do not evaluate a
                # stale auxiliary readout from the preceding task/checkpoint.
                models[cid].local_classifier = None
                ref_data[cid] = prep["ref_data"]
                ref_labels[cid] = prep.get("ref_labels", torch.empty(0, dtype=torch.long))
                if config.get('denice_memory_policy', 'references') in ('sketches', 'local_replay'):
                    detector = context_detectors[cid]
                    detector.retain_reference_inputs = False
                    detector.reference_input_memory = {}
                    old_ref_banks[cid] = {}
                    old_ref_loss_baselines[cid] = None
                    if getattr(detector, 'stable_feature_mask', None) is None:
                        # First-task selected units become the permanent routing subspace.
                        detector.stable_feature_mask = np.concatenate([
                            np.asarray(models[cid].unit_ranks[layer]) >= 1
                            for layer in ('conv1', 'conv2', 'conv3', 'gru')
                        ])
                        if not detector.stable_feature_mask.any():
                            raise ValueError('Sketch routing requires a nonempty protected feature subspace.')
            canc_action_counts: Dict[str, int] = {}
            for plan in canc_plans.values():
                for layer_info in plan.get("layers", {}).values():
                    action = str(layer_info.get("action", "UNKNOWN"))
                    canc_action_counts[action] = int(canc_action_counts.get(action, 0)) + 1
            debug_history.append(
                {
                    "type": "canc_reachability",
                    "task": int(task_id),
                    "action_counts": canc_action_counts,
                    "thresholds": CANCConfig.from_dict(config).__dict__,
                }
            )
            if denice_debug:
                debug_history.append(
                    {
                        "type": "canc_plan",
                        "task": int(task_id),
                        "clients": {
                            int(cid): {
                                "novelty": float(canc_plans[cid].get("novelty", 0.0)),
                                "actions": {
                                    name: info.get("action")
                                    for name, info in canc_plans[cid].get("layers", {}).items()
                                },
                                "capacity": {
                                    name: {
                                        "rho0": float(info.get("rho0", 0.0)),
                                        "rhom": float(info.get("rhom", 0.0)),
                                        "retired": float(info.get("retired", 0.0)),
                                        "u": float(info.get("u", 0.0)),
                                        "kappa": float(info.get("kappa", 0.0)),
                                        "pressure_capacity": float(info.get("pressure_capacity", 0.0)),
                                        "pressure_consumption": float(info.get("pressure_consumption", 0.0)),
                                        "pressure_validation": float(info.get("pressure_validation", 0.0)),
                                        "pressure_novelty": float(info.get("pressure_novelty", 0.0)),
                                        "val_loss_delta": float(info.get("val_loss_delta", 0.0)),
                                    }
                                    for name, info in canc_plans[cid].get("layers", {}).items()
                                },
                                "adapters_to_add": list(canc_plans[cid].get("adapters_to_add", [])),
                                "val_loss_delta": float(canc_plans[cid].get("val_loss_delta", 0.0)),
                                "thresholds": canc_plans[cid].get("thresholds", {}),
                                "is_global_first_task": bool(
                                    canc_plans[cid].get("is_global_first_task", False)
                                ),
                                "has_novelty_baseline": bool(
                                    canc_plans[cid].get("has_novelty_baseline", False)
                                ),
                                "recycling": canc_plans[cid].get("recycling", {}),
                            }
                            for cid in active_ids
                        },
                    }
                )

        if config.get('candle_v4_graph_preflight_only'):
            from fed_learning.training.candle_v4_preflight import capture_prepared_graph
            prepared_graph, preflight_cost = capture_prepared_graph(models=models,clients=clients,
                detectors=context_detectors,active_ids=active_ids,task=task_id,config=config,
                ref_data=ref_data,ref_labels=ref_labels)
            boundary=dict(version='denice_round_boundary_v1',next_round=0,prepared_before_optimizer=True,
                active_ids=active_ids,canc_plans=canc_plans,ref_data=ref_data,ref_labels=ref_labels,
                previous_valid_cluster=None,consecutive_self_only_rounds=0,task_final_round_eval_metrics=None,
                cluster_summary=prepared_graph,losses={},client_scalers={})
            state=_build_denice_continuation_state(task_id=task_id,config=config,models=models,
                context_detectors=context_detectors,novelty_estimators=novelty_estimators,prev_ages=prev_ages,
                old_ref_banks=old_ref_banks,old_ref_loss_baselines=old_ref_loss_baselines,last_active_task=last_active_task,
                history=history,cluster_history=cluster_history,adapter_history=adapter_history,debug_history=debug_history,
                replay_memories=replay_memories,round_state=boundary,clients=clients)
            path=os.path.join(output_dir,'prepared_state.pt')
            torch.save(state,path+'.tmp');os.replace(path+'.tmp',path)
            _write_json(os.path.join(output_dir,'prepared_graph.json'),dict(graph=prepared_graph,cost=preflight_cost,
                current_train_BASE_counts={cid:_count_histogram(clients[cid].y_train) for cid in active_ids}))
            return dict(output_dir=output_dir,preflight_only=True,current_task_optimizer_steps=0)

        delta_base_path: Optional[str] = None
        previous_round_checkpoint_path: Optional[str] = None
        previous_model_states: Dict[int, OrderedDict[str, torch.Tensor]] = {}
        if checkpoint_every is not None and checkpoint_format == "delta":
            delta_base_path = _base_checkpoint_path(output_dir, task_id)
            if resuming_round:
                # Never overwrite the base of an existing delta chain.
                delta_base_path = os.path.join(output_dir,
                    f"checkpoint_task_{task_id}_resume_round_{round_resume['next_round']}_base.pt")
            save_task_base_checkpoint(
                delta_base_path,
                task_id=task_id,
                client_ids=active_ids,
                models=models,
                client_algorithm_states=_client_algorithm_states(
                    active_ids, models, context_detectors
                ),
                config=config,
                seen_classes=_seen_classes(data_loader, task_id),
            )
            update_checkpoint_index(
                output_dir,
                {
                    "kind": "base",
                    "task_id": int(task_id),
                    "round_id": -1,
                    "path": os.path.basename(delta_base_path),
                    "checkpoint_type": "denice_delta_base",
                },
            )
            previous_model_states = cpu_client_model_states(active_ids, models)
            print(f"   Task base checkpoint saved: {delta_base_path}")
            if config.get('denice_archive_checkpoints',False):
                compress_checkpoint(delta_base_path,budget_gib=config.get('denice_checkpoint_storage_budget_gib'))

        previous_valid_cluster: Optional[Dict[str, Any]] = None
        consecutive_self_only_rounds = 0
        task_final_round_eval_metrics: Optional[Dict[str, Any]] = None
        round_start = round_resume['next_round'] if resuming_round else 0
        if resuming_round:
            previous_valid_cluster = _resume_clone(round_resume['previous_valid_cluster'])
            consecutive_self_only_rounds = round_resume['consecutive_self_only_rounds']
            task_final_round_eval_metrics = _resume_clone(round_resume['task_final_round_eval_metrics'])
            cluster_summary = _resume_clone(round_resume['cluster_summary'])
            losses = _resume_clone(round_resume['losses'])
            # Model creation, loading own current BASE and delta-base I/O must
            # not perturb the exact training random stream of the checkpoint.
            _restore_rng_state(resume_state['rng_state'])
        for round_id in range(round_start, rounds_per_task):
            print(f"  Round {round_id}/{rounds_per_task - 1}")
            start = time.time()
            losses: Dict[int, float] = {}
            client_round_debug: Dict[int, Dict[str, Any]] = {}
            train_time_total = 0.0
            context_time_total = 0.0
            context_sample_time_total = 0.0
            context_encode_time_total = 0.0
            router_fit_time_total = 0.0
            context_reference_sample_count = 0
            nice_loss_semantics: Dict[int, Dict[str, Any]] = {}
            client_imbalance_controls: Dict[int, Dict[str, Any]] = {}
            before_local_states = ({cid: _state_dict(models[cid]) for cid in active_ids}
                                   if config.get('denice_aggregation_update_mode') == 'local_delta' else None)
            for cid in active_ids:
                model = models[cid]
                client = clients[cid]
                client.setup_for_gpu(model, str(device))
                model.local_classifier = None
                client_train_start = time.time()
                result = client.train(
                    trainer=trainer,
                    epochs=max(1, int(config.get("nice_phase_epochs", 1))),
                    batch_size=batch_size,
                    lr=float(config.get("learning_rate", 0.001)),
                    global_params=None,
                    is_last_task=(task_id == num_tasks - 1),
                    phase_offset=round_id,
                    max_phases_override=1,
                    amp_enabled=bool(config.get("denice_amp_enabled", True)),
                    amp_initial_scale=config.get("denice_amp_initial_scale"),
                    denice_elastic_strength=(plasticity_controls['strength'] if plasticity_controls['enabled'] else 0.),
                    continual_controls=continual_controls,
                    local_replay=(replay_memories.setdefault(cid, make_replay())
                                  if replay_config.capacity else None),
                    **imbalance_controls,
                    **(appliance_service.training_hooks(cid, model) if appliance_service else
                       appliance_probe.training_hooks(cid,model) if appliance_probe else {}),
                )
                client_train_time = time.time() - client_train_start
                history.setdefault('continual_losses', []).append(
                    {'task': task_id, 'round': round_id, 'client_id': cid, **result.get('continual', {})})
                if 'cgofed_projection' in result:
                    history.setdefault('cgofed_local_projection', []).append({
                        'task': int(task_id), 'round': int(round_id),
                        'client_id': int(cid), **result['cgofed_projection'],
                    })
                health = optimizer_health(result)
                _append_jsonl(os.path.join(output_dir, 'optimizer_health.jsonl'),
                              {'task': task_id, 'round': round_id, 'client_id': int(cid), **health})
                optimizer_health(result, fail_on_zero=bool(config.get('denice_fail_on_zero_update', False)))
                if result.get('skipped_optimizer_steps', 0):
                    print(f"    Optimizer audit client={cid}: "
                          f"steps={result['optimizer_steps']}, "
                          f"skipped={result['skipped_optimizer_steps']}, "
                          f"amp={result.get('amp', {})}", flush=True)
                train_time_total += client_train_time
                losses[cid] = float((result or {}).get("loss", 0.0))
                client_imbalance_controls[int(cid)] = dict(
                    (result or {}).get("imbalance_control", {})
                )
                if 'replay' in result:
                    client_imbalance_controls[int(cid)]['replay'] = result['replay']
                if bool(config.get("denice_log_loss_semantics", True)):
                    nice_loss_semantics[int(cid)] = _nice_loss_semantics_diagnostic(
                        model,
                        client.X_train,
                        client.y_train,
                        device,
                        max_samples=int(config.get("denice_loss_semantics_max_samples", 64)),
                    )
                # Keep the reserve during the task as well as at task end;
                # otherwise a single local NICE phase can transiently consume
                # all plastic units before CANC/aggregation can react.
                reserve_after_train = _enforce_minimum_free_capacity(
                    model,
                    canc_plans.get(cid, {}).get("start_ages", prev_ages.get(cid)),
                    float(config.get("denice_min_free_capacity_ratio", 0.10)),
                )
                update_freeze_masks(model)
                if hasattr(model, "freeze_bn_for_mature"):
                    model.freeze_bn_for_mature()
                context_start = time.time()
                if _should_update_local_router_context(
                    round_id, router_update_schedule
                ):
                    context_profile = _update_local_nice_context_memory(
                        context_detectors[cid],
                        model,
                        client.X_train,
                        client.y_train,
                        task_id,
                        context_detectors[cid].episode_classes[task_id],
                        str(device),
                        fit_router=(router_update_schedule == "every_round"),
                    )
                else:
                    context_profile = {
                        "sample_time": 0.0,
                        "encode_time": 0.0,
                        "fit_time": 0.0,
                        "reference_sample_count": 0,
                        "skipped": True,
                        "skip_reason": "task_end_schedule_non_initial_round",
                    }
                context_time = time.time() - context_start
                context_time_total += context_time
                context_sample_time_total += float(context_profile["sample_time"])
                context_encode_time_total += float(context_profile["encode_time"])
                router_fit_time_total += float(context_profile["fit_time"])
                context_reference_sample_count += int(
                    context_profile["reference_sample_count"]
                )
                client_round_debug[int(cid)] = {
                    "loss": losses[cid],
                    "train_time": client_train_time,
                    "context_update_time": context_time,
                    "context_profile": context_profile,
                    "num_samples": int(len(client.y_train)),
                    "class_hist": _count_histogram(client.y_train),
                    "adapter_usage": compute_adapter_usage(model),
                    "capacity_after_train": _capacity_debug(model),
                    "capacity_reserve_released": reserve_after_train,
                    "nice_loss_semantics": nice_loss_semantics.get(int(cid)),
                }
                if appliance_probe:
                    appliance_probe.observe_client('after_local_and_context',cid,models,context_detectors,
                        task_id,round_id,active_ids,extra={'training':result,'capacity_reserve_released':reserve_after_train})

            capsule_start = time.time()
            capsules = {
                cid: _build_round_capsule(
                    cid=cid,
                    task_id=task_id,
                    round_id=round_id,
                    model=models[cid],
                    client=clients[cid],
                    context_detector=context_detectors[cid],
                    ref_data=ref_data[cid],
                    ref_labels=ref_labels.get(cid),
                    loss=losses[cid],
                    config=config,
                )
                for cid in active_ids
            }
            capsule_time = time.time() - capsule_start
            aggregation_start = time.time()
            cluster_summary = _aggregate_round(
                client_ids=active_ids,
                models=models,
                capsules=capsules,
                config=config,
                device=device,
                previous_valid_cluster=previous_valid_cluster,
                before_local_states=before_local_states,
                clients=clients,
                replay_memories=replay_memories,
            )
            if appliance_probe:
                appliance_probe.observe('after_aggregation_and_age_merge',models,context_detectors,
                    task_id,round_id,active_ids,extra={'groups':cluster_summary.get('groups',{})})
            if appliance_service:
                for cid in active_ids:
                    appliance_service.protect(models[cid])
            previous_valid_cluster = cluster_summary.pop("next_valid_cluster", None)
            aggregation_time = time.time() - aggregation_start
            if transfer_controls['enabled']:
                selected = cluster_summary['local_transfer_selection']
                mean_weight = float(np.mean([v['weight'] for v in selected.values()]))
                print(f"    DENICE local transfer: accepted={cluster_summary['accepted_peer_client_count']}/"
                      f"{len(active_ids)}, mean_mix={mean_weight:.3f} (validation/replay proxy)", flush=True)
            collaboration_guard, consecutive_self_only_rounds = (
                _update_collaboration_guard(
                    cluster_summary,
                    len(active_ids),
                    consecutive_self_only_rounds,
                    config,
                )
            )
            cluster_summary["collaboration_guard"] = collaboration_guard
            if collaboration_guard["collapsed"]:
                print(
                    "    DeNICE collaboration guard: "
                    f"streak={collaboration_guard['consecutive_self_only_rounds']}/"
                    f"{collaboration_guard['max_consecutive_self_only_rounds']}, "
                    f"failed={collaboration_guard['failed_checks']}, "
                    f"effective_K={cluster_summary.get('effective_K_t')}/{len(active_ids)}, "
                    f"group_mean={collaboration_guard['mean_group_size']:.3f}, "
                    f"peer_alpha_mean={collaboration_guard['mean_peer_alpha']:.6f}",
                    flush=True,
                )
            if collaboration_guard["triggered"]:
                failure = {
                    "task": int(task_id),
                    "round": int(round_id),
                    "guard": collaboration_guard,
                    "cluster": cluster_summary,
                }
                _write_json(
                    os.path.join(output_dir, "collaboration_guard_failure.json"),
                    failure,
                )
                raise RuntimeError(
                    "DeNICE collaboration collapsed to self-only/zero-peer aggregation "
                    f"for {consecutive_self_only_rounds} consecutive rounds; "
                    f"see {os.path.join(output_dir, 'collaboration_guard_failure.json')}"
                )
            # Calibrate before the final ROUND metric/checkpoint, not only the
            # later task summary. Use private training inputs exclusively.
            if config.get('denice_calibrate_plastic_bn', False) and round_id == rounds_per_task - 1:
                for cid in active_ids:
                    model = models[cid]
                    original_device = next(model.parameters()).device
                    model.to(device)
                    try:
                        inputs = clients[cid].X_train
                        if plasticity_controls['enabled']:
                            inputs = balanced_calibration_inputs(
                                inputs, clients[cid].y_train, replay_memories.get(cid),
                                seed=int(config.get('seed', 42)) + cid)
                        audit = calibrate_plastic_bn(model, inputs,
                                                     seed=int(config.get('seed', 42)) + cid)
                    finally:
                        model.to(original_device)
                    history.setdefault('bn_calibration', []).append(
                        {'task': task_id, 'round': round_id, 'client_id': cid, **audit})
            for cid in active_ids:
                refresh_started = time.perf_counter()
                context_detectors[cid].mark_router_stale("encoder_changed_after_aggregation")
                if config.get('denice_memory_policy', 'references') in ('sketches', 'local_replay'):
                    _update_local_nice_context_memory(
                        context_detectors[cid], models[cid], clients[cid].X_train,
                        clients[cid].y_train, task_id, context_detectors[cid].episode_classes[task_id], str(device), fit_router=True,
                    )
                    context_detectors[cid].mark_router_fresh(task_id=task_id, round_id=round_id)
                _cost.PEER[cid]['router_refresh_s'] += time.perf_counter() - refresh_started
            if router_replay_controls['enabled']:
                cluster_summary['router_replay'] = {}
                for cid in active_ids:
                    replay_started = time.perf_counter()
                    cluster_summary['router_replay'][cid] = refresh_replay_router(
                        context_detectors[cid], models[cid], replay_memories.get(cid),
                        clients[cid].X_train, clients[cid].y_train, task_id,
                        router_replay_controls, seed=int(config.get('seed', 42)) + cid,
                        round_id=round_id)
                    _cost.PEER[cid]['router_refresh_s'] += time.perf_counter() - replay_started
            router_refresh: Dict[int, Dict[str, float]] = {}
            router_refresh_start = time.perf_counter()
            should_refresh_router = bool(
                config.get("denice_refresh_router_memory_after_aggregation", True)
            ) and _should_refresh_router_after_aggregation(
                round_id,
                rounds_per_task,
                eval_every,
                router_update_schedule,
            )
            if should_refresh_router:
                for cid in active_ids:
                    router_refresh[int(cid)] = context_detectors[cid].refresh_activation_memory(
                        models[cid],
                        task_id=task_id,
                        round_id=round_id,
                        batch_size=router_refresh_batch_size,
                    )
            if appliance is not None:
                appliance_audit = appliance.run_round(
                    models, context_detectors, cluster_summary['labels'], task_id, round_id,
                    data_loader.task_classes)
                cluster_summary['denice_appliance'] = appliance_audit
                _append_jsonl(os.path.join(output_dir, 'appliance_rounds.jsonl'), appliance_audit)
                print(f"    APPLIANCE overlay: leaders={appliance_audit['leaders']}, "
                      f"packets={appliance_audit['packets']}, accepted={appliance_audit['accepted']}", flush=True)
            router_refresh_time = time.perf_counter() - router_refresh_start
            router_refresh_encode_time = sum(
                float(profile.get("encode_time", 0.0))
                for profile in router_refresh.values()
            )
            router_refresh_fit_time = sum(
                float(profile.get("fit_time", 0.0))
                for profile in router_refresh.values()
            )
            router_refresh_sample_count = sum(
                int(profile.get("reference_sample_count", 0))
                for profile in router_refresh.values()
            )
            if cluster_summary.get("capacity_guardrails"):
                print(
                    "    DeNICE capacity guardrail: "
                    f"{cluster_summary['capacity_guardrails']}",
                    flush=True,
                )
            cluster_summary.update({"task": task_id, "round": round_id})
            cluster_summary["router_memory_refresh"] = router_refresh
            last_refresh_tasks = sorted(
                {
                    int(context_detectors[cid].router_last_refresh_task)
                    for cid in active_ids
                    if context_detectors[cid].router_last_refresh_task is not None
                }
            )
            last_refresh_rounds = sorted(
                {
                    int(context_detectors[cid].router_last_refresh_round)
                    for cid in active_ids
                    if context_detectors[cid].router_last_refresh_round is not None
                }
            )
            cluster_summary["router_freshness"] = {
                "schedule": router_update_schedule,
                "refresh_executed": bool(should_refresh_router),
                "fresh_client_count": int(
                    sum(
                        bool(context_detectors[cid].router_state_fresh)
                        for cid in active_ids
                    )
                ),
                "stale_client_count": int(
                    sum(
                        not bool(context_detectors[cid].router_state_fresh)
                        for cid in active_ids
                    )
                ),
                "last_refresh_tasks": last_refresh_tasks,
                "last_refresh_rounds": last_refresh_rounds,
            }
            cluster_history.append(cluster_summary)
            if appliance_probe:
                appliance_probe.observe('after_router_refresh',models,context_detectors,
                    task_id,round_id,active_ids,extra={'router_freshness':cluster_summary['router_freshness']})
            if appliance_service:
                cluster_summary['appliance'] = appliance_service.after_refresh(task_id, round_id,
                    models, context_detectors, clients, active_ids, cluster_summary,
                    _seen_classes(data_loader, task_id))

            expert_bytes_before = v4_shadow.bytes['coverage'] if v4_shadow else 0
            expert_start = time.perf_counter()
            if v4_shadow:
                cluster_summary['candle_v4_shadow'] = v4_shadow.after_round(
                    task_id, round_id, models, context_detectors, clients, active_ids, cluster_summary)

            expert_bytes = v4_shadow.bytes['coverage'] - expert_bytes_before if v4_shadow else 0
            _cost.finish_round(output_dir, task_id, round_id, active_ids, client_round_debug,
                               aggregation_time, expert_bytes,
                               cluster_summary['dense_model_transfer_upper_bound_bytes'],
                               time.perf_counter() - expert_start if v4_shadow else 0.0)

            round_record = {
                "task": task_id,
                "round": round_id,
                "train_loss": float(np.mean(list(losses.values()))),
                "round_time": time.time() - start,
                "train_time": train_time_total,
                "context_update_time": context_time_total,
                "context_sample_time": context_sample_time_total,
                "context_encode_time": context_encode_time_total,
                "router_fit_time": router_fit_time_total,
                "context_reference_sample_count": context_reference_sample_count,
                "capsule_time": capsule_time,
                "aggregation_time": aggregation_time,
                "clustering_time": float(cluster_summary.get("clustering_time", 0.0)),
                "aggregation_apply_time": float(
                    cluster_summary.get("aggregation_apply_time", aggregation_time)
                ),
                "router_refresh_time": float(router_refresh_time),
                "router_refresh_encode_time": float(router_refresh_encode_time),
                "router_refresh_fit_time": float(router_refresh_fit_time),
                "router_refresh_sample_count": int(router_refresh_sample_count),
                "appliance_time": float(cluster_summary.get('appliance', {}).get('seconds', 0.0)),
                "checkpoint_time": None,
                "eval_time": 0.0,
                "debug_write_time": 0.0,
                "unattributed_time": None,
                "test_loss": None,
                "accuracy": None,
                "precision_macro": None,
                "recall_macro": None,
                "precision_weighted": None,
                "recall_weighted": None,
                "f1_macro": None,
                "f1_weighted": None,
                "avg_forgetting": None,
                "evaluated": False,
                "num_clients": len(active_ids),
                "K_t": cluster_summary["K_t"],
                "silhouette": cluster_summary["silhouette"],
                "imbalance_controls": {
                    "configured": dict(imbalance_controls),
                    "clients": client_imbalance_controls,
                },
                "nice_loss_semantics": {
                    "clients": nice_loss_semantics,
                    "mean_nonlearner_probability_mass": _round_float_stats([
                        float(info["mean_nonlearner_probability_mass"])
                        for info in nice_loss_semantics.values()
                        if info.get("mean_nonlearner_probability_mass") is not None
                    ]),
                    "full_output_ce": _round_float_stats([
                        float(info["full_output_ce"])
                        for info in nice_loss_semantics.values()
                        if info.get("full_output_ce") is not None
                    ]),
                    "learner_only_ce": _round_float_stats([
                        float(info["learner_only_ce"])
                        for info in nice_loss_semantics.values()
                        if info.get("learner_only_ce") is not None
                    ]),
                },
            }
            if classifier_controls['enabled']:
                round_record['local_classifier'] = {
                    cid: fit_local_classifier(models[cid], replay_memories.get(cid),
                                              clients[cid].X_train, clients[cid].y_train, config,
                                              task_id=task_id, client_id=cid,
                                              detector=context_detectors[cid],
                                              validation_inputs=clients[cid].X_validation,
                                              validation_labels=clients[cid].y_validation)
                    for cid in active_ids
                }
            history["round_metrics"].append(round_record)

            eval_start = time.perf_counter()
            is_final_round = round_id == rounds_per_task - 1
            eval_final_task_only = bool(config.get("denice_eval_final_task_only", False))
            selected_for_final_eval = (
                not eval_final_task_only or task_id == num_tasks - 1
            )
            should_eval_round = (
                ((round_id + 1) % eval_every == 0 and not is_final_round)
                or (
                    is_final_round
                    and bool(config.get("denice_eval_final_round", False))
                    and selected_for_final_eval
                )
            )
            if config.get('denice_eval_last_round_only',False):
                should_eval_round = task_id == num_tasks - 1 and is_final_round
            if config.get('denice_eval_terminal_state_only',False):
                # Evaluate once after task-end consolidation so the metric
                # matches the full terminal checkpoint used by clean Meta.
                should_eval_round = False
            if should_eval_round:
                test_X, test_y = data_loader.get_test_data(task_id, cumulative=True)
                test_X, test_y, sample_info = _limit_eval_samples(
                    test_X,
                    test_y,
                    denice_eval_max_samples,
                    seed=int(config.get("random_seed", config.get("seed", 42))) + task_id,
                )
                seen_classes_eval = _seen_classes(data_loader, task_id)
                eval_ids = _select_eval_clients(
                    active_ids,
                    denice_eval_max_clients,
                    context_detectors=context_detectors,
                    seen_classes=seen_classes_eval,
                    require_full_coverage=bool(
                        config.get("denice_eval_require_full_coverage", True)
                    ),
                )
                per_client_test_data = None
                test_partition_audit = None
                if config.get("denice_eval_split_test_by_client", False):
                    per_client_test_data, test_partition_audit = _partition_test_data_by_client(
                        test_X,
                        test_y,
                        eval_ids,
                        seed=int(config.get("random_seed", config.get("seed", 42)))
                        + 104729 * int(task_id),
                        lazy_features=bool(config.get('denice_eval_lazy_client_shards',False)),
                    )
                print(
                    f"  DeNICE eval workload [{task_id}:{round_id}]: "
                    f"clients={len(eval_ids)}/{len(active_ids)}, "
                    f"samples={sample_info['used']}/{sample_info['total']}, "
                    f"sample_limited={sample_info['limited']}",
                    flush=True,
                )
                metrics = _evaluate_clients(
                    client_ids=eval_ids,
                    models=models,
                    context_detectors=context_detectors,
                    test_data={"X_test": test_X, "y_test": test_y},
                    per_client_test_data=per_client_test_data,
                    seen_classes=seen_classes_eval,
                    batch_size=eval_batch_size,
                    device=device,
                    label=f"task={task_id},round={round_id}",
                    progress_every_clients=eval_progress_every_clients,
                    progress_every_batches=eval_progress_every_batches,
                    use_shared_context=use_shared_context,
                    shared_context_scope=shared_context_scope,
                    context_groups=cluster_summary.get("groups", {}),
                    shared_context_max_per_episode=shared_context_max_per_episode,
                    shared_context_memo_per_class=shared_context_memo_per_class,
                    shared_context_seed=int(config.get("random_seed", config.get("seed", 42))),
                    router_mode=denice_router_mode,
                    require_compatible_calibration=shared_context_require_compatible_calibration,
                    route_mode=denice_eval_route_mode,
                    route_topk=denice_eval_route_topk,
                    report_nomask=denice_eval_report_nomask,
                    report_representative_ensemble=denice_eval_representative_ensemble,
                )
                metrics["eval_client_count"] = len(eval_ids)
                metrics["eval_total_client_count"] = len(active_ids)
                metrics["eval_sample_count"] = int(len(test_y))
                metrics["eval_total_sample_count"] = int(sample_info["total"])
                metrics["eval_sample_limited"] = bool(sample_info["limited"])
                if test_partition_audit is not None:
                    metrics["eval_test_partition"] = test_partition_audit
                    round_record["eval_test_partition"] = test_partition_audit
                round_record["eval_per_client"] = metrics.get("per_client", {})
                if is_final_round:
                    task_final_round_eval_metrics = metrics
                round_record.update(
                    {
                        "test_loss": metrics.get("loss"),
                        "accuracy": metrics.get("accuracy"),
                        "precision_macro": metrics.get("precision_macro"),
                        "recall_macro": metrics.get("recall_macro"),
                        "precision_weighted": metrics.get("precision_weighted"),
                        "recall_weighted": metrics.get("recall_weighted"),
                        "f1_macro": metrics.get("f1_macro"),
                        "f1_weighted": metrics.get("f1_weighted"),
                        "evaluated": True,
                    }
                )
                print(
                    f"    eval accuracy={metrics['accuracy'] * 100:.2f}% "
                    f"f1={metrics['f1_macro'] * 100:.2f}% K={cluster_summary['K_t']}"
                )
            else:
                print(
                    f"    Metrics skipped -> train_loss={round_record['train_loss']:.4f}, "
                    f"eval_every={eval_every}"
                )
            round_record["eval_time"] = float(time.perf_counter() - eval_start)

            save_round_checkpoint = checkpoint_every is not None and (
                round_id == rounds_per_task - 1 or ((round_id + 1) % checkpoint_every == 0)
            )
            checkpoint_start = time.time()
            if save_round_artifacts or (
                save_round_checkpoint and checkpoint_format == "full"
            ):
                _save_round_artifacts(
                    output_dir=output_dir,
                    task_id=task_id,
                    round_id=round_id,
                    client_ids=active_ids,
                    models=models,
                    context_detectors=context_detectors,
                    capsules=capsules,
                    cluster_summary=cluster_summary,
                    adapter_usage={
                        int(cid): compute_adapter_usage(models[cid]) for cid in active_ids
                    },
                    config=config,
                    seen_classes=_seen_classes(data_loader, task_id),
                    round_record=round_record,
                    save_checkpoint=save_round_checkpoint and checkpoint_format == "full",
                )
            if save_round_checkpoint and checkpoint_format == "delta":
                if delta_base_path is None:
                    raise RuntimeError("Delta checkpoint base was not initialized.")
                round_ckpt_path = _round_checkpoint_path(output_dir, task_id, round_id)
                save_delta_round_checkpoint(
                    round_ckpt_path,
                    task_id=task_id,
                    round_id=round_id,
                    base_path=delta_base_path,
                    previous_round_path=previous_round_checkpoint_path,
                    client_ids=active_ids,
                    models=models,
                    previous_model_states=previous_model_states,
                    client_algorithm_states=_client_algorithm_states(
                        active_ids, models, context_detectors
                    ),
                    config=config,
                    seen_classes=_seen_classes(data_loader, task_id),
                    cluster=_json_safe(cluster_summary),
                    metrics=_json_safe(round_record),
                )
                update_checkpoint_index(
                    output_dir,
                    {
                        "kind": "round",
                        "task_id": int(task_id),
                        "round_id": int(round_id),
                        "path": os.path.basename(round_ckpt_path),
                        "base": os.path.basename(delta_base_path),
                        "previous": (
                            os.path.basename(previous_round_checkpoint_path)
                            if previous_round_checkpoint_path
                            else None
                        ),
                        "checkpoint_type": "denice_delta_round",
                    },
                )
                previous_model_states = cpu_client_model_states(active_ids, models)
                previous_round_checkpoint_path = round_ckpt_path
                print(f"   Delta round checkpoint saved: {round_ckpt_path}")
                if config.get('denice_archive_checkpoints',False):
                    compress_checkpoint(round_ckpt_path,budget_gib=config.get('denice_checkpoint_storage_budget_gib'))
            round_record["checkpoint_time"] = time.time() - checkpoint_start
            round_record["round_time"] = time.time() - start
            debug_round = {
                "type": "round",
                "task": int(task_id),
                "round": int(round_id),
                "timing": {
                    "round_time": round_record["round_time"],
                    "train_time": train_time_total,
                    "context_update_time": context_time_total,
                    "context_sample_time": context_sample_time_total,
                    "context_encode_time": context_encode_time_total,
                    "router_fit_time": router_fit_time_total,
                    "context_reference_sample_count": int(
                        context_reference_sample_count
                    ),
                    "capsule_time": capsule_time,
                    "aggregation_time": aggregation_time,
                    "clustering_time": round_record["clustering_time"],
                    "aggregation_apply_time": round_record["aggregation_apply_time"],
                    "router_refresh_time": router_refresh_time,
                    "router_refresh_encode_time": router_refresh_encode_time,
                    "router_refresh_fit_time": router_refresh_fit_time,
                    "router_refresh_sample_count": int(router_refresh_sample_count),
                    "eval_time": round_record["eval_time"],
                    "checkpoint_time": round_record["checkpoint_time"],
                    "debug_write_time": 0.0,
                    "unattributed_time": None,
                },
                "loss_stats": _round_float_stats(list(losses.values())),
                "clients": (
                    client_round_debug
                    if denice_debug and denice_debug_store_client_details
                    else {}
                ),
                "cluster": cluster_summary,
            }
            debug_history.append(debug_round)
            debug_write_time = 0.0
            if denice_debug:
                debug_write_start = time.perf_counter()
                _append_jsonl(
                    os.path.join(output_dir, "denice_debug_history.jsonl"),
                    debug_round,
                )
                debug_write_time = time.perf_counter() - debug_write_start
                round_record["debug_write_time"] = float(debug_write_time)
                round_record["round_time"] = time.time() - start
                detailed_time = sum(
                    float(round_record.get(key, 0.0) or 0.0)
                    for key in (
                        "train_time",
                        "context_sample_time",
                        "context_encode_time",
                        "router_fit_time",
                        "capsule_time",
                        "clustering_time",
                        "aggregation_apply_time",
                        "router_refresh_time",
                        "appliance_time",
                        "eval_time",
                        "checkpoint_time",
                        "debug_write_time",
                    )
                )
                round_record["unattributed_time"] = max(
                    0.0, float(round_record["round_time"]) - detailed_time
                )
                debug_round["timing"].update(
                    {
                        "round_time": round_record["round_time"],
                        "debug_write_time": round_record["debug_write_time"],
                        "unattributed_time": round_record["unattributed_time"],
                    }
                )
                print(
                    "    DeNICE debug: "
                    f"train={train_time_total:.1f}s, ctx_sample={context_sample_time_total:.1f}s, "
                    f"ctx_encode={context_encode_time_total:.1f}s, router_fit={router_fit_time_total:.1f}s, "
                    f"refresh={router_refresh_time:.1f}s, capsule={capsule_time:.1f}s, "
                    f"cluster={round_record['clustering_time']:.1f}s, "
                    f"agg={round_record['aggregation_apply_time']:.1f}s, "
                    f"ckpt={round_record['checkpoint_time']:.1f}s, debug_io={debug_write_time:.1f}s, "
                    f"raw/effective_K={cluster_summary.get('raw_K_t')}/{cluster_summary['K_t']}, "
                    f"sil={cluster_summary.get('silhouette')}, "
                    f"group_mean/max={cluster_summary.get('group_size_stats', {}).get('mean')}/"
                    f"{cluster_summary.get('group_size_stats', {}).get('max')}, "
                    f"peer_alpha_mean={cluster_summary.get('peer_alpha_sum_stats', {}).get('mean')}, "
                    f"guard_streak={collaboration_guard.get('consecutive_self_only_rounds')}, "
                    f"policy={cluster_summary.get('effective_policy')}"
                )
                if config.get('denice_clustering_mode') == 'paper':
                    print('    Training neighborhood: '
                          f"mode=threshold_neighborhood, xi={config.get('denice_similarity_threshold',0.5)}, "
                          f"global_cluster_K=N/A (internal sentinel=1), peers={cluster_summary.get('training_peer_count_stats')}",
                          flush=True)

            if appliance_service or v4_shadow or config.get('candle_v4_native_fixture'):
                if config.get('candle_v5_round_snapshots'):
                    ids = sorted(models)
                    save_round_snapshot(output_dir, task_id, round_id, config, ids,
                        {cid: _cpu_state_dict(models[cid]) for cid in ids},
                        _client_algorithm_states(ids, models, context_detectors), v4_shadow)
                # Full resume state every round; retain a single atomic latest
                # copy. Existing delta artifacts preserve earlier round models
                # without multiplying full federation continuation disk usage.
                boundary = dict(version='denice_round_boundary_v1', next_round=round_id + 1,
                    active_ids=active_ids, canc_plans=canc_plans, ref_data=ref_data, ref_labels=ref_labels,
                    previous_valid_cluster=previous_valid_cluster,
                    consecutive_self_only_rounds=consecutive_self_only_rounds,
                    task_final_round_eval_metrics=task_final_round_eval_metrics,
                    cluster_summary=cluster_summary, losses=losses,
                    client_scalers={cid: clients[cid]._nice_grad_scaler.state_dict()
                        for cid in active_ids if getattr(clients[cid], '_nice_grad_scaler', None) is not None})
                state = _build_denice_continuation_state(task_id=task_id, config=config, models=models,
                    context_detectors=context_detectors, novelty_estimators=novelty_estimators,
                    prev_ages=prev_ages, old_ref_banks=old_ref_banks,
                    old_ref_loss_baselines=old_ref_loss_baselines, last_active_task=last_active_task,
                    history=history, cluster_history=cluster_history, adapter_history=adapter_history,
                    debug_history=debug_history, replay_memories=replay_memories,
                    appliance_service=appliance_service, v4_shadow=v4_shadow, round_state=boundary, clients=clients)
                temporary = os.path.join(output_dir, 'continuation_state_latest.pt.tmp')
                torch.save(state, temporary)
                os.replace(temporary, os.path.join(output_dir, 'continuation_state_latest.pt'))
                del state
                if config.get('candle_v5_round_snapshots'):
                    storage_guard(output_dir, config.get('denice_checkpoint_storage_budget_gib'))
                if (config.get('appliance_smoke_stop_after_round') == [task_id, round_id] or
                        config.get('candle_v4_stop_after_round') == [task_id, round_id]):
                    return dict(output_dir=output_dir, smoke_stopped=True, task=task_id, round=round_id)

            if appliance_probe and appliance_probe.round_finished(task_id,round_id,rounds_per_task,models,
                    context_detectors,active_ids,cluster_summary):
                return appliance_probe.finish(models,context_detectors,task_id,round_id,
                    task_completed=False,native_history=history)

        round_resume = None
        capacity_reserve_released: Dict[int, Dict[str, int]] = {}
        minimum_free_capacity_ratio = float(
            config.get("denice_min_free_capacity_ratio", 0.10)
        )
        for cid in active_ids:
            model = models[cid]
            capacity_reserve_released[int(cid)] = _enforce_minimum_free_capacity(
                model,
                canc_plans.get(cid, {}).get("start_ages", prev_ages.get(cid)),
                minimum_free_capacity_ratio,
            )
            if config.get('denice_canc_mode') == 'paper':
                # Step 6 precedes Step 7. Recompute after the last peer update,
                # while Fisher can still identify this task's young coordinates.
                final_capsule = _build_round_capsule(
                    cid=cid, task_id=task_id, round_id=rounds_per_task - 1, model=model,
                    client=clients[cid], context_detector=context_detectors[cid],
                    ref_data=ref_data[cid], ref_labels=ref_labels[cid], loss=losses[cid], config=config)
                _finalize_candle_task(model, final_capsule, canc_plans[cid]['start_ages'], task_id, config)
            if continual_controls['method'] == 'ewc':
                original_device = next(model.parameters()).device
                model.to(device)
                try:
                    audit = consolidate_ewc(model, clients[cid].X_train, clients[cid].y_train, task_id,
                                            continual_controls, seed=int(config.get('seed', 42)) + cid + task_id * 1009)
                finally:
                    model.to(original_device)
                history.setdefault('ewc_consolidation', []).append({'task': task_id, 'client_id': cid, **audit})
            if plasticity_controls['enabled']:
                audit = consolidate(model, final_capsule.parameter_fisher, plasticity_controls)
                history.setdefault('maturation', []).append({'task': task_id, 'client_id': cid, **audit})
            else:
                increase_unit_ranks(model)
            update_freeze_masks(model)
            if hasattr(model, "freeze_bn_for_mature"):
                model.freeze_bn_for_mature()
            if ref_data[cid].numel() > 0:
                proto = novelty_estimators[cid].compute_prototype(model, ref_data[cid])
                if config.get('denice_canc_schedule') == 'task_end' and config.get('denice_canc_mode') != 'paper':
                    drift = novelty_estimators[cid].novelty_from_prototype(proto)['novelty']
                    # Compare before/after on the identical old reference bank only
                    # in the explicitly reference-backed ablation.
                    loss_delta = _compute_val_loss_delta(
                        model, old_ref_banks.get(cid), old_ref_loss_baselines.get(cid),
                        device, batch_size=eval_batch_size,
                    )
                    controller = CapacityController(CANCConfig.from_dict(config))
                    model.pending_canc_plan = controller.plan_task(
                        compute_capacity_state(model), float(drift),
                        compute_consumption(canc_plans[cid]['start_ages'], model.get_neuron_ages_state()),
                        val_loss_delta=loss_delta,
                    )
                    model.pending_canc_plan.update({
                        'measured_at_task': int(task_id), 'val_loss_delta': float(loss_delta),
                        'novelty_definition': 'binary_cosine_no_shared_class_fallback',
                    })
                novelty_estimators[cid].store_prototype(task_id, proto)
                if config.get('denice_memory_policy', 'references') not in ('sketches', 'local_replay'):
                    old_ref_banks.setdefault(cid, {})[int(task_id)] = (
                    ref_data[cid].detach().cpu(),
                    ref_labels[cid].detach().cpu().long(),
                    )
                old_ref_loss_baselines[cid] = _compute_reference_ce_loss(
                    model,
                    old_ref_banks.get(cid),
                    device,
                    batch_size=int(
                        config.get("denice_val_delta_batch_size", config.get("eval_batch_size", 8192))
                    ),
                )
            prev_ages[cid] = canc_plans[cid].get("start_ages", model.get_neuron_ages_state())
            adapter_history.append(
                {
                    "task": task_id,
                    "client_id": int(cid),
                    "canc": canc_plans[cid],
                    **compute_adapter_usage(model),
                }
            )
            # Capture the consolidated task's actual adapter path before it is
            # cleared for evaluation. Only training inputs enter private memory.
            if classifier_controls['enabled']:
                audit = fit_local_classifier(model, replay_memories.get(cid),
                                             clients[cid].X_train, clients[cid].y_train, config,
                                             task_id=task_id, client_id=cid,
                                             detector=context_detectors[cid],
                                             validation_inputs=clients[cid].X_validation,
                                             validation_labels=clients[cid].y_validation)
                history.setdefault('local_classifier_fits', []).append(
                    {'task': task_id, 'client_id': cid, **audit})
            if replay_config.capacity:
                memory = replay_memories.setdefault(cid, make_replay())
                memory.commit(model, clients[cid].X_train, clients[cid].y_train,
                              task_id, batch_size=replay_config.batch_size)
            if continual_controls['method'] == 'cgofed':
                features, capture_audit = collect_task_features(
                    model,
                    clients[cid].X_train,
                    clients[cid].y_train,
                    max_samples=continual_controls['cgofed']['max_samples'],
                    batch_size=continual_controls['cgofed']['capture_batch_size'],
                    seed=int(config.get('random_seed', config.get('seed', 42)))
                    + 1_000_003 * int(task_id) + int(cid),
                )
                projection_state = ensure_projection_state(model)
                basis_audit = append_task_basis(
                    projection_state,
                    features,
                    task_id=task_id,
                    energy_threshold=continual_controls['cgofed']['energy'],
                    beta=continual_controls['cgofed']['beta'],
                    max_rank=continual_controls['cgofed']['max_rank'],
                    class_support=capture_audit.get('classes', []),
                    adapter_context=capture_audit.get('adapter_context', {}),
                    topology_signature=capture_audit.get('topology_signature'),
                )
                history.setdefault('cgofed_projection', []).append({
                    'task': int(task_id),
                    'client_id': int(cid),
                    **capture_audit,
                    **basis_audit,
                    'bank_task_count': len(projection_state['tasks']),
                })
            model.clear_active_adapters()

            if router_replay_controls['enabled']:
                audit = refresh_replay_router(context_detectors[cid], model, replay_memories.get(cid),
                                              clients[cid].X_train, clients[cid].y_train, task_id,
                                              router_replay_controls, seed=int(config.get('seed', 42)) + cid)
                history.setdefault('router_replay', []).append({'task': task_id, 'client_id': cid, **audit})

        if v4_shadow and hasattr(v4_shadow, 'finish_task'):
            completion_key = ('candle_v4_task_completion' if config.get('candle_v4_full_service', {}).get('version') ==
                              'denice_v6_margin_top2' else 'candle_v4_gate')
            cluster_summary[completion_key] = v4_shadow.finish_task(
                task_id, models, context_detectors, clients, active_ids, cluster_summary)
        if appliance_probe:
            appliance_probe.observe('task_finalized',models,context_detectors,task_id,rounds_per_task-1,active_ids)
        if appliance_service:
            # Native finalization matures current-task donor heads. Do not
            # artificially promote young heads for early-round discovery.
            for cid in active_ids:
                appliance_service.protect(models[cid])
            appliance_service.after_refresh(task_id, rounds_per_task - 1, models, context_detectors,
                clients, active_ids, cluster_summary, _seen_classes(data_loader, task_id), phase='task_finalized')
            task_final_round_eval_metrics = None
        final_round_id = rounds_per_task - 1
        seen_classes_eval = _seen_classes(data_loader, task_id)
        final_train_loss = None
        if history.get("round_metrics"):
            final_train_loss = history["round_metrics"][-1].get("train_loss")

        run_post_task_eval = post_task_eval and _should_run_post_task_eval(
            task_id, config, last_task_id=num_tasks - 1
        )
        if run_post_task_eval and task_final_round_eval_metrics is not None:
            # The selected final round already evaluated this exact model state.
            # Reuse those metrics instead of running a second full inference pass.
            metrics = dict(task_final_round_eval_metrics)
            metrics["eval_reused_final_round"] = True
            print(
                f"  Reusing final-round evaluation for task={task_id}; "
                "skipping duplicate post-task pass.",
                flush=True,
            )
        elif run_post_task_eval:
            test_X, test_y = data_loader.get_test_data(task_id, cumulative=True)
            test_X, test_y, sample_info = _limit_eval_samples(
                test_X,
                test_y,
                denice_eval_max_samples,
                seed=int(config.get("random_seed", config.get("seed", 42))) + task_id,
            )
            eval_ids = _select_eval_clients(
                active_ids,
                denice_eval_max_clients,
                context_detectors=context_detectors,
                seen_classes=seen_classes_eval,
                require_full_coverage=bool(config.get("denice_eval_require_full_coverage", True)),
            )
            per_client_test_data = None
            test_partition_audit = None
            if config.get("denice_eval_split_test_by_client", False):
                per_client_test_data, test_partition_audit = _partition_test_data_by_client(
                    test_X,
                    test_y,
                    eval_ids,
                    seed=int(config.get("random_seed", config.get("seed", 42)))
                    + 104729 * int(task_id),
                    lazy_features=bool(config.get('denice_eval_lazy_client_shards',False)),
                )
            print(
                f"  Starting post-task DeNICE eval: task={task_id}, "
                f"clients={len(eval_ids)}/{len(active_ids)}, "
                f"test_samples={len(test_y)}/{sample_info['total']}, "
                f"sample_limited={sample_info['limited']}, batch_size={eval_batch_size}",
                flush=True,
            )
            metrics = _evaluate_clients(
                client_ids=eval_ids,
                models=models,
                context_detectors=context_detectors,
                test_data={"X_test": test_X, "y_test": test_y},
                per_client_test_data=per_client_test_data,
                seen_classes=seen_classes_eval,
                batch_size=eval_batch_size,
                device=device,
                label=f"task={task_id},post_task",
                progress_every_clients=eval_progress_every_clients,
                progress_every_batches=eval_progress_every_batches,
                use_shared_context=use_shared_context,
                shared_context_scope=shared_context_scope,
                context_groups=cluster_summary.get("groups", {}),
                shared_context_max_per_episode=shared_context_max_per_episode,
                shared_context_memo_per_class=shared_context_memo_per_class,
                shared_context_seed=int(config.get("random_seed", config.get("seed", 42))),
                router_mode=denice_router_mode,
                require_compatible_calibration=shared_context_require_compatible_calibration,
                route_mode=denice_eval_route_mode,
                route_topk=denice_eval_route_topk,
                report_nomask=denice_eval_report_nomask,
                report_representative_ensemble=denice_eval_representative_ensemble,
            )
            metrics["eval_client_count"] = len(eval_ids)
            metrics["eval_total_client_count"] = len(active_ids)
            metrics["eval_sample_count"] = int(len(test_y))
            metrics["eval_total_sample_count"] = int(sample_info["total"])
            metrics["eval_sample_limited"] = bool(sample_info["limited"])
            if test_partition_audit is not None:
                metrics["eval_test_partition"] = test_partition_audit
            metrics["eval_skipped"] = False
        else:
            if not post_task_eval:
                skip_reason = "denice_post_task_eval=False"
            elif (
                config.get("denice_eval_final_task_only", False)
                and task_id != num_tasks - 1
            ):
                skip_reason = "not_final_task"
            else:
                skip_reason = "task_not_selected_by_denice_post_task_eval_tasks"
            print(
                f"  Post-task DeNICE eval skipped -> {skip_reason}",
                flush=True,
            )
            metrics = {
                "task": int(task_id),
                "final_round": int(final_round_id),
                "loss": final_train_loss,
                "train_loss": final_train_loss,
                "test_loss": None,
                "accuracy": None,
                "precision_macro": None,
                "recall_macro": None,
                "precision_weighted": None,
                "recall_weighted": None,
                "f1_macro": None,
                "f1_weighted": None,
                "route_accuracy": None,
                "route_coverage": None,
                "routing_mode": "skipped",
                "eval_skipped": True,
                "eval_reason": skip_reason,
                "per_client": {},
                "eval_client_count": 0,
                "eval_total_client_count": len(active_ids),
                "eval_sample_count": 0,
                "eval_total_sample_count": 0,
                "eval_sample_limited": False,
            }
        debug_history.append(
            {
                "type": "task_summary",
                "task": int(task_id),
                "metrics": metrics,
                "adapter_usage": {
                    int(cid): compute_adapter_usage(models[cid]) for cid in active_ids
                },
                "capacity_end": {
                    int(cid): _capacity_debug(models[cid]) for cid in active_ids
                },
                "capacity_reserve_released": capacity_reserve_released,
            }
        )
        if config.get('denice_eval_local_validation', False):
            local_rows = {}
            for cid in active_ids:
                chunks_x, chunks_y = [], []
                # Reconstruct deterministic held-out folds from this client's
                # own historical data; never store them in replay or EWC state.
                for episode in range(task_id + 1):
                    Xv, yv = data_loader.get_client_data(cid, episode)
                    if denice_max_train_samples_per_client is not None and len(yv) > denice_max_train_samples_per_client:
                        Xv, yv = _stratified_limit_client_task_data(
                            Xv, yv, denice_max_train_samples_per_client,
                            seed=int(config.get('random_seed', config.get('seed', 42))) + episode * 10000 + int(cid))
                    _, _, Xv, yv = _split_local_validation(
                        Xv, yv, float(config.get('denice_validation_fraction', 0.)),
                        int(config.get('seed', 42)) + episode * 10000 + int(cid))
                    if len(yv):
                        chunks_x.append(Xv)
                        chunks_y.append(yv)
                if chunks_y:
                    local = _evaluate_clients(
                        client_ids=[cid], models=models, context_detectors=context_detectors,
                        test_data={'X_test': torch.cat(chunks_x), 'y_test': torch.cat(chunks_y)},
                        seen_classes=_seen_classes(data_loader, task_id), batch_size=eval_batch_size,
                        device=device, label=f'LOCAL_VALIDATION task={task_id},client={cid}',
                        use_shared_context=False, route_mode=denice_eval_route_mode,
                        route_topk=denice_eval_route_topk, report_nomask=False, report_representative_ensemble=False)
                    local_rows.update(local['per_client'])
            validation = dict(task=task_id, per_client=local_rows, split='local_heldout',
                              client_count=len(local_rows))
            for key in ('accuracy', 'f1_macro', 'route_accuracy'):
                values = [row[key] for row in local_rows.values() if row.get(key) is not None]
                validation[key] = float(np.mean(values)) if values else None
            previous = history.setdefault('validation_task_accuracies', [])
            validation.update(retention_summary(previous, validation, task_id))
            previous.append(validation)
        retention = retention_summary(history['task_accuracies'], metrics, task_id)
        if config.get('denice_clean_roles_dir'):
            metrics['evaluation_data_role']=data_loader.evaluation_role
            metrics['final_test_evaluated']=bool(run_post_task_eval and data_loader.evaluation_role=='test')
        history["task_accuracies"].append(
            {"task": task_id, "final_round": final_round_id, **metrics, **retention}
        )
        history["task_forgetting"].append({"task": task_id, **retention})
        if metrics.get("eval_skipped"):
            print(
                "  Task summary -> eval skipped, "
                f"train_loss={final_train_loss if final_train_loss is not None else 'n/a'}"
            )
        else:
            print(
                "  Task summary -> "
                f"accuracy={metrics['accuracy'] * 100:.2f}%, "
                f"f1={metrics['f1_macro'] * 100:.2f}%, "
                f"route_acc={metrics.get('route_accuracy', 0.0) * 100:.2f}% "
                f"(routing={metrics.get('routing_mode', 'per-client')})"
            )

        if bool(config.get('save_continuation_every_task', config.get("save_resume_after_task", True))):
            torch.save(
                {
                    "task": task_id,
                    "schema_version": CHECKPOINT_SCHEMA_VERSION,
                    "mode": "decentralized",
                    "algorithm": "denice",
                    "final_round_id": final_round_id,
                    "client_model_states": {
                        int(cid): _cpu_state_dict(models[cid])
                        for cid in active_ids
                    },
                    "client_algorithm_states": _client_algorithm_states(
                        active_ids, models, context_detectors
                    ),
                    "client_neuron_ages": {
                        int(cid): models[cid].get_neuron_ages_state()
                        for cid in active_ids
                    },
                    "config": config,
                    "seen_classes": _seen_classes(data_loader, task_id),
                    "metrics": metrics,
                },
                os.path.join(output_dir, f"checkpoint_task_{task_id}.pt"),
            )
            continuation_state = _build_denice_continuation_state(
                task_id=task_id,
                config=config,
                models=models,
                context_detectors=context_detectors,
                novelty_estimators=novelty_estimators,
                prev_ages=prev_ages,
                old_ref_banks=old_ref_banks,
                old_ref_loss_baselines=old_ref_loss_baselines,
                last_active_task=last_active_task,
                history=history,
                cluster_history=cluster_history,
                adapter_history=adapter_history,
                debug_history=debug_history,
                replay_memories=replay_memories,
                appliance_service=appliance_service,
                row_overlay=appliance,
                v4_shadow=v4_shadow,
                clients=clients,
            )
            continuation_path = os.path.join(
                output_dir, f"continuation_state_task_{task_id}.pt"
            )
            torch.save(continuation_state, continuation_path + ".tmp")
            os.replace(continuation_path + ".tmp", continuation_path)
            if appliance_service or v4_shadow or config.get('candle_v4_native_fixture'):
                temporary = os.path.join(output_dir, 'continuation_state_latest.pt.tmp')
                torch.save(continuation_state, temporary)
                os.replace(temporary, os.path.join(output_dir, 'continuation_state_latest.pt'))
            print(f"  DeNICE continuation state saved: {continuation_path}")
        if config.get('denice_archive_checkpoints',False):
            completed = list(range(rounds_per_task)) if config.get('candle_v5_round_snapshots') else None
            seal_task_archive(output_dir, task_id, budget_gib=config.get('denice_checkpoint_storage_budget_gib'), completed_rounds=completed)
        _write_phase_outputs(
            output_dir, history, cluster_history, adapter_history, debug_history, config, task_id
        )
        cme_tasks = config.get('denice_cme_tasks')
        if config.get('denice_cme_after_each_task', False) and (
            cme_tasks is None or task_id in cme_tasks
        ):
            if not config.get('denice_archive_checkpoints', False) or not config.get('denice_clean_roles_dir'):
                raise ValueError('Graph-native CME needs sealed checkpoints and locked clean roles')
            from tools.train_denice_graph_cme import after_training_task
            after_training_task(config, task_id, final_round_id)

    if config.get('candle_v4_terminal_full_test'):
        if not config.get('candle_v4_full_service') or v4_shadow is None:
            raise ValueError('Terminal V4 TEST requires the full coverage service')
        from fed_learning.training.candle_v4_terminal_test import evaluate_terminal
        evaluate_terminal(v4_shadow, models, context_detectors, task_end, rounds_per_task-1)

    if appliance_probe:
        return appliance_probe.finish(models,context_detectors,task_end,rounds_per_task-1,
            task_completed=True,native_history=history)
    return {
        "output_dir": output_dir,
        "history": history,
        "cluster_history": cluster_history,
        "adapter_history": adapter_history,
    }
