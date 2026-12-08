"""Core slot arbitration engine: priority tie-breaking, strict UTC half-open windows, overlap audit."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from tutor_match_ab.exp_state_registry.contracts import RollbackOverride
from tutor_match_ab.lesson_req_router.contracts import NormalizedLessonRequest

from .contracts import (
    ConflictAuditEntry,
    ExperimentArm,
    ExperimentRule,
    LayerRoutingDecision,
    OrthogonalLayer,
    WindowOverlapConflict,
)


def parse_rule_utc(raw_ts: str) -> datetime:
    """Parse timezone-aware ISO-8601 timestamp into UTC datetime, rejecting naive timestamps."""
    text = str(raw_ts).strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"Experiment window timestamp must include explicit UTC/timezone offset: {raw_ts}")
    return parsed.astimezone(timezone.utc)


def is_within_half_open_utc(eval_time_utc: datetime, start_utc: datetime, end_utc: datetime) -> bool:
    """Enforce strict half-open UTC membership: start_utc <= eval_time_utc < end_utc."""
    if eval_time_utc.tzinfo is None or start_utc.tzinfo is None or end_utc.tzinfo is None:
        raise ValueError("All timestamps for half-open window evaluation must be timezone-aware")
    t_utc = eval_time_utc.astimezone(timezone.utc)
    s_utc = start_utc.astimezone(timezone.utc)
    e_utc = end_utc.astimezone(timezone.utc)
    return s_utc <= t_utc < e_utc


def compile_orthogonal_layers(config_payload: dict[str, Any]) -> tuple[OrthogonalLayer, ...]:
    """Compile raw config dictionary into deterministically sorted OrthogonalLayer objects."""
    compiled: list[OrthogonalLayer] = []
    for raw_layer in config_payload.get("layers", []):
        layer_id = str(raw_layer["layer_id"]).strip()
        layer_salt = str(raw_layer["layer_salt"]).strip()
        description = str(raw_layer.get("description", ""))
        rules: list[ExperimentRule] = []
        for raw_rule in raw_layer.get("rules", []):
            start_dt = parse_rule_utc(raw_rule["start_utc"])
            end_dt = parse_rule_utc(raw_rule["end_utc"])
            if not (start_dt < end_dt):
                raise ValueError(
                    f"Rule '{raw_rule['rule_id']}' must satisfy start_utc < end_utc "
                    f"(got {raw_rule['start_utc']} .. {raw_rule['end_utc']})"
                )
            arms = tuple(
                sorted(
                    (
                        ExperimentArm(
                            variant_id=str(arm["variant_id"]).strip(),
                            weight=float(arm["weight"]),
                            is_control=bool(arm.get("is_control", False)),
                        )
                        for arm in raw_rule.get("arms", [])
                    ),
                    key=lambda item: item.variant_id,
                )
            )
            rules.append(
                ExperimentRule(
                    rule_id=str(raw_rule["rule_id"]).strip(),
                    experiment_id=str(raw_rule["experiment_id"]).strip(),
                    layer_id=layer_id,
                    priority=int(raw_rule["priority"]),
                    instruments=tuple(sorted(str(x).strip().lower() for x in raw_rule.get("instruments", []))),
                    min_grade=int(raw_rule.get("min_grade", 1)),
                    max_grade=int(raw_rule.get("max_grade", 8)),
                    slot_start=int(raw_rule["slot_start"]),
                    slot_end=int(raw_rule["slot_end"]),
                    start_utc=start_dt,
                    end_utc=end_dt,
                    control_variant=str(raw_rule["control_variant"]).strip(),
                    arms=arms,
                )
            )
        # Canonical ordering guarantees rule list shuffling cannot affect downstream evaluation.
        rules.sort(key=lambda r: (-r.priority, r.rule_id))
        compiled.append(
            OrthogonalLayer(
                layer_id=layer_id,
                layer_salt=layer_salt,
                description=description,
                rules=tuple(rules),
            )
        )
    compiled.sort(key=lambda layer: layer.layer_id)
    return tuple(compiled)


def detect_window_overlaps(layers: tuple[OrthogonalLayer, ...]) -> tuple[WindowOverlapConflict, ...]:
    """Detect all pairs of rules within a layer with overlapping slots AND overlapping half-open UTC windows."""
    conflicts: list[WindowOverlapConflict] = []
    for layer in layers:
        ordered_rules = sorted(layer.rules, key=lambda r: (-r.priority, r.rule_id))
        count = len(ordered_rules)
        for i in range(count):
            a = ordered_rules[i]
            for j in range(i + 1, count):
                b = ordered_rules[j]
                slot_lo = max(a.slot_start, b.slot_start)
                slot_hi = min(a.slot_end, b.slot_end)
                if not (slot_lo < slot_hi):
                    continue
                time_lo = max(a.start_utc, b.start_utc)
                time_hi = min(a.end_utc, b.end_utc)
                # Strict inequality honors half-open [start, end): back-to-back a.end == b.start is not an overlap.
                if not (time_lo < time_hi):
                    continue
                shared_inst = tuple(sorted(set(a.instruments) & set(b.instruments)))
                grade_lo = max(a.min_grade, b.min_grade)
                grade_hi = min(a.max_grade, b.max_grade)
                if not shared_inst or grade_lo > grade_hi:
                    continue
                conflicts.append(
                    WindowOverlapConflict(
                        layer_id=layer.layer_id,
                        higher_rule_id=a.rule_id,
                        lower_rule_id=b.rule_id,
                        overlap_slot_start=slot_lo,
                        overlap_slot_end=slot_hi,
                        overlap_start_utc=time_lo.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                        overlap_end_utc=time_hi.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                        shared_instruments=shared_inst,
                        resolution_rule=f"priority({a.priority})>=priority({b.priority})_tiebreak_rule_id",
                    )
                )
    conflicts.sort(key=lambda c: (c.layer_id, c.higher_rule_id, c.lower_rule_id))
    return tuple(conflicts)


def select_variant_by_coordinate(arms: tuple[ExperimentArm, ...], arm_unit: float) -> ExperimentArm:
    """Select an arm deterministically using cumulative weight intervals over canonically sorted arms."""
    ordered = sorted(arms, key=lambda item: item.variant_id)
    cumulative = 0.0
    for arm in ordered:
        cumulative += arm.weight
        if arm_unit < cumulative:
            return arm
    return ordered[-1]


def arbitrate_layer_for_request(
    layer: OrthogonalLayer,
    request: NormalizedLessonRequest,
    bucket_id: int,
    arm_unit_resolver,
    active_rollbacks: dict[str, RollbackOverride] | None = None,
) -> tuple[LayerRoutingDecision, ConflictAuditEntry | None]:
    """Arbitrate mutually exclusive slot rules in a single layer with explicit priority ordering."""
    rollbacks = active_rollbacks or {}
    matching_active: list[ExperimentRule] = []
    inactive_window_ids: list[str] = []

    for rule in layer.rules:
        if request.instrument not in rule.instruments:
            continue
        if not (rule.min_grade <= request.exam_grade <= rule.max_grade):
            continue
        if not (rule.slot_start <= bucket_id < rule.slot_end):
            continue
        if not is_within_half_open_utc(request.eval_time_utc, rule.start_utc, rule.end_utc):
            inactive_window_ids.append(rule.rule_id)
            continue
        matching_active.append(rule)

    inactive_window_ids.sort()
    if not matching_active:
        status = "NO_ACTIVE_WINDOW_RULE" if inactive_window_ids else "NO_MATCHING_SLOT_RULE"
        return (
            LayerRoutingDecision(
                layer_id=layer.layer_id,
                bucket_id=bucket_id,
                matched=False,
                status_code=status,
                rule_id=None,
                experiment_id=None,
                variant_id=None,
                is_control=True,
                rolled_back_to_control=False,
                rollback_voucher_id=None,
                candidate_rule_count=0,
                inactive_window_rules=tuple(inactive_window_ids),
            ),
            None,
        )

    # Order-independent deterministic arbitration: highest priority wins, then lexicographical rule_id.
    matching_active.sort(key=lambda r: (-r.priority, r.rule_id))
    winner = matching_active[0]
    suppressed = tuple(r.rule_id for r in matching_active[1:])

    conflict_entry: ConflictAuditEntry | None = None
    if suppressed:
        conflict_entry = ConflictAuditEntry(
            layer_id=layer.layer_id,
            bucket_id=bucket_id,
            winner_rule_id=winner.rule_id,
            winner_priority=winner.priority,
            suppressed_rule_ids=suppressed,
            conflict_reason="MUTUALLY_EXCLUSIVE_SLOT_PRIORITY_ARBITRATION",
            resolution_key=f"(-{winner.priority},{winner.rule_id})",
        )

    rollback = rollbacks.get(winner.experiment_id)
    if rollback is not None and rollback.covers_instrument(request.instrument):
        return (
            LayerRoutingDecision(
                layer_id=layer.layer_id,
                bucket_id=bucket_id,
                matched=True,
                status_code="ROLLED_BACK_TO_CONTROL",
                rule_id=winner.rule_id,
                experiment_id=winner.experiment_id,
                variant_id=rollback.control_variant,
                is_control=True,
                rolled_back_to_control=True,
                rollback_voucher_id=rollback.voucher_id,
                candidate_rule_count=len(matching_active),
                inactive_window_rules=tuple(inactive_window_ids),
            ),
            conflict_entry,
        )

    arm_coord = float(arm_unit_resolver(request.family_id, winner.experiment_id, layer.layer_salt))
    chosen_arm = select_variant_by_coordinate(winner.arms, arm_coord)
    return (
        LayerRoutingDecision(
            layer_id=layer.layer_id,
            bucket_id=bucket_id,
            matched=True,
            status_code="ASSIGNED_OK",
            rule_id=winner.rule_id,
            experiment_id=winner.experiment_id,
            variant_id=chosen_arm.variant_id,
            is_control=chosen_arm.is_control or chosen_arm.variant_id == winner.control_variant,
            rolled_back_to_control=False,
            rollback_voucher_id=None,
            candidate_rule_count=len(matching_active),
            inactive_window_rules=tuple(inactive_window_ids),
        ),
        conflict_entry,
    )
