"""Prospective Gym-ready falsifier for Training-Free Cross-Model Steering (PC-XARCH + PDK-DARK-07).

Methods-only, pure Python >=3.10 standard library (zero private data, zero live activation):
  - Strictly typed frozen scope, distinct donor != recipient, globally unique cross-horizon
    receipt IDs, matched split counts & single consistent train-only recipient normalization
    across all 4 direction slots (A->A, B->B, A->B, B->A) and all tested horizons.
  - Exact binding of Ville e-process hits to measured split deltas ((aligned - null) > margin_bp);
    never accepts unverified or mismatched hit bits or non-positive Ville thresholds.
  - Paired unit-preserving non-identity sign-flip randomization over K >= 10 independent splits
    (preserves paired cohort alignment rather than pooling 2M unpaired values).
  - Honest multi-step cliff: emits SURVIVED_1STEP_WITH_MULTISTEP_CLIFF ONLY when H=1 clears
    AND a fully complete, normalized, matched, blind, separately confirmed H>=2 panel empirically
    fails; incomplete or unconfirmed horizons withhold cleanly (never misclassified as cliff).
  - Scope-bound ExplorationBudgetLedger enforcing literal bool authorization, capping present
    compute, retaining negative verdicts linked by attempt_id, and tracking delayed later reuse
    without refunding effort or imposing an immediate market-payback gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import random
from statistics import mean
from typing import Any

from .compass_bridge import compass_steering_abstention_probe

VALID_DIRECTIONS = ("A->A", "B->B", "A->B", "B->A")
ALLOWED_TRAIN_ONLY_NORMS = frozenset(
    {"rms_norm", "zscore_diag", "whitened_shrinkage", "layer_norm_train_only"}
)
MIN_INDEPENDENT_SPLITS_FOR_PAIRED_NULL = 10


class ExplorationBudgetLedger:
    """Scope-locked ledger capping present exploration compute and retaining negative verdicts.

    No immediate market-payback gate. Verified later reuse is attributed by independent
    downstream decision ID without refunding spent compute or altering the recorded verdict.
    """

    def __init__(self, scope: str, compute_cap: int, capability_question: str) -> None:
        if type(scope) is not str or not scope.strip():
            raise ValueError("NONEMPTY_SCOPE_REQUIRED")
        if type(compute_cap) is not int or compute_cap <= 0:
            raise ValueError("POSITIVE_INTEGER_COMPUTE_CAP_REQUIRED")
        if type(capability_question) is not str or not capability_question.strip():
            raise ValueError("NONEMPTY_CAPABILITY_QUESTION_REQUIRED")
        self.scope = scope
        self.compute_cap = compute_cap
        self.capability_question = capability_question
        self.spent = 0
        self._attempts: dict[str, int] = {}
        self._outcomes: dict[str, dict[str, Any]] = {}
        self._later_uses: dict[str, str] = {}

    def reserve(
        self,
        scope: str,
        attempt_id: str,
        cost: int,
        *,
        authorized: bool = True,
    ) -> bool:
        """Charge authorized same-scope exploration compute up front, even on failure."""
        if scope != self.scope:
            return False
        if type(authorized) is not bool or not authorized:
            return False
        if type(attempt_id) is not str or not attempt_id.strip():
            return False
        if type(cost) is not int or cost <= 0:
            return False
        if attempt_id in self._attempts:
            return False
        if cost > self.compute_cap - self.spent:
            return False
        self._attempts[attempt_id] = cost
        self.spent += cost
        return True

    def record_outcome(
        self,
        scope: str,
        attempt_id: str,
        verdict: str,
        *,
        is_negative: bool,
    ) -> bool:
        """Bind an immutable attempt verdict (retaining negatives explicitly alongside cost)."""
        if scope != self.scope or attempt_id not in self._attempts:
            return False
        if type(verdict) is not str or not verdict.strip():
            return False
        if type(is_negative) is not bool:
            return False
        if attempt_id in self._outcomes:
            return False
        self._outcomes[attempt_id] = {
            "attempt_id": attempt_id,
            "cost": self._attempts[attempt_id],
            "verdict": verdict,
            "is_negative": is_negative,
        }
        return True

    def record_later_use(
        self,
        scope: str,
        attempt_id: str,
        decision_id: str,
        *,
        independently_verified: bool,
    ) -> bool:
        """Attribute a later downstream use without refunding compute or altering verdict.

        Requires a prior recorded outcome for attempt_id and a distinct later decision_id
        (never accepts unadjudicated pending reservations or attempt_id self-citation).
        """
        if scope != self.scope:
            return False
        if type(independently_verified) is not bool or not independently_verified:
            return False
        if attempt_id not in self._attempts or attempt_id not in self._outcomes:
            return False
        if type(decision_id) is not str or not decision_id.strip():
            return False
        if decision_id == attempt_id or decision_id in self._attempts:
            return False
        if decision_id in self._later_uses:
            return False
        self._later_uses[decision_id] = attempt_id
        return True

    def summary(self) -> dict[str, Any]:
        neg_n = sum(1 for o in self._outcomes.values() if o["is_negative"])
        detached_outcomes = {k: dict(v) for k, v in self._outcomes.items()}
        return {
            "scope": self.scope,
            "capability_question": self.capability_question,
            "compute_cap": self.compute_cap,
            "spent": self.spent,
            "remaining": self.compute_cap - self.spent,
            "attempts_logged": len(self._attempts),
            "outcomes_recorded": len(self._outcomes),
            "negative_outcomes_retained": neg_n,
            "retained_outcomes": detached_outcomes,
            "verified_later_uses": len(self._later_uses),
            "market_payback_gate_applied": False,
            "negatives_retained": True,
        }


@dataclass(frozen=True)
class DirectionSlotObservation:
    """One direction slot (A->A, B->B, A->B, or B->A) at a fixed horizon H."""

    direction: str
    horizon: int
    receipt_id: str
    sensor_source_id: str
    norm_method: str
    train_only_norm_verified: bool
    matched_control_verified: bool
    split_ids: tuple[str, ...]
    split_margins_bp: tuple[int, ...]
    null_baseline_bp: tuple[int, ...]
    ville_hit_bits: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.direction not in VALID_DIRECTIONS:
            raise ValueError(f"INVALID_DIRECTION:{self.direction}")
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError(f"INVALID_HORIZON:{self.horizon}")
        if type(self.receipt_id) is not str or not self.receipt_id.strip():
            raise ValueError("RECEIPT_ID_REQUIRED")
        if type(self.sensor_source_id) is not str or not self.sensor_source_id.strip():
            raise ValueError("SENSOR_SOURCE_ID_REQUIRED")
        if type(self.norm_method) is not str or not self.norm_method.strip():
            raise ValueError("NORM_METHOD_REQUIRED")
        if type(self.train_only_norm_verified) is not bool:
            raise ValueError("LITERAL_BOOL_TRAIN_ONLY_NORM_REQUIRED")
        if type(self.matched_control_verified) is not bool:
            raise ValueError("LITERAL_BOOL_MATCHED_CONTROL_REQUIRED")
        if (
            type(self.split_ids) is not tuple
            or not self.split_ids
            or any(type(sid) is not str or not sid.strip() for sid in self.split_ids)
            or len(set(self.split_ids)) != len(self.split_ids)
        ):
            raise ValueError("UNIQUE_NONEMPTY_SPLIT_IDS_TUPLE_REQUIRED")
        if (
            type(self.split_margins_bp) is not tuple
            or type(self.null_baseline_bp) is not tuple
            or type(self.ville_hit_bits) is not tuple
        ):
            raise ValueError("OBSERVATION_ARRAYS_MUST_BE_TUPLES")
        n = len(self.split_ids)
        if not (len(self.split_margins_bp) == len(self.null_baseline_bp) == len(self.ville_hit_bits) == n):
            raise ValueError("SPLIT_IDS_MARGINS_NULL_VILLE_LEN_MISMATCH")
        for x in self.split_margins_bp + self.null_baseline_bp:
            if type(x) is not int or not -10000 <= x <= 10000:
                raise ValueError(f"OUT_OF_BASIS_PTS_DOMAIN:{x}")
        if any(type(b) is not int or b not in (0, 1) for b in self.ville_hit_bits):
            raise ValueError("VILLE_HITS_MUST_BE_BINARY_INTS")


@dataclass(frozen=True)
class SteeringHorizonPanel:
    """Matched 4-direction evaluation panel at a single horizon H."""

    scope: str
    horizon: int
    donor_model: str
    recipient_model: str
    slots: tuple[DirectionSlotObservation, ...]
    prospective_blind: bool
    separate_confirmation: bool

    def __post_init__(self) -> None:
        if type(self.scope) is not str or not self.scope.strip():
            raise ValueError("NONEMPTY_PANEL_SCOPE_REQUIRED")
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError(f"INVALID_PANEL_HORIZON:{self.horizon}")
        if type(self.donor_model) is not str or not self.donor_model.strip():
            raise ValueError("NONEMPTY_DONOR_MODEL_REQUIRED")
        if type(self.recipient_model) is not str or not self.recipient_model.strip():
            raise ValueError("NONEMPTY_RECIPIENT_MODEL_REQUIRED")
        if self.donor_model == self.recipient_model:
            raise ValueError(f"DONOR_EQUALS_RECIPIENT_FORBIDDEN:{self.donor_model}")
        if type(self.prospective_blind) is not bool:
            raise ValueError("LITERAL_BOOL_PROSPECTIVE_BLIND_REQUIRED")
        if type(self.separate_confirmation) is not bool:
            raise ValueError("LITERAL_BOOL_SEPARATE_CONFIRMATION_REQUIRED")
        if type(self.slots) is not tuple or not self.slots:
            raise ValueError("NONEMPTY_SLOTS_TUPLE_REQUIRED")
        for s in self.slots:
            if not isinstance(s, DirectionSlotObservation):
                raise ValueError("SLOT_MUST_BE_DIRECTION_SLOT_OBSERVATION")


@dataclass(frozen=True)
class SteeringEvaluationReport:
    """Structured prospective steering verdict with 3-axis separation."""

    scope: str
    verdict: str
    horizon_results: dict[int, dict[str, Any]]
    horizon_cliff_detected: bool
    max_cleared_horizon: int
    shared_sensor_warnings: tuple[str, ...]
    opportunity_gaps: tuple[str, ...]
    confidence: dict[str, Any]
    scarcity: dict[str, Any]
    unlock_potential: dict[str, Any]
    live_activation: bool = False


def exact_ville_eprocess(hits: tuple[int, ...], *, eps: Fraction = Fraction(1, 4)) -> Fraction:
    """Exact rational Ville e-process under H0: P(hit=1 | F_{t-1}) <= 1/2."""
    if not isinstance(eps, Fraction) or not (Fraction(0, 1) < eps < Fraction(1, 1)):
        raise ValueError("VILLE_EPS_MUST_BE_FRACTION_IN_OPEN_0_1")
    w = Fraction(1, 1)
    for h in hits:
        w *= (Fraction(1, 1) + eps) if h == 1 else (Fraction(1, 1) - eps)
    return w


def _paired_nonidentity_sign_flip_p(
    deltas: list[int],
    *,
    n_perms: int = 1000,
    seed: int = 20261230,
) -> tuple[Fraction, int]:
    """Paired-unit sign-flip randomization preserving exact within-unit pairing.

    Under H0 (exchangeable aligned vs null labels within each independent split unit),
    draws n_perms Monte Carlo assignments with replacement from the 2^K - 1 non-identity
    matched-pair sign-flip space (requires K >= 10 -> space size >= 1,023).
    """
    k = len(deltas)
    if k < MIN_INDEPENDENT_SPLITS_FOR_PAIRED_NULL:
        raise ValueError(
            f"PAIRED_SIGN_FLIP_REQUIRES_K_GE_{MIN_INDEPENDENT_SPLITS_FOR_PAIRED_NULL}:{k}"
        )
    obs = mean(deltas)
    rng = random.Random(seed)
    n_ge = 0
    for _ in range(n_perms):
        while True:
            signs = [1 if rng.getrandbits(1) else -1 for _ in range(k)]
            if any(s == -1 for s in signs):
                break
        stat = mean(s * d for s, d in zip(signs, deltas))
        if stat >= obs - 1e-12:
            n_ge += 1
    return Fraction(n_ge + 1, n_perms + 1), n_ge


def evaluate_prospective_steering(
    panels: list[SteeringHorizonPanel],
    *,
    margin_bp: int = 200,
    alpha: Fraction = Fraction(1, 20),
    n_perms: int = 1000,
    seed: int = 20261230,
    ville_threshold: Fraction = Fraction(20, 1),
    budget_ledger: ExplorationBudgetLedger | None = None,
    attempt_id: str | None = None,
    attempt_cost: int = 1,
    platos_compass_module: Any | None = None,
) -> dict[str, Any]:
    """Evaluate matched 4-direction steering across 1-step & longer horizons with strict S=0 gates."""
    if not isinstance(panels, list) or not panels:
        raise ValueError("AT_LEAST_ONE_HORIZON_PANEL_REQUIRED")
    for p in panels:
        if not isinstance(p, SteeringHorizonPanel):
            raise ValueError("PANEL_MUST_BE_STEERING_HORIZON_PANEL")
    if type(n_perms) is not int or n_perms < 1000:
        raise ValueError("N_PERMS_MUST_BE_AT_LEAST_1000")
    if type(seed) is not int:
        raise ValueError("INT_SEED_REQUIRED")
    if type(attempt_cost) is not int or attempt_cost <= 0:
        raise ValueError("POSITIVE_INT_ATTEMPT_COST_REQUIRED")
    if type(margin_bp) is not int or margin_bp < 0:
        raise ValueError("NONNEGATIVE_INT_MARGIN_BP_REQUIRED")
    if not isinstance(alpha, Fraction) or not (Fraction(0, 1) < alpha < Fraction(1, 1)):
        raise ValueError("ALPHA_MUST_BE_FRACTION_IN_OPEN_0_1")
    if not isinstance(ville_threshold, Fraction) or ville_threshold <= Fraction(1, 1):
        raise ValueError("VILLE_THRESHOLD_MUST_BE_FRACTION_GT_1")

    ordered_panels = sorted(panels, key=lambda p: p.horizon)
    root_scope = ordered_panels[0].scope
    root_donor = ordered_panels[0].donor_model
    root_recipient = ordered_panels[0].recipient_model
    horizons = [p.horizon for p in ordered_panels]
    if len(set(horizons)) != len(horizons):
        raise ValueError("DUPLICATE_HORIZON_IN_PANELS")
    for p in ordered_panels[1:]:
        if (p.scope, p.donor_model, p.recipient_model) != (root_scope, root_donor, root_recipient):
            raise ValueError(
                f"CROSS_HORIZON_SCOPE_OR_MODEL_MISMATCH:{(p.scope, p.donor_model, p.recipient_model)}"
            )

    aid = attempt_id or f"steer-{root_scope}-h{'_'.join(map(str, horizons))}"
    if budget_ledger is not None:
        if not budget_ledger.reserve(root_scope, aid, attempt_cost, authorized=True):
            raise ValueError(f"EXPLORATION_BUDGET_REJECTED:{root_scope}:{aid}")

    horizon_results: dict[int, dict[str, Any]] = {}
    shared_sensor_warnings: list[str] = []
    opportunity_gaps: list[str] = []
    cleared_horizons: list[int] = []
    empirically_failed_complete_horizons: list[int] = []
    underpowered_horizons: list[int] = []
    incomplete_or_unconfirmed_horizons: list[int] = []
    all_p_raw: list[Fraction] = []
    ville_eps = Fraction(1, 4)
    bonf_alpha = alpha / (2 * len(ordered_panels))
    min_attainable_p = Fraction(1, n_perms + 1)
    bonf_p_attainable = min_attainable_p <= bonf_alpha

    global_receipts_seen: set[str] = set()
    global_split_ids_ref: tuple[str, ...] | None = None
    global_norm_ref: str | None = None

    for panel in ordered_panels:
        by_dir: dict[str, DirectionSlotObservation] = {}
        sources_seen: dict[str, list[str]] = {}
        slot_errors: list[str] = []

        for s in panel.slots:
            if s.horizon != panel.horizon:
                slot_errors.append(f"HORIZON_MISMATCH:{s.direction}:{s.horizon}!={panel.horizon}")
            if s.direction in by_dir:
                slot_errors.append(f"CONFLICT_DUPLICATE_DIRECTION:{s.direction}")
                continue
            if s.receipt_id in global_receipts_seen:
                slot_errors.append(f"DUPLICATE_OR_CROSS_HORIZON_RECEIPT:{s.receipt_id}")
            global_receipts_seen.add(s.receipt_id)
            sources_seen.setdefault(s.sensor_source_id, []).append(s.direction)
            by_dir[s.direction] = s

            # Enforce identical matched split denominator & split IDs across all slots & horizons
            if global_split_ids_ref is None:
                global_split_ids_ref = s.split_ids
            elif s.split_ids != global_split_ids_ref:
                slot_errors.append(f"SPLIT_COHORT_MISMATCH:{s.direction}")

            # Enforce single consistent train-only normalization method across slots & horizons
            if global_norm_ref is None:
                global_norm_ref = s.norm_method
            elif s.norm_method != global_norm_ref:
                slot_errors.append(f"MIXED_NORM_METHOD:{s.direction}:{s.norm_method}!={global_norm_ref}")

            # Bind Ville hit bits strictly to measured split deltas ((aligned - null) > margin_bp)
            expected_hits = tuple(
                1 if (a - b) > margin_bp else 0
                for a, b in zip(s.split_margins_bp, s.null_baseline_bp)
            )
            if s.ville_hit_bits != expected_hits:
                slot_errors.append(f"VILLE_HITS_UNBOUND_TO_EVIDENCE:{s.direction}")

        missing = [d for d in VALID_DIRECTIONS if d not in by_dir]
        if len(missing) == 1:
            opportunity_gaps.append(
                f"H={panel.horizon}:SINGLE_MISSING_DIRECTION:{missing[0]}"
            )
        elif missing:
            opportunity_gaps.append(
                f"H={panel.horizon}:MISSING_DIRECTIONS:{','.join(missing)}"
            )

        for src_id, dirs in sorted(sources_seen.items()):
            if len(dirs) > 1:
                shared_sensor_warnings.append(
                    f"H={panel.horizon}:SHARED_OR_DUPLICATED_SENSOR:{src_id}:on:{','.join(sorted(dirs))}"
                )

        distinct_sources = len(sources_seen)
        k_splits = len(global_split_ids_ref) if global_split_ids_ref is not None else 0
        max_attainable_ville = (Fraction(1, 1) + ville_eps) ** k_splits if k_splits > 0 else Fraction(1, 1)
        ville_threshold_attainable = max_attainable_ville >= ville_threshold
        enough_splits_for_sign_flip = k_splits >= MIN_INDEPENDENT_SPLITS_FOR_PAIRED_NULL
        power_ok = enough_splits_for_sign_flip and ville_threshold_attainable and bonf_p_attainable
        controls_complete = (
            len(missing) == 0
            and len(slot_errors) == 0
            and distinct_sources == 4
        )

        norm_violation = False
        matched_violation = False
        slot_summaries: dict[str, Any] = {}
        for d in VALID_DIRECTIONS:
            if d not in by_dir:
                slot_summaries[d] = {"status": "MISSING"}
                continue
            s = by_dir[d]
            slot_norm_ok = (
                s.train_only_norm_verified
                and s.norm_method in ALLOWED_TRAIN_ONLY_NORMS
                and s.norm_method == global_norm_ref
            )
            if not slot_norm_ok:
                norm_violation = True
            if not s.matched_control_verified:
                matched_violation = True
            deltas = [a - b for a, b in zip(s.split_margins_bp, s.null_baseline_bp)]
            ville_w = exact_ville_eprocess(s.ville_hit_bits)
            if len(deltas) >= MIN_INDEPENDENT_SPLITS_FOR_PAIRED_NULL:
                p_raw, n_ge = _paired_nonidentity_sign_flip_p(
                    deltas,
                    n_perms=n_perms,
                    seed=seed + 100 * panel.horizon + VALID_DIRECTIONS.index(d),
                )
                p_str = f"{p_raw.numerator}/{p_raw.denominator}"
            else:
                p_raw, n_ge, p_str = None, None, None
            slot_summaries[d] = {
                "status": "MEASURED",
                "norm_method": s.norm_method,
                "train_only_norm_verified": slot_norm_ok,
                "matched_control_verified": s.matched_control_verified,
                "n_splits": len(deltas),
                "mean_delta_bp": round(mean(deltas), 2),
                "min_delta_bp": min(deltas),
                "ville_mt_float": round(float(ville_w), 4),
                "ville_ge_threshold": ville_w >= ville_threshold,
                "paired_sign_flip_p_raw": p_str,
                "paired_sign_flip_n_ge": n_ge,
                "clears_margin": min(deltas) > margin_bp and mean(deltas) > margin_bp,
            }
            if d in ("A->B", "B->A") and p_raw is not None:
                all_p_raw.append(p_raw)

        norm_ok = (len(missing) == 0) and not norm_violation
        matched_ok = (len(missing) == 0) and not matched_violation

        cross_clears = False
        diag_healthy = False
        compass_check = None
        if controls_complete and norm_ok and matched_ok and power_ok:
            s_aa = slot_summaries["A->A"]
            s_bb = slot_summaries["B->B"]
            s_ab = slot_summaries["A->B"]
            s_ba = slot_summaries["B->A"]
            diag_healthy = s_aa["clears_margin"] and s_bb["clears_margin"]
            p_ab = Fraction(*map(int, s_ab["paired_sign_flip_p_raw"].split("/")))
            p_ba = Fraction(*map(int, s_ba["paired_sign_flip_p_raw"].split("/")))
            cross_clears = (
                diag_healthy
                and s_ab["clears_margin"]
                and s_ba["clears_margin"]
                and s_ab["ville_ge_threshold"]
                and s_ba["ville_ge_threshold"]
                and p_ab <= bonf_alpha
                and p_ba <= bonf_alpha
            )
            aa_lo, aa_hi = min(by_dir["A->A"].split_margins_bp), max(by_dir["A->A"].split_margins_bp)
            ab_lo, ab_hi = min(by_dir["A->B"].split_margins_bp), max(by_dir["A->B"].split_margins_bp)
            ba_lo, ba_hi = min(by_dir["B->A"].split_margins_bp), max(by_dir["B->A"].split_margins_bp)
            compass_check = compass_steering_abstention_probe(
                scope=f"{panel.scope}_h{panel.horizon}",
                raw_center_bp=(aa_lo, aa_hi),
                left_arm_bp=(ab_lo, ab_hi),
                right_arm_bp=(ba_lo, ba_hi),
                curvature_bound=None,
                bound_receipt=None,
                margin_bp=margin_bp,
                platos_compass_module=platos_compass_module,
            )

        panel_valid_for_adjudication = (
            controls_complete
            and norm_ok
            and matched_ok
            and power_ok
            and panel.prospective_blind
            and panel.separate_confirmation
        )
        horizon_pass = panel_valid_for_adjudication and cross_clears
        if horizon_pass:
            cleared_horizons.append(panel.horizon)
        elif panel_valid_for_adjudication and not cross_clears:
            empirically_failed_complete_horizons.append(panel.horizon)
        else:
            incomplete_or_unconfirmed_horizons.append(panel.horizon)
            if controls_complete and norm_ok and matched_ok and not power_ok:
                underpowered_horizons.append(panel.horizon)

        horizon_results[panel.horizon] = {
            "horizon": panel.horizon,
            "controls_complete": controls_complete,
            "distinct_sensor_sources": distinct_sources,
            "n_splits": k_splits,
            "power_ok": power_ok,
            "max_attainable_ville_float": round(float(max_attainable_ville), 6),
            "ville_threshold_attainable": ville_threshold_attainable,
            "bonferroni_p_attainable": bonf_p_attainable,
            "norm_ok": norm_ok,
            "norm_violation": norm_violation,
            "matched_ok": matched_ok,
            "matched_violation": matched_violation,
            "diag_self_probes_healthy": diag_healthy,
            "cross_directions_clear": cross_clears,
            "prospective_blind": panel.prospective_blind,
            "separate_confirmation": panel.separate_confirmation,
            "panel_valid_for_adjudication": panel_valid_for_adjudication,
            "horizon_cleared": horizon_pass,
            "slot_errors": slot_errors,
            "slots": slot_summaries,
            "compass_local_abstention": compass_check,
        }

    # Empirical multi-step cliff requires monotone low-horizon clear AND higher-horizon
    # FULLY VALIDATED empirical failure, with ZERO incomplete/unconfirmed horizons masking it!
    horizon_cliff_detected = (
        bool(cleared_horizons)
        and bool(empirically_failed_complete_horizons)
        and max(cleared_horizons) < min(empirically_failed_complete_horizons)
        and len(incomplete_or_unconfirmed_horizons) == 0
    )

    if incomplete_or_unconfirmed_horizons:
        if any(hr["norm_violation"] for hr in horizon_results.values()):
            verdict = "KILLED_UNNORMALIZED_OR_LEAKY_RECIPIENT"
        elif any(
            not hr["controls_complete"] or hr["matched_violation"]
            for hr in horizon_results.values()
        ):
            verdict = "BLOCKED_INCOMPLETE_OR_SHARED_CONTROLS"
        elif underpowered_horizons:
            verdict = "UNDERPOWERED_INSUFFICIENT_SPLITS_FOR_THRESHOLD"
        else:
            verdict = "WITHHELD_INCOMPLETE_OR_UNCONFIRMED_HORIZON"
    elif not cleared_horizons:
        verdict = "KILLED_PROSPECTIVE_STEERING_NULL"
    elif horizon_cliff_detected:
        if cleared_horizons == [1]:
            verdict = "SURVIVED_1STEP_WITH_MULTISTEP_CLIFF"
        else:
            verdict = "SURVIVED_LOW_HORIZON_WITH_HIGH_HORIZON_CLIFF"
    elif empirically_failed_complete_horizons:
        verdict = "KILLED_NONMONOTONE_HORIZON_RESPONSE"
    else:
        verdict = "SURVIVED_PROSPECTIVE_STEERING"

    is_negative = not verdict.startswith("SURVIVED_")
    if budget_ledger is not None:
        budget_ledger.record_outcome(root_scope, aid, verdict, is_negative=is_negative)

    max_cleared_h = max(cleared_horizons) if cleared_horizons else 0
    return {
        "schema": "pc_xarch_prospective_steering_report.v1",
        "scope": root_scope,
        "donor_model": root_donor,
        "recipient_model": root_recipient,
        "verdict": verdict,
        "horizon_results": horizon_results,
        "horizon_cliff_detected": horizon_cliff_detected,
        "max_cleared_horizon": max_cleared_h,
        "shared_sensor_warnings": shared_sensor_warnings,
        "opportunity_gaps": opportunity_gaps,
        "confidence": {
            "exchangeability_model": "PAIRED_UNIT_SIGN_FLIP_NONIDENTITY",
            "min_independent_splits_required": MIN_INDEPENDENT_SPLITS_FOR_PAIRED_NULL,
            "cleared_horizons": cleared_horizons,
            "empirically_failed_complete_horizons": empirically_failed_complete_horizons,
            "underpowered_horizons": underpowered_horizons,
            "incomplete_or_unconfirmed_horizons": incomplete_or_unconfirmed_horizons,
            "tested_horizons": horizons,
            "alpha_exact": f"{alpha.numerator}/{alpha.denominator}",
            "ville_threshold_exact": f"{ville_threshold.numerator}/{ville_threshold.denominator}",
            "n_perms": n_perms,
            "min_cross_p_raw": (
                f"{min(all_p_raw).numerator}/{min(all_p_raw).denominator}"
                if all_p_raw
                else None
            ),
        },
        "scarcity": {
            "horizons_cleared_fraction": f"{len(cleared_horizons)}/{len(horizons)}",
            "horizon_cliff_detected": horizon_cliff_detected,
            "single_opportunity_gaps": len(opportunity_gaps),
        },
        "unlock_potential": {
            "capability_question": (
                "Does train-only recipient normalization unlock zero-word cross-family steering "
                "across matched A->A, B->B, A->B, B->A probes, and at what horizon H does it break?"
            ),
            "market_payback_gate_applied": False,
            "exploration_ledger": (
                budget_ledger.summary() if budget_ledger is not None else None
            ),
        },
        "live_activation": False,
        "certifies_zero_unknowns": False,
    }


def build_synthetic_steering_panels() -> tuple[SteeringHorizonPanel, SteeringHorizonPanel]:
    """Build deterministic clean-room 16-split synthetic H=1 (pass) & H=4 (empirical cliff) panels."""
    sids = tuple(f"split_{i:02d}" for i in range(16))
    jit = tuple(((i % 5) - 2) * 30 for i in range(16))

    def _slot(
        direction: str,
        horizon: int,
        rec: str,
        src: str,
        norm: str,
        train_only: bool,
        base_a: int,
        base_n: int,
        margin_bp: int = 200,
    ) -> DirectionSlotObservation:
        a = tuple(base_a + j for j in jit)
        n = tuple(base_n - j // 2 for j in jit)
        hits = tuple(1 if (x - y) > margin_bp else 0 for x, y in zip(a, n))
        return DirectionSlotObservation(
            direction=direction,
            horizon=horizon,
            receipt_id=rec,
            sensor_source_id=src,
            norm_method=norm,
            train_only_norm_verified=train_only,
            matched_control_verified=True,
            split_ids=sids,
            split_margins_bp=a,
            null_baseline_bp=n,
            ville_hit_bits=hits,
        )

    p_h1 = SteeringHorizonPanel(
        scope="pdk_dark_07_synth",
        horizon=1,
        donor_model="SynthDonorA",
        recipient_model="SynthRecipB",
        prospective_blind=True,
        separate_confirmation=True,
        slots=(
            _slot("A->A", 1, "r1_aa", "s1_aa", "rms_norm", True, 9200, 5000),
            _slot("B->B", 1, "r1_bb", "s1_bb", "rms_norm", True, 9000, 5000),
            _slot("A->B", 1, "r1_ab", "s1_ab", "rms_norm", True, 8400, 5000),
            _slot("B->A", 1, "r1_ba", "s1_ba", "rms_norm", True, 8600, 5000),
        ),
    )
    p_h4 = SteeringHorizonPanel(
        scope="pdk_dark_07_synth",
        horizon=4,
        donor_model="SynthDonorA",
        recipient_model="SynthRecipB",
        prospective_blind=True,
        separate_confirmation=True,
        slots=(
            _slot("A->A", 4, "r4_aa", "s4_aa", "rms_norm", True, 8800, 5000),
            _slot("B->B", 4, "r4_bb", "s4_bb", "rms_norm", True, 8600, 5000),
            _slot("A->B", 4, "r4_ab", "s4_ab", "rms_norm", True, 3300, 5000),
            _slot("B->A", 4, "r4_ba", "s4_ba", "rms_norm", True, 3500, 5000),
        ),
    )
    return p_h1, p_h4


def run_steering_synthetic_selftest(
    *, platos_compass_module: Any | None = None
) -> dict[str, Any]:
    """Clean-room synthetic PASS & KILL self-test suite (zero real-model claim!)."""
    ledger = ExplorationBudgetLedger(
        scope="pdk_dark_07_synth",
        compute_cap=10,
        capability_question="Verify 4-direction train-only recipient norm & H=1 vs H=4 cliff gate.",
    )
    p_h1, p_h4 = build_synthetic_steering_panels()

    # 1. Synthetic H=1 PASS + complete blind H=4 empirical failure -> SURVIVED_1STEP_WITH_MULTISTEP_CLIFF
    res_cliff = evaluate_prospective_steering(
        [p_h1, p_h4],
        budget_ledger=ledger,
        attempt_id="synth_h1_h4",
        attempt_cost=3,
        platos_compass_module=platos_compass_module,
    )
    assert res_cliff["verdict"] == "SURVIVED_1STEP_WITH_MULTISTEP_CLIFF"
    assert res_cliff["horizon_cliff_detected"] is True
    assert res_cliff["max_cleared_horizon"] == 1
    assert res_cliff["horizon_results"][1]["compass_local_abstention"]["heading_withheld"] is True

    # 2. KILL: raw unnormalized recipient MUST fail (and retain negative outcome in ledger!)
    raw_slot = DirectionSlotObservation(
        direction="A->B",
        horizon=1,
        receipt_id="rraw_ab",
        sensor_source_id="s1_ab",
        norm_method="raw",
        train_only_norm_verified=False,
        matched_control_verified=True,
        split_ids=p_h1.slots[2].split_ids,
        split_margins_bp=p_h1.slots[2].split_margins_bp,
        null_baseline_bp=p_h1.slots[2].null_baseline_bp,
        ville_hit_bits=p_h1.slots[2].ville_hit_bits,
    )
    p_raw = SteeringHorizonPanel(
        scope="pdk_dark_07_synth",
        horizon=1,
        donor_model="SynthDonorA",
        recipient_model="SynthRecipB",
        prospective_blind=True,
        separate_confirmation=True,
        slots=(p_h1.slots[0], p_h1.slots[1], raw_slot, p_h1.slots[3]),
    )
    res_raw = evaluate_prospective_steering(
        [p_raw], budget_ledger=ledger, attempt_id="synth_raw_kill", attempt_cost=1
    )
    assert res_raw["verdict"] == "KILLED_UNNORMALIZED_OR_LEAKY_RECIPIENT"
    assert ledger.summary()["negative_outcomes_retained"] == 1

    # 3. BLOCK: shared/duplicated sensor across A->B and B->A MUST block
    dup_ab = DirectionSlotObservation(
        direction="A->B",
        horizon=1,
        receipt_id="rsh_ab",
        sensor_source_id="DUP_SENSOR",
        norm_method="rms_norm",
        train_only_norm_verified=True,
        matched_control_verified=True,
        split_ids=p_h1.slots[2].split_ids,
        split_margins_bp=p_h1.slots[2].split_margins_bp,
        null_baseline_bp=p_h1.slots[2].null_baseline_bp,
        ville_hit_bits=p_h1.slots[2].ville_hit_bits,
    )
    dup_ba = DirectionSlotObservation(
        direction="B->A",
        horizon=1,
        receipt_id="rsh_ba",
        sensor_source_id="DUP_SENSOR",
        norm_method="rms_norm",
        train_only_norm_verified=True,
        matched_control_verified=True,
        split_ids=p_h1.slots[3].split_ids,
        split_margins_bp=p_h1.slots[3].split_margins_bp,
        null_baseline_bp=p_h1.slots[3].null_baseline_bp,
        ville_hit_bits=p_h1.slots[3].ville_hit_bits,
    )
    p_shared = SteeringHorizonPanel(
        scope="pdk_shared_sensor",
        horizon=1,
        donor_model="SynthDonorA",
        recipient_model="SynthRecipB",
        prospective_blind=True,
        separate_confirmation=True,
        slots=(p_h1.slots[0], p_h1.slots[1], dup_ab, dup_ba),
    )
    res_shared = evaluate_prospective_steering([p_shared])
    assert res_shared["verdict"] == "BLOCKED_INCOMPLETE_OR_SHARED_CONTROLS"
    assert len(res_shared["shared_sensor_warnings"]) == 1

    # 4. BLOCK: H=1 PASS + H=4 missing B->A MUST NOT emit SURVIVED_1STEP_WITH_MULTISTEP_CLIFF!
    p_h4_missing = SteeringHorizonPanel(
        scope="pdk_dark_07_synth",
        horizon=4,
        donor_model="SynthDonorA",
        recipient_model="SynthRecipB",
        prospective_blind=True,
        separate_confirmation=True,
        slots=(p_h4.slots[0], p_h4.slots[1], p_h4.slots[2]),
    )
    res_gap = evaluate_prospective_steering([p_h1, p_h4_missing])
    assert res_gap["verdict"] == "BLOCKED_INCOMPLETE_OR_SHARED_CONTROLS"
    assert res_gap["horizon_cliff_detected"] is False
    assert res_gap["opportunity_gaps"] == ["H=4:SINGLE_MISSING_DIRECTION:B->A"]

    # 5. Delayed reuse attribution without refunding spent compute & rejecting cross-scope/unauthorized
    assert ledger.reserve("WRONG_SCOPE", "a_bad", 1, authorized=True) is False
    assert ledger.reserve("pdk_dark_07_synth", "a_str", 1, authorized="false") is False  # type: ignore[arg-type]
    assert ledger.record_later_use("pdk_dark_07_synth", "synth_h1_h4", "dec-later-01", independently_verified=True) is True
    assert ledger.record_later_use("pdk_dark_07_synth", "synth_h1_h4", "dec-later-02", independently_verified=False) is False
    assert ledger.spent == 4 and ledger.summary()["verified_later_uses"] == 1

    return {
        "mode": "SYNTHETIC_FIXTURE_ONLY",
        "prospective_blind_confirmation": False,
        "live_activation": False,
        "checks_passed": 5,
        "cliff_verdict": res_cliff["verdict"],
        "raw_kill_verdict": res_raw["verdict"],
        "shared_sensor_verdict": res_shared["verdict"],
        "single_gap_verdict": res_gap["verdict"],
        "ledger": ledger.summary(),
    }
