"""Prospective Gym-ready falsifier for Training-Free Cross-Model Steering (PC-XARCH + PDK-DARK-07).

Methods-only, pure Python >=3.10 standard library (zero private data, zero live activation):
  - Matched 4-direction evaluation at each horizon H: A->A, B->B, A->B, B->A.
  - Strictly training-split-only recipient normalization (no transductive test leakage).
  - 1-step vs longer-horizon (H >= 2) cliff tracking (separates 1-step steering from planning).
  - Duplicated/shared-sensor and single-slot opportunity-gap checks.
  - Bounded present exploration compute cap + delayed later-reuse attribution (NO immediate
    payback or market-utility gate for foundational search; negatives always retained).
  - Exact 1,000x fixed-point-free derangement null + exact Ville e-process.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import random
from statistics import mean
from typing import Any

from .compass_bridge import compass_steering_abstention_probe

VALID_DIRECTIONS = ("A->A", "B->B", "A->B", "B->A")
ALLOWED_TRAIN_ONLY_NORMS = frozenset(
    {"rms_norm", "zscore_diag", "whitened_shrinkage", "layer_norm_train_only"}
)


class ExplorationBudgetLedger:
    """Caps present foundational exploration compute without requiring immediate payback.

    Records independently verified later reuse over time; reuse never refunds spent
    compute or alters the recorded empirical verdict of an attempt.
    """

    def __init__(self, scope: str, compute_cap: int, capability_question: str) -> None:
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("NONEMPTY_SCOPE_REQUIRED")
        if type(compute_cap) is not int or compute_cap <= 0:
            raise ValueError("POSITIVE_INTEGER_COMPUTE_CAP_REQUIRED")
        if not isinstance(capability_question, str) or not capability_question.strip():
            raise ValueError("NONEMPTY_CAPABILITY_QUESTION_REQUIRED")
        self.scope = scope
        self.compute_cap = compute_cap
        self.capability_question = capability_question
        self.spent = 0
        self._attempts: dict[str, int] = {}
        self._later_uses: dict[str, str] = {}

    def reserve(self, attempt_id: str, cost: int, *, authorized: bool = True) -> bool:
        """Charge authorized exploration compute up front, even on negative results."""
        if not authorized or not isinstance(attempt_id, str) or not attempt_id:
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

    def record_later_use(
        self,
        attempt_id: str,
        decision_id: str,
        *,
        independently_verified: bool,
    ) -> bool:
        """Attribute a later downstream use without refunding compute or altering verdict."""
        if type(independently_verified) is not bool or not independently_verified:
            return False
        if attempt_id not in self._attempts:
            return False
        if not isinstance(decision_id, str) or not decision_id:
            return False
        if decision_id in self._later_uses:
            return False
        self._later_uses[decision_id] = attempt_id
        return True

    def summary(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "capability_question": self.capability_question,
            "compute_cap": self.compute_cap,
            "spent": self.spent,
            "remaining": self.compute_cap - self.spent,
            "attempts_logged": len(self._attempts),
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
    split_margins_bp: tuple[int, ...]
    null_baseline_bp: tuple[int, ...]
    ville_hit_bits: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.direction not in VALID_DIRECTIONS:
            raise ValueError(f"INVALID_DIRECTION:{self.direction}")
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError(f"INVALID_HORIZON:{self.horizon}")
        if not isinstance(self.receipt_id, str) or not self.receipt_id:
            raise ValueError("RECEIPT_ID_REQUIRED")
        if not isinstance(self.sensor_source_id, str) or not self.sensor_source_id:
            raise ValueError("SENSOR_SOURCE_ID_REQUIRED")
        if type(self.train_only_norm_verified) is not bool:
            raise ValueError("LITERAL_BOOL_TRAIN_ONLY_NORM_REQUIRED")
        if type(self.matched_control_verified) is not bool:
            raise ValueError("LITERAL_BOOL_MATCHED_CONTROL_REQUIRED")
        if not self.split_margins_bp or len(self.split_margins_bp) != len(
            self.null_baseline_bp
        ):
            raise ValueError("SPLIT_MARGINS_AND_NULL_MUST_BE_NONEMPTY_EQUAL_LEN")
        for x in self.split_margins_bp + self.null_baseline_bp:
            if type(x) is not int or not -10000 <= x <= 10000:
                raise ValueError(f"OUT_OF_BASIS_PTS_DOMAIN:{x}")
        if not self.ville_hit_bits or any(
            type(b) is not int or b not in (0, 1) for b in self.ville_hit_bits
        ):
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
    w = Fraction(1, 1)
    for h in hits:
        w *= (Fraction(1, 1) + eps) if h == 1 else (Fraction(1, 1) - eps)
    return w


def _fpf_derangement_one_sided_p(
    aligned_vals: list[int],
    null_vals: list[int],
    *,
    n_perms: int = 1000,
    seed: int = 20261230,
) -> tuple[Fraction, int]:
    """1,000x fixed-point-free label derangement on pooled aligned vs null split readings."""
    if len(aligned_vals) != len(null_vals) or len(aligned_vals) < 5:
        raise ValueError("FPF_STEERING_REQUIRES_AT_LEAST_5_PAIRED_SPLITS")
    pooled = list(aligned_vals) + list(null_vals)
    m = len(aligned_vals)
    obs = mean(aligned_vals) - mean(null_vals)
    rng = random.Random(seed)
    n = len(pooled)
    idx = list(range(n))
    n_ge = 0
    for _ in range(n_perms):
        while True:
            rng.shuffle(idx)
            if all(idx[i] != i for i in range(n)):
                break
        perm = [pooled[j] for j in idx]
        stat = mean(perm[:m]) - mean(perm[m:])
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
    if not panels:
        raise ValueError("AT_LEAST_ONE_HORIZON_PANEL_REQUIRED")
    if n_perms < 1000:
        raise ValueError("N_PERMS_MUST_BE_AT_LEAST_1000")
    if type(margin_bp) is not int or margin_bp < 0:
        raise ValueError("NONNEGATIVE_INT_MARGIN_BP_REQUIRED")

    if budget_ledger is not None:
        aid = attempt_id or f"steer-{panels[0].scope}-h{len(panels)}"
        if not budget_ledger.reserve(aid, attempt_cost, authorized=True):
            raise ValueError(f"EXPLORATION_BUDGET_CAP_EXCEEDED_OR_DUP:{aid}")

    ordered_panels = sorted(panels, key=lambda p: p.horizon)
    horizons = [p.horizon for p in ordered_panels]
    if len(set(horizons)) != len(horizons):
        raise ValueError("DUPLICATE_HORIZON_IN_PANELS")

    horizon_results: dict[int, dict[str, Any]] = {}
    shared_sensor_warnings: list[str] = []
    opportunity_gaps: list[str] = []
    cleared_horizons: list[int] = []
    all_p_raw: list[Fraction] = []

    for h_idx, panel in enumerate(ordered_panels):
        by_dir: dict[str, DirectionSlotObservation] = {}
        receipts_seen: set[str] = set()
        sources_seen: dict[str, list[str]] = {}
        slot_errors: list[str] = []

        for s in panel.slots:
            if s.horizon != panel.horizon:
                slot_errors.append(f"HORIZON_MISMATCH:{s.direction}:{s.horizon}!={panel.horizon}")
            if s.direction in by_dir:
                slot_errors.append(f"CONFLICT_DUPLICATE_DIRECTION:{s.direction}")
                continue
            if s.receipt_id in receipts_seen:
                slot_errors.append(f"DUPLICATE_RECEIPT:{s.receipt_id}")
            receipts_seen.add(s.receipt_id)
            sources_seen.setdefault(s.sensor_source_id, []).append(s.direction)
            by_dir[s.direction] = s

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
        controls_complete = (
            len(missing) == 0
            and len(slot_errors) == 0
            and distinct_sources == 4
        )

        # Verify train-only recipient normalization & matched controls on every slot
        norm_ok = True
        matched_ok = True
        slot_summaries: dict[str, Any] = {}
        for d in VALID_DIRECTIONS:
            if d not in by_dir:
                slot_summaries[d] = {"status": "MISSING"}
                norm_ok = False
                matched_ok = False
                continue
            s = by_dir[d]
            slot_norm_ok = (
                s.train_only_norm_verified
                and s.norm_method in ALLOWED_TRAIN_ONLY_NORMS
            )
            if not slot_norm_ok:
                norm_ok = False
            if not s.matched_control_verified:
                matched_ok = False
            deltas = [a - b for a, b in zip(s.split_margins_bp, s.null_baseline_bp)]
            ville_w = exact_ville_eprocess(s.ville_hit_bits)
            p_raw, n_ge = _fpf_derangement_one_sided_p(
                list(s.split_margins_bp),
                list(s.null_baseline_bp),
                n_perms=n_perms,
                seed=seed + 100 * panel.horizon + VALID_DIRECTIONS.index(d),
            )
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
                "fpf_p_raw": f"{p_raw.numerator}/{p_raw.denominator}",
                "fpf_n_ge": n_ge,
                "clears_margin": min(deltas) > margin_bp and mean(deltas) > margin_bp,
            }
            if d in ("A->B", "B->A"):
                all_p_raw.append(p_raw)

        # Diagonal self-probe dominance check + cross-direction clearance
        cross_clears = False
        diag_healthy = False
        compass_check = None
        if controls_complete and norm_ok and matched_ok:
            s_aa = slot_summaries["A->A"]
            s_bb = slot_summaries["B->B"]
            s_ab = slot_summaries["A->B"]
            s_ba = slot_summaries["B->A"]
            diag_healthy = s_aa["clears_margin"] and s_bb["clears_margin"]
            # Require at least BOTH cross directions or targeted obstructed recipient to clear Ville & FPF
            p_ab = Fraction(*map(int, s_ab["fpf_p_raw"].split("/")))
            p_ba = Fraction(*map(int, s_ba["fpf_p_raw"].split("/")))
            bonf_alpha = alpha / (2 * len(ordered_panels))
            cross_clears = (
                diag_healthy
                and s_ab["clears_margin"]
                and s_ba["clears_margin"]
                and s_ab["ville_ge_threshold"]
                and s_ba["ville_ge_threshold"]
                and p_ab <= bonf_alpha
                and p_ba <= bonf_alpha
            )
            # Optional Plato's Compass 2D abstention check: without curvature bound -> secants_only!
            aa_lo = min(by_dir["A->A"].split_margins_bp)
            aa_hi = max(by_dir["A->A"].split_margins_bp)
            ab_lo = min(by_dir["A->B"].split_margins_bp)
            ab_hi = max(by_dir["A->B"].split_margins_bp)
            ba_lo = min(by_dir["B->A"].split_margins_bp)
            ba_hi = max(by_dir["B->A"].split_margins_bp)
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

        horizon_pass = (
            controls_complete
            and norm_ok
            and matched_ok
            and cross_clears
            and panel.prospective_blind
            and panel.separate_confirmation
        )
        if horizon_pass:
            cleared_horizons.append(panel.horizon)

        horizon_results[panel.horizon] = {
            "horizon": panel.horizon,
            "controls_complete": controls_complete,
            "distinct_sensor_sources": distinct_sources,
            "norm_ok": norm_ok,
            "matched_ok": matched_ok,
            "diag_self_probes_healthy": diag_healthy,
            "cross_directions_clear": cross_clears,
            "prospective_blind": panel.prospective_blind,
            "separate_confirmation": panel.separate_confirmation,
            "horizon_cleared": horizon_pass,
            "slot_errors": slot_errors,
            "slots": slot_summaries,
            "compass_local_abstention": compass_check,
        }

    # Horizon cliff detection: H=1 clears while some H >= 2 fails (or vice versa)
    h1_cleared = 1 in cleared_horizons
    longer_horizons = [h for h in horizons if h >= 2]
    longer_failed = any(h not in cleared_horizons for h in longer_horizons)
    horizon_cliff_detected = h1_cleared and bool(longer_horizons) and longer_failed

    if not cleared_horizons:
        if any(not hr["controls_complete"] for hr in horizon_results.values()):
            verdict = "BLOCKED_INCOMPLETE_OR_SHARED_CONTROLS"
        elif any(not hr["norm_ok"] for hr in horizon_results.values()):
            verdict = "KILLED_UNNORMALIZED_OR_LEAKY_RECIPIENT"
        elif any(
            not (hr["prospective_blind"] and hr["separate_confirmation"])
            for hr in horizon_results.values()
        ):
            verdict = "WITHHELD_NOT_PROSPECTIVE_BLIND_CONFIRMED"
        else:
            verdict = "KILLED_PROSPECTIVE_STEERING_NULL"
    elif horizon_cliff_detected:
        verdict = "SURVIVED_1STEP_WITH_MULTISTEP_CLIFF"
    else:
        verdict = "SURVIVED_PROSPECTIVE_STEERING"

    max_cleared_h = max(cleared_horizons) if cleared_horizons else 0
    return {
        "schema": "pc_xarch_prospective_steering_report.v1",
        "scope": ordered_panels[0].scope,
        "verdict": verdict,
        "horizon_results": horizon_results,
        "horizon_cliff_detected": horizon_cliff_detected,
        "max_cleared_horizon": max_cleared_h,
        "shared_sensor_warnings": shared_sensor_warnings,
        "opportunity_gaps": opportunity_gaps,
        "confidence": {
            "cleared_horizons": cleared_horizons,
            "tested_horizons": horizons,
            "alpha_exact": f"{alpha.numerator}/{alpha.denominator}",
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


def run_steering_synthetic_selftest(
    *, platos_compass_module: Any | None = None
) -> dict[str, Any]:
    """Clean-room synthetic PASS & KILL self-test suite (zero real-model claim!)."""
    ledger = ExplorationBudgetLedger(
        scope="pdk_dark_07_synthetic_selftest",
        compute_cap=10,
        capability_question="Verify 4-direction train-only recipient norm & H=1 vs H=4 cliff gate.",
    )

    def _slot(
        direction: str,
        horizon: int,
        rec: str,
        src: str,
        norm: str,
        train_only: bool,
        aligned: tuple[int, ...],
        null: tuple[int, ...],
        hits: tuple[int, ...],
    ) -> DirectionSlotObservation:
        return DirectionSlotObservation(
            direction=direction,
            horizon=horizon,
            receipt_id=rec,
            sensor_source_id=src,
            norm_method=norm,
            train_only_norm_verified=train_only,
            matched_control_verified=True,
            split_margins_bp=aligned,
            null_baseline_bp=null,
            ville_hit_bits=hits,
        )

    # 1. Synthetic H=1 PASS + H=4 compositional cliff -> SURVIVED_1STEP_WITH_MULTISTEP_CLIFF
    hits_pass = (1,) * 16
    hits_cliff = (1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)
    p_h1 = SteeringHorizonPanel(
        scope="pdk_dark_07_synth",
        horizon=1,
        donor_model="SynthDonorA",
        recipient_model="SynthRecipB",
        prospective_blind=True,
        separate_confirmation=True,
        slots=(
            _slot("A->A", 1, "r1_aa", "s_aa", "rms_norm", True, (9200, 9100, 9300, 9150, 9250), (5000, 5100, 4950, 5050, 5000), hits_pass),
            _slot("B->B", 1, "r1_bb", "s_bb", "rms_norm", True, (9000, 8950, 9100, 9050, 8900), (5050, 4950, 5000, 5100, 5000), hits_pass),
            _slot("A->B", 1, "r1_ab", "s_ab", "rms_norm", True, (8400, 8350, 8500, 8450, 8300), (5100, 5000, 4900, 5050, 5000), hits_pass),
            _slot("B->A", 1, "r1_ba", "s_ba", "rms_norm", True, (8600, 8550, 8700, 8650, 8500), (5000, 5050, 4950, 5100, 5000), hits_pass),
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
            _slot("A->A", 4, "r4_aa", "s4_aa", "rms_norm", True, (8800, 8700, 8900, 8750, 8850), (5000, 5100, 4950, 5050, 5000), hits_pass),
            _slot("B->B", 4, "r4_bb", "s4_bb", "rms_norm", True, (8600, 8550, 8700, 8650, 8500), (5050, 4950, 5000, 5100, 5000), hits_pass),
            _slot("A->B", 4, "r4_ab", "s4_ab", "rms_norm", True, (3400, 3200, 3500, 3100, 3300), (5000, 5100, 4950, 5050, 5000), hits_cliff),
            _slot("B->A", 4, "r4_ba", "s4_ba", "rms_norm", True, (3600, 3500, 3400, 3300, 3500), (5000, 5050, 4950, 5100, 5000), hits_cliff),
        ),
    )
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

    # 2. KILL: raw unnormalized recipient MUST fail
    p_raw = SteeringHorizonPanel(
        scope="pdk_raw_kill",
        horizon=1,
        donor_model="SynthDonorA",
        recipient_model="SynthRecipB",
        prospective_blind=True,
        separate_confirmation=True,
        slots=(
            p_h1.slots[0],
            p_h1.slots[1],
            _slot("A->B", 1, "rraw_ab", "s_ab", "raw", False, (8400, 8350, 8500, 8450, 8300), (5100, 5000, 4900, 5050, 5000), hits_pass),
            p_h1.slots[3],
        ),
    )
    res_raw = evaluate_prospective_steering([p_raw])
    assert res_raw["verdict"] == "KILLED_UNNORMALIZED_OR_LEAKY_RECIPIENT"

    # 3. KILL: shared/duplicated sensor across A->B and B->A MUST block
    p_shared = SteeringHorizonPanel(
        scope="pdk_shared_sensor",
        horizon=1,
        donor_model="SynthDonorA",
        recipient_model="SynthRecipB",
        prospective_blind=True,
        separate_confirmation=True,
        slots=(
            p_h1.slots[0],
            p_h1.slots[1],
            _slot("A->B", 1, "rsh_ab", "DUP_SENSOR", "rms_norm", True, (8400, 8350, 8500, 8450, 8300), (5100, 5000, 4900, 5050, 5000), hits_pass),
            _slot("B->A", 1, "rsh_ba", "DUP_SENSOR", "rms_norm", True, (8600, 8550, 8700, 8650, 8500), (5000, 5050, 4950, 5100, 5000), hits_pass),
        ),
    )
    res_shared = evaluate_prospective_steering([p_shared])
    assert res_shared["verdict"] == "BLOCKED_INCOMPLETE_OR_SHARED_CONTROLS"
    assert len(res_shared["shared_sensor_warnings"]) == 1

    # 4. BLOCK: missing diagonal self-probe B->B flags single opportunity gap
    p_gap = SteeringHorizonPanel(
        scope="pdk_single_gap",
        horizon=1,
        donor_model="SynthDonorA",
        recipient_model="SynthRecipB",
        prospective_blind=True,
        separate_confirmation=True,
        slots=(p_h1.slots[0], p_h1.slots[2], p_h1.slots[3]),
    )
    res_gap = evaluate_prospective_steering([p_gap])
    assert res_gap["verdict"] == "BLOCKED_INCOMPLETE_OR_SHARED_CONTROLS"
    assert res_gap["opportunity_gaps"] == ["H=1:SINGLE_MISSING_DIRECTION:B->B"]

    # 5. Delayed reuse attribution without refunding spent compute
    assert ledger.record_later_use("synth_h1_h4", "dec-later-01", independently_verified=True) is True
    assert ledger.record_later_use("synth_h1_h4", "dec-later-02", independently_verified=False) is False
    assert ledger.spent == 3 and ledger.summary()["verified_later_uses"] == 1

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
