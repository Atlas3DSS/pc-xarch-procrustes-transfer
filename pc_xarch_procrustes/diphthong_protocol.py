"""Prospective Gym-ready falsifier for Dynamic / Diphthong Signal Discovery (M >= 16, 4 comparators).

Addresses the exact failure modes that yielded 0/6 retrospective diphthong survivors:
  1. Small M (< 16) or too few independent sensor clusters (< 16 distinct clusters) —
     enforces cluster-intact paired non-identity sign-flip randomization (never pools
     2M unpaired observations across units or ignores sensor clusters!).
  2. Missing anchor_1 / anchor_2 comparators or unmatched compute budgets.
  3. Catastrophic per-unit reversals hidden by a high cohort mean — enforces an explicit
     preregistered worst-unit floor (default min_unit_floor_bp=0) on ALL 4 comparators!
  4. Duplicated/shared sensors or undetected single-comparator opportunity gaps.
  5. Conflating confidence, scarcity, and unlock potential with premature market payback.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import random
from statistics import mean
from typing import Any

from .compass_bridge import compass_3pt_diphthong_decomposition
from .prospective_steering import ExplorationBudgetLedger

REQUIRED_COMPARATORS = (
    "vs_anchor_1_alone",
    "vs_anchor_2_alone",
    "vs_static_midpoint",
    "vs_reversal",
)
MIN_INDEPENDENT_SENSOR_CLUSTERS = 16


@dataclass(frozen=True)
class DiphthongTrial:
    """One independent unit observation for a directed diphthong anchor_1 -> anchor_2."""

    unit_id: str
    receipt_id: str
    sensor_source_id: str
    budget_unit: str
    budget_forward: int
    budget_anchor_1: int
    budget_anchor_2: int
    budget_midpoint: int
    budget_reversal: int
    score_forward_bp: int
    score_anchor_1_bp: int | None
    score_anchor_2_bp: int | None
    score_midpoint_bp: int | None
    score_reversal_bp: int | None

    def __post_init__(self) -> None:
        if type(self.unit_id) is not str or not self.unit_id.strip():
            raise ValueError("UNIT_ID_REQUIRED")
        if type(self.receipt_id) is not str or not self.receipt_id.strip():
            raise ValueError("RECEIPT_ID_REQUIRED")
        if type(self.sensor_source_id) is not str or not self.sensor_source_id.strip():
            raise ValueError("SENSOR_SOURCE_ID_REQUIRED")
        if type(self.budget_unit) is not str or not self.budget_unit.strip():
            raise ValueError("BUDGET_UNIT_REQUIRED")
        for b in (
            self.budget_forward,
            self.budget_anchor_1,
            self.budget_anchor_2,
            self.budget_midpoint,
            self.budget_reversal,
        ):
            if type(b) is not int or b <= 0:
                raise ValueError("POSITIVE_INT_BUDGET_REQUIRED")
        if type(self.score_forward_bp) is not int or not -10000 <= self.score_forward_bp <= 10000:
            raise ValueError(f"SCORE_FORWARD_INT_BASIS_PTS_REQUIRED:{self.score_forward_bp}")
        for s in (
            self.score_anchor_1_bp,
            self.score_anchor_2_bp,
            self.score_midpoint_bp,
            self.score_reversal_bp,
        ):
            if s is not None and (type(s) is not int or not -10000 <= s <= 10000):
                raise ValueError(f"SCORE_OUT_OF_BASIS_PTS_DOMAIN:{s}")


@dataclass(frozen=True)
class DiphthongEvaluationReport:
    """Structured prospective diphthong verdict with 3-axis separation."""

    scope: str
    verdict: str
    n_units: int
    comparator_results: dict[str, Any]
    compass_3pt_diagnostic: dict[str, Any] | None
    live_activation: bool = False


def _paired_cluster_sign_flip_p(
    cluster_deltas: list[float],
    *,
    n_perms: int = 1000,
    seed: int = 20261231,
) -> tuple[Fraction, int]:
    """Cluster-intact paired non-identity sign-flip randomization over K >= 16 independent clusters.

    Preserves exact pairing (forward_i - comparator_i), collapses observations within
    each sensor_source_id cluster, and draws n_perms Monte Carlo assignments with
    replacement from the 2^K - 1 non-identity cluster sign-flip space (space size
    >= 65,535 for K >= 16).
    """
    k = len(cluster_deltas)
    if k < MIN_INDEPENDENT_SENSOR_CLUSTERS:
        raise ValueError(f"DIPHTHONG_REQUIRES_AT_LEAST_{MIN_INDEPENDENT_SENSOR_CLUSTERS}_CLUSTERS:{k}")
    obs = mean(cluster_deltas)
    rng = random.Random(seed)
    n_ge = 0
    for _ in range(n_perms):
        while True:
            signs = [1 if rng.getrandbits(1) else -1 for _ in range(k)]
            if any(s == -1 for s in signs):
                break
        stat = mean(s * d for s, d in zip(signs, cluster_deltas))
        if stat >= obs - 1e-12:
            n_ge += 1
    return Fraction(n_ge + 1, n_perms + 1), n_ge


def evaluate_prospective_diphthong(
    scope: str,
    trials: list[DiphthongTrial],
    *,
    prospective_blind: bool,
    separate_confirmation: bool,
    min_margin_bp: int = 100,
    min_unit_floor_bp: int = 0,
    alpha: Fraction = Fraction(1, 20),
    n_perms: int = 1000,
    seed: int = 20261231,
    budget_ledger: ExplorationBudgetLedger | None = None,
    attempt_id: str | None = None,
    attempt_cost: int = 1,
    platos_compass_module: Any | None = None,
) -> dict[str, Any]:
    """Evaluate a prospective directed diphthong across M >= 16 independent clusters & 4 comparators."""
    if type(scope) is not str or not scope.strip():
        raise ValueError("SCOPE_REQUIRED")
    if not isinstance(trials, list) or any(not isinstance(t, DiphthongTrial) for t in trials):
        raise ValueError("TRIALS_MUST_BE_LIST_OF_DIPHTHONG_TRIAL")
    if type(prospective_blind) is not bool or type(separate_confirmation) is not bool:
        raise ValueError("LITERAL_BOOL_CONFIRMATION_FLAGS_REQUIRED")
    if type(min_margin_bp) is not int or min_margin_bp < 0:
        raise ValueError("NONNEGATIVE_INT_MIN_MARGIN_BP_REQUIRED")
    if type(min_unit_floor_bp) is not int or not -10000 <= min_unit_floor_bp <= 10000:
        raise ValueError("INT_MIN_UNIT_FLOOR_BP_REQUIRED")
    if not isinstance(alpha, Fraction) or not (Fraction(0, 1) < alpha < Fraction(1, 1)):
        raise ValueError("ALPHA_MUST_BE_FRACTION_IN_OPEN_0_1")
    if type(n_perms) is not int or n_perms < 1000:
        raise ValueError("N_PERMS_MUST_BE_AT_LEAST_1000")
    if type(seed) is not int:
        raise ValueError("INT_SEED_REQUIRED")
    if type(attempt_cost) is not int or attempt_cost <= 0:
        raise ValueError("POSITIVE_INT_ATTEMPT_COST_REQUIRED")

    aid = attempt_id or f"diph-{scope}"
    if budget_ledger is not None:
        if not budget_ledger.reserve(scope, aid, attempt_cost, authorized=True):
            raise ValueError(f"EXPLORATION_BUDGET_REJECTED:{scope}:{aid}")

    unit_ids = [t.unit_id for t in trials]
    receipt_ids = [t.receipt_id for t in trials]
    sensor_ids = [t.sensor_source_id for t in trials]
    if len(set(unit_ids)) != len(unit_ids):
        raise ValueError("DUPLICATE_UNIT_ID_IN_DIPHTHONG_TRIALS")
    if len(set(receipt_ids)) != len(receipt_ids):
        raise ValueError("DUPLICATE_RECEIPT_ID_IN_DIPHTHONG_TRIALS")

    distinct_sensors = len(set(sensor_ids))
    shared_sensor_warning = (
        f"SHARED_OR_INSUFFICIENT_INDEPENDENT_SENSORS:{distinct_sensors}<{MIN_INDEPENDENT_SENSOR_CLUSTERS}"
        if trials and distinct_sensors < MIN_INDEPENDENT_SENSOR_CLUSTERS
        else None
    )

    budget_units = {t.budget_unit for t in trials}
    budget_mismatches = [
        t.unit_id
        for t in trials
        if len(
            {
                t.budget_forward,
                t.budget_anchor_1,
                t.budget_anchor_2,
                t.budget_midpoint,
                t.budget_reversal,
            }
        )
        != 1
    ]
    equal_budget_ok = (len(budget_units) == 1) and (len(budget_mismatches) == 0)

    comp_extractors = {
        "vs_anchor_1_alone": lambda t: t.score_anchor_1_bp,
        "vs_anchor_2_alone": lambda t: t.score_anchor_2_bp,
        "vs_static_midpoint": lambda t: t.score_midpoint_bp,
        "vs_reversal": lambda t: t.score_reversal_bp,
    }
    missing_comps = [
        cname
        for cname, fn in comp_extractors.items()
        if any(fn(t) is None for t in trials)
    ]
    single_gap = missing_comps[0] if len(missing_comps) == 1 else None

    m = len(trials)
    comp_results: dict[str, Any] = {}
    all_4_pass = False
    max_holm_p: Fraction | None = None

    if m >= 16 and not missing_comps and equal_budget_ok and shared_sensor_warning is None:
        raw_ps: list[tuple[str, Fraction, int, float, int]] = []
        for idx, cname in enumerate(REQUIRED_COMPARATORS):
            by_cluster: dict[str, list[int]] = {}
            unit_deltas: list[int] = []
            for t in trials:
                c_val = int(comp_extractors[cname](t))  # type: ignore[arg-type]
                d = t.score_forward_bp - c_val
                unit_deltas.append(d)
                by_cluster.setdefault(t.sensor_source_id, []).append(d)
            cluster_means = [mean(vs) for _, vs in sorted(by_cluster.items())]
            p_raw, n_ge = _paired_cluster_sign_flip_p(
                cluster_means, n_perms=n_perms, seed=seed + idx
            )
            raw_ps.append((cname, p_raw, n_ge, mean(cluster_means), min(unit_deltas)))

        ranked = sorted(enumerate(raw_ps), key=lambda kv: kv[1][1])
        holm_adj: dict[str, Fraction] = {}
        running = Fraction(0, 1)
        for rank_idx, (_, (cname, p_raw, _, _, _)) in enumerate(ranked):
            cand = min(Fraction(1, 1), p_raw * (4 - rank_idx))
            running = max(running, cand)
            holm_adj[cname] = running

        passes = []
        for cname, p_raw, n_ge, m_delta, worst_delta in raw_ps:
            hp = holm_adj[cname]
            floor_ok = worst_delta >= min_unit_floor_bp
            passed = (m_delta > min_margin_bp) and floor_ok and (hp <= alpha)
            passes.append(passed)
            comp_results[cname] = {
                "status": "PASS" if passed else "FAIL",
                "mean_cluster_delta_bp": round(m_delta, 2),
                "worst_unit_delta_bp": worst_delta,
                "min_unit_floor_bp": min_unit_floor_bp,
                "floor_cleared": floor_ok,
                "paired_cluster_p_raw": f"{p_raw.numerator}/{p_raw.denominator}",
                "paired_cluster_p_holm": f"{hp.numerator}/{hp.denominator}",
                "paired_cluster_n_ge": n_ge,
            }
        all_4_pass = all(passes)
        max_holm_p = max(holm_adj.values())
    else:
        for cname in REQUIRED_COMPARATORS:
            comp_results[cname] = {
                "status": "MISSING" if cname in missing_comps else "NOT_RUN_BLOCKED"
            }

    compass_diag = None
    if trials and all(
        t.score_anchor_1_bp is not None and t.score_anchor_2_bp is not None
        for t in trials
    ):
        a1_vals = [int(t.score_anchor_1_bp) for t in trials]  # type: ignore[arg-type]
        a2_vals = [int(t.score_anchor_2_bp) for t in trials]  # type: ignore[arg-type]
        mid_iv: tuple[int, int] | None = None
        if all(t.score_midpoint_bp is not None for t in trials):
            m_vals = [int(t.score_midpoint_bp) for t in trials]  # type: ignore[arg-type]
            mid_iv = (min(m_vals), max(m_vals))
        compass_diag = compass_3pt_diphthong_decomposition(
            scope=f"diph_{scope}",
            anchor_1_bp=(min(a1_vals), max(a1_vals)),
            anchor_2_bp=(min(a2_vals), max(a2_vals)),
            midpoint_bp=mid_iv,
            curvature_bound=None,
            bound_receipt=None,
            margin_bp=min_margin_bp,
            platos_compass_module=platos_compass_module,
        )

    if m < 16:
        verdict = "UNDERPOWERED_M_LT_16"
    elif not equal_budget_ok:
        verdict = "KILLED_BUDGET_MISMATCH"
    elif shared_sensor_warning is not None:
        verdict = "BLOCKED_SHARED_OR_DUPLICATED_SENSOR"
    elif missing_comps:
        verdict = "BLOCKED_MISSING_COMPARATOR"
    elif not all_4_pass:
        verdict = "KILLED_BY_COMPARATOR"
    elif not (prospective_blind and separate_confirmation):
        verdict = "WITHHELD_NOT_PROSPECTIVE_BLIND_CONFIRMED"
    else:
        verdict = "SURVIVED_PROSPECTIVE_DIPHTHONG"

    if budget_ledger is not None:
        budget_ledger.record_outcome(
            scope, aid, verdict, is_negative=(verdict != "SURVIVED_PROSPECTIVE_DIPHTHONG")
        )

    return {
        "schema": "pc_xarch_prospective_diphthong_report.v1",
        "scope": scope,
        "verdict": verdict,
        "n_units": m,
        "distinct_sensor_sources": distinct_sensors,
        "equal_budget_verified": equal_budget_ok,
        "budget_mismatch_units": budget_mismatches,
        "shared_sensor_warning": shared_sensor_warning,
        "missing_comparators": missing_comps,
        "single_opportunity_gap": single_gap,
        "min_unit_floor_bp": min_unit_floor_bp,
        "comparator_results": comp_results,
        "compass_3pt_diagnostic": compass_diag,
        "confidence": {
            "exchangeability_model": "PAIRED_CLUSTER_INTACT_SIGN_FLIP_NONIDENTITY",
            "n_units": m,
            "n_independent_clusters": distinct_sensors,
            "n_perms": n_perms,
            "alpha_exact": f"{alpha.numerator}/{alpha.denominator}",
            "max_holm_p_exact": (
                f"{max_holm_p.numerator}/{max_holm_p.denominator}"
                if max_holm_p is not None
                else None
            ),
            "prospective_blind": prospective_blind,
            "separate_confirmation": separate_confirmation,
        },
        "scarcity": {
            "retrospective_v1_0_7_survivors": "0/6",
            "comparators_cleared": sum(
                1 for v in comp_results.values() if v.get("status") == "PASS"
            ),
            "comparators_required": 4,
        },
        "unlock_potential": {
            "capability_question": (
                "Does an irreducible directed 2-anchor trajectory (anchor_1 -> anchor_2) "
                "expose contrast destroyed by single-endpoint, static-midpoint, and reversed probes "
                "at equal compute budget with zero unit reversals below min_unit_floor_bp?"
            ),
            "market_payback_gate_applied": False,
            "exploration_ledger": (
                budget_ledger.summary() if budget_ledger is not None else None
            ),
        },
        "live_activation": False,
        "certifies_zero_unknowns": False,
    }


def build_synthetic_diphthong_cohort(
    n: int = 16,
    *,
    fwd: int = 8600,
    a1: int = 5200,
    a2: int = 5300,
    mid: int | None = 5100,
    rev: int | None = 4900,
    budget_rev: int = 100,
    n_distinct_sensors: int | None = None,
    unit0_reversal_override: int | None = None,
) -> list[DiphthongTrial]:
    """Build deterministic clean-room synthetic diphthong trials (independent clusters by default)."""
    k_sens = n if n_distinct_sensors is None else n_distinct_sensors
    out = []
    for i in range(n):
        jitter = (i % 5) * 40 - 80
        rev_val = None if rev is None else rev + jitter
        if i == 0 and unit0_reversal_override is not None:
            rev_val = unit0_reversal_override
        out.append(
            DiphthongTrial(
                unit_id=f"u{i:02d}",
                receipt_id=f"rec_{i:02d}",
                sensor_source_id=f"sensor_{i % k_sens:02d}",
                budget_unit="eval_flops_unit",
                budget_forward=100,
                budget_anchor_1=100,
                budget_anchor_2=100,
                budget_midpoint=100,
                budget_reversal=budget_rev,
                score_forward_bp=fwd + jitter,
                score_anchor_1_bp=a1 + jitter,
                score_anchor_2_bp=a2 + jitter,
                score_midpoint_bp=None if mid is None else mid + jitter,
                score_reversal_bp=rev_val,
            )
        )
    return out


def run_diphthong_synthetic_selftest(
    *, platos_compass_module: Any | None = None
) -> dict[str, Any]:
    """Clean-room synthetic PASS & KILL self-test suite (zero real-model claim!)."""
    ledger = ExplorationBudgetLedger(
        scope="synth_glide_m16",
        compute_cap=10,
        capability_question="Verify M>=16 independent-cluster equal-budget 4-comparator diphthong gate.",
    )

    # 1. Synthetic PASS at M=16 independent clusters, equal budget, zero reversals below floor
    res_pass = evaluate_prospective_diphthong(
        "synth_glide_m16",
        build_synthetic_diphthong_cohort(16),
        prospective_blind=True,
        separate_confirmation=True,
        budget_ledger=ledger,
        attempt_id="diph_pass_16",
        attempt_cost=2,
        platos_compass_module=platos_compass_module,
    )
    assert res_pass["verdict"] == "SURVIVED_PROSPECTIVE_DIPHTHONG"

    # 2. UNDERPOWERED M=8
    res_m8 = evaluate_prospective_diphthong(
        "synth_m8", build_synthetic_diphthong_cohort(8), prospective_blind=True, separate_confirmation=True
    )
    assert res_m8["verdict"] == "UNDERPOWERED_M_LT_16"

    # 3. KILLED budget mismatch
    res_bud = evaluate_prospective_diphthong(
        "synth_bud",
        build_synthetic_diphthong_cohort(16, budget_rev=250),
        prospective_blind=True,
        separate_confirmation=True,
    )
    assert res_bud["verdict"] == "KILLED_BUDGET_MISMATCH"

    # 4. KILLED single-unit catastrophic reversal (-1100 bp) despite high mean (+3400 bp)!
    res_floor = evaluate_prospective_diphthong(
        "synth_glide_m16",
        build_synthetic_diphthong_cohort(16, unit0_reversal_override=9620),  # fwd[0]=8520 - 9620 = -1100 bp!
        prospective_blind=True,
        separate_confirmation=True,
        budget_ledger=ledger,
        attempt_id="diph_floor_kill",
        attempt_cost=1,
    )
    assert res_floor["verdict"] == "KILLED_BY_COMPARATOR"
    assert res_floor["comparator_results"]["vs_reversal"]["floor_cleared"] is False
    assert res_floor["comparator_results"]["vs_reversal"]["worst_unit_delta_bp"] == -1100
    assert ledger.summary()["negative_outcomes_retained"] == 1

    # 5. BLOCKED single missing comparator (midpoint) -> single opportunity gap + Compass missing_center
    res_gap = evaluate_prospective_diphthong(
        "synth_missing_mid",
        build_synthetic_diphthong_cohort(16, mid=None),
        prospective_blind=True,
        separate_confirmation=True,
        platos_compass_module=platos_compass_module,
    )
    assert res_gap["verdict"] == "BLOCKED_MISSING_COMPARATOR"
    assert res_gap["single_opportunity_gap"] == "vs_static_midpoint"
    assert res_gap["compass_3pt_diagnostic"]["compass_output"]["reason"] == "missing_center"

    # 6. BLOCKED insufficient independent sensor clusters (4 clusters < 16 required!)
    res_sensor = evaluate_prospective_diphthong(
        "synth_4_sensors",
        build_synthetic_diphthong_cohort(16, n_distinct_sensors=4),
        prospective_blind=True,
        separate_confirmation=True,
    )
    assert res_sensor["verdict"] == "BLOCKED_SHARED_OR_DUPLICATED_SENSOR"

    return {
        "mode": "SYNTHETIC_FIXTURE_ONLY",
        "prospective_blind_confirmation": False,
        "live_activation": False,
        "checks_passed": 6,
        "pass_verdict": res_pass["verdict"],
        "m8_verdict": res_m8["verdict"],
        "budget_kill_verdict": res_bud["verdict"],
        "floor_reversal_kill_verdict": res_floor["verdict"],
        "single_gap_verdict": res_gap["verdict"],
        "shared_sensor_verdict": res_sensor["verdict"],
        "ledger": ledger.summary(),
    }
