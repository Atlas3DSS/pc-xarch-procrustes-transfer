"""Offline S=0 audit of the sole surviving conditional Cantorian: PC-XARCH-PROCRUSTES-TRANSFER.

Independently recomputes every metric, corridor chart, carved void, caveat seam,
exact 1,000x donor-stratified fixed-point-free (FPF) derangement p-value,
target-LOCO, uncarved leave-source-out (LSO), training-only 15-subset LSO refit,
multi-step compositional unlock cliff, and Part B N_k* sample-size crossover
directly from the pinned public W10-11M-v2 6-architecture / 30-directed-pair JSON.

Separates confidence, corridor scarcity, and unlock/enablement potential explicitly
with zero immediate-payback / market-utility gate and live_activation=False.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import mean
from typing import Any

PKG_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PKG_ROOT / "data" / "w10_11m_v2_6arch_30pairs.json"
DATA_SHA256_EXPECTED = (
    "3048396a3e0f66a86e2fcf3246d53966d8d26fd7f141af67e1c996db044a47b2"
)


def sha256_file(path: Path) -> str:
    """Return lowercase SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strict_no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"DUPLICATE_JSON_KEY:{k}")
        out[k] = v
    return out


def load_w10_11m_v2_dataset(
    path: Path = DEFAULT_DATA_PATH,
    *,
    verify_sha256: bool = True,
) -> tuple[dict[str, Any], str]:
    """Load and SHA-256 verify the public W10-11M-v2 6-arch 30-pair dataset."""
    raw_sha = sha256_file(path)
    if verify_sha256 and raw_sha != DATA_SHA256_EXPECTED:
        raise ValueError(
            f"W10_11M_SHA_MISMATCH:{raw_sha}!={DATA_SHA256_EXPECTED}"
        )
    doc = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_strict_no_dup_pairs,
        parse_constant=lambda c: (_ for _ in ()).throw(
            ValueError(f"NONFINITE_JSON:{c}")
        ),
    )
    if doc.get("certifies_zero_unknowns") is not False:
        raise ValueError("DATASET_MUST_SET_CERTIFIES_ZERO_UNKNOWNS_FALSE")
    if len(doc.get("models", {})) != 6 or len(doc.get("part_a_pairs", {})) != 30:
        raise ValueError("EXPECTED_6_MODELS_AND_30_DIRECTED_PAIRS")
    return doc, raw_sha


def _sample_fpf_derangement(items: list[Any], rng: random.Random) -> list[Any]:
    """Uniform rejection sampler for a fixed-point-free permutation (derangement)."""
    n = len(items)
    if n < 2:
        raise ValueError("DERANGEMENT_REQUIRES_N_GE_2")
    idx = list(range(n))
    while True:
        rng.shuffle(idx)
        if all(idx[i] != i for i in range(n)):
            return [items[j] for j in idx]


def _pair_val_and_null(pair: dict[str, Any], metric_key: str) -> tuple[float, float]:
    val = float(pair["global_procrustes"][metric_key])
    if metric_key == "avoid_acc":
        null_v = max(
            float(pair["uniform_scaling_null"]["avoid_acc"]),
            float(pair["shuffled_wall_null_avoid"]),
        )
    elif metric_key == "carry_acc":
        null_v = max(
            float(pair["uniform_scaling_null"]["carry_acc"]),
            float(pair["zero_maze_neutral"]["carry_acc"]),
        )
    elif metric_key == "unlock_rate":
        null_v = max(
            float(pair["uniform_scaling_null"]["unlock_rate"]),
            float(pair["zero_maze_neutral"]["unlock_rate"]),
        )
    else:
        raise ValueError(f"UNSUPPORTED_METRIC_KEY:{metric_key}")
    return val, null_v


def audit_xarch_corridor(
    data_path: Path = DEFAULT_DATA_PATH,
    *,
    metric_key: str = "avoid_acc",
    n_perms: int = 1000,
    seed: int = 20261238,
    holm_family_count: int = 11,
) -> dict[str, Any]:
    """Recompute the full PC-XARCH-PROCRUSTES-TRANSFER corridor, voids, seams & F1/F2 stats."""
    if n_perms < 1000:
        raise ValueError("F1_REQUIRES_AT_LEAST_1000_FPF_DERANGEMENTS")
    if holm_family_count < 1:
        raise ValueError("HOLM_FAMILY_COUNT_MUST_BE_POSITIVE")

    w11, data_sha = load_w10_11m_v2_dataset(data_path)
    models = sorted(w11["models"].keys())
    pairs_sorted = sorted(w11["part_a_pairs"].items())

    by_dst: dict[str, list[tuple[str, float, float, float, float]]] = {
        m: [] for m in models
    }
    by_src: dict[str, list[tuple[str, float]]] = {m: [] for m in models}
    corridor_T: list[dict[str, Any]] = []
    void_F: list[dict[str, Any]] = []
    ties_U: list[str] = []

    unlock_gaps: list[float] = []
    avoid_vals: list[float] = []
    carry_vals: list[float] = []
    unlock_vals: list[float] = []

    for pname, pair in pairs_sorted:
        src, dst = pname.split("->")
        val, null_v = _pair_val_and_null(pair, metric_key)
        margin = val - null_v
        ville_mt = float(pair["global_procrustes"]["ville_mt"])
        by_dst[dst].append((src, val, null_v, margin, ville_mt))
        by_src[src].append((dst, margin))

        gp = pair["global_procrustes"]
        avoid_vals.append(float(gp["avoid_acc"]))
        carry_vals.append(float(gp["carry_acc"]))
        unlock_vals.append(float(gp["unlock_rate"]))
        unlock_gaps.append(float(gp["unlock_rate"]) - float(gp["carry_acc"]))

        rec = {
            "pair": pname,
            "source": src,
            "target": dst,
            "arch_pair": pair["arch_pair"],
            "metric": metric_key,
            "value": round(val, 6),
            "max_null": round(null_v, 6),
            "margin": round(margin, 6),
            "ville_mt": ville_mt,
        }
        if margin > 0.0:
            rec["belnap_state"] = "T"
            corridor_T.append(rec)
        elif margin < 0.0:
            rec["belnap_state"] = "F"
            void_F.append(rec)
        else:
            ties_U.append(pname)

    # Donor-stratified 1,000x FPF target-label derangement (including C(6,2)=15 void re-selection!)
    strata = [
        ([dst for dst, _ in by_src[src]], [m for _, m in by_src[src]])
        for src in models
    ]

    def _best_2target_void(
        st_rows: list[tuple[list[str], list[float]]],
    ) -> tuple[float, tuple[str, str]]:
        best_stat = -1e18
        best_pair: tuple[str, str] = (models[0], models[1])
        for vp in combinations(models, 2):
            vs = set(vp)
            in_c = [
                m
                for ds, ms in st_rows
                for d, m in zip(ds, ms)
                if d not in vs
            ]
            in_v = [
                m
                for ds, ms in st_rows
                for d, m in zip(ds, ms)
                if d in vs
            ]
            stat = mean(in_c) - mean(in_v)
            if stat > best_stat:
                best_stat = stat
                best_pair = vp
        return best_stat, best_pair

    obs_stat, obs_void_targets = _best_2target_void(strata)
    rng = random.Random(seed)
    n_ge = 0
    for _ in range(n_perms):
        perm_strata = [
            (_sample_fpf_derangement(ds, rng), ms) for ds, ms in strata
        ]
        p_stat, _ = _best_2target_void(perm_strata)
        if p_stat >= obs_stat - 1e-12:
            n_ge += 1

    p_raw = Fraction(n_ge + 1, n_perms + 1)
    p_holm_conservative = min(Fraction(1, 1), p_raw * holm_family_count)

    # F2 LOCO modes:
    # (a) Primary target-model LOCO (held-out target passes iff all 5 donor margins > 0)
    target_loco_pass = sum(
        1 for dst in models if all(m > 0.0 for _, _, _, m, _ in by_dst[dst])
    )
    # (b) Uncarved leave-source-out (held-out source passes iff all 5 outgoing margins > 0)
    lso_uncarved_pass = sum(
        1 for src in models if all(m > 0.0 for _, m in by_src[src])
    )
    # (c) Genuine training-only 15-subset refit leave-source-out (select 2 void targets strictly on 5 training sources)
    lso_refit_pass = 0
    lso_refit_selected: dict[str, list[str]] = {}
    for held_src in models:
        tr_strata = [
            ([dst for dst, _ in by_src[s]], [m for _, m in by_src[s]])
            for s in models
            if s != held_src
        ]
        _, tr_void = _best_2target_void(tr_strata)
        vs = set(tr_void)
        lso_refit_selected[held_src] = list(tr_void)
        held_corridor_margins = [m for d, m in by_src[held_src] if d not in vs]
        if held_corridor_margins and all(m > 0.0 for m in held_corridor_margins):
            lso_refit_pass += 1

    # Donor-vs-recipient asymmetry summary per target model
    per_target_summary = {}
    for dst in models:
        rows = by_dst[dst]
        per_target_summary[dst] = {
            "arch_kind": w11["models"][dst]["arch_kind"],
            "hidden_dim": w11["models"][dst]["hidden_dim"],
            "toggle_off_diff": w11["models"][dst]["toggle_off_diff"],
            "positive_vs_null_count": sum(1 for _, _, _, m, _ in rows if m > 0.0),
            "ties_count": sum(1 for _, _, _, m, _ in rows if m == 0.0),
            "ville_ge_20_count": sum(1 for _, _, _, _, vm in rows if vm >= 20.0),
            "mean_margin": round(mean(m for _, _, _, m, _ in rows), 6),
            "donor_into_qwen_mean_avoid": round(
                mean(
                    float(
                        w11["part_a_pairs"][f"{dst}->{q}"]["global_procrustes"][
                            "avoid_acc"
                        ]
                    )
                    for q in models
                    if q.startswith("Qwen") and q != dst
                ),
                4,
            ),
        }

    # Exact 8 cross-regime reversal pairs ({Llama, BGE} <-> 4 Qwen targets)
    qwens = [m for m in models if m.startswith("Qwen")]
    non_qwens = [m for m in models if not m.startswith("Qwen")]
    cross_reversals = []
    for nq in non_qwens:
        for q in qwens:
            fwd = float(w11["part_a_pairs"][f"{nq}->{q}"]["global_procrustes"]["avoid_acc"])
            rev = float(w11["part_a_pairs"][f"{q}->{nq}"]["global_procrustes"]["avoid_acc"])
            cross_reversals.append(
                {
                    "forward_pair": f"{nq}->{q}",
                    "reverse_pair": f"{q}->{nq}",
                    "forward_avoid": fwd,
                    "reverse_avoid": rev,
                    "asymmetry_fwd_minus_rev": round(fwd - rev, 6),
                    "fwd_minus_sym_midpoint": round(fwd - 0.5 * (fwd + rev), 6),
                }
            )

    # Part B N_k* crossover curve
    part_b_curve = {}
    for n_str in ("30", "60", "120", "200", "300"):
        g_vals = []
        lbest_vals = []
        for pb in w11["part_b_by_pair"].values():
            e = pb[n_str]
            g_vals.append(float(e["global"]))
            lbest_vals.append(
                max(float(e["local_k12"]), float(e["local_k20"]), float(e["local_k32"]))
            )
        part_b_curve[n_str] = {
            "global_mean": round(mean(g_vals), 4),
            "local_best_mean": round(mean(lbest_vals), 4),
            "global_minus_local_best": round(mean(g_vals) - mean(lbest_vals), 4),
            "pairs_global_ge_local_best": sum(
                1 for g, lb in zip(g_vals, lbest_vals) if g >= lb
            ),
        }

    qwen_target_rows = [
        r for dst in qwens for r in by_dst[dst]
    ]
    nonq_target_rows = [
        r for dst in non_qwens for r in by_dst[dst]
    ]

    return {
        "schema": "pc_xarch_procrustes_corridor_audit.v1",
        "key_id": "PC-XARCH-PROCRUSTES-TRANSFER",
        "prior_status": "S=0_DEFAULT_CRAP",
        "universal_claim": False,
        "certifies_zero_unknowns": False,
        "live_activation": False,
        "disabled_by_default": True,
        "retrospective_replay": True,
        "prospective_blind_confirmation": False,
        "dataset_sha256": data_sha,
        "metric_key": metric_key,
        "corridor_counts": {
            "total_directed_pairs": 30,
            "corridor_T": len(corridor_T),
            "void_F": len(void_F),
            "ties_U": len(ties_U),
            "ties_U_pairs": ties_U,
            "qwen_targets_positive": sum(1 for _, _, _, m, _ in qwen_target_rows if m > 0.0),
            "qwen_targets_total": len(qwen_target_rows),
            "qwen_targets_ville_ge_20": sum(1 for _, _, _, _, vm in qwen_target_rows if vm >= 20.0),
            "non_qwen_targets_ville_ge_20": sum(1 for _, _, _, _, vm in nonq_target_rows if vm >= 20.0),
            "non_qwen_targets_total": len(nonq_target_rows),
        },
        # Explicit 3-axis separation (confidence vs scarcity vs unlock potential; NO immediate payback gate)
        "three_axis_assessment": {
            "confidence": {
                "f1_mechanism": "donor_stratified_6x5_target_label_fpf_derangement_incl_C6_2_selection",
                "n_perms": n_perms,
                "n_ge": n_ge,
                "observed_corridor_minus_void_stat": round(obs_stat, 6),
                "selected_void_targets": list(obs_void_targets),
                "p_raw_exact": f"{p_raw.numerator}/{p_raw.denominator}",
                "p_holm_11family_exact": f"{p_holm_conservative.numerator}/{p_holm_conservative.denominator}",
                "f2_target_loco": f"{target_loco_pass}/6",
                "f2_lso_uncarved": f"{lso_uncarved_pass}/6",
                "f2_lso_15subset_train_only_refit": f"{lso_refit_pass}/6",
                "lso_refit_selected_voids": lso_refit_selected,
                "evidence_tier": "RETROSPECTIVE_CONDITIONAL_CORRIDOR",
            },
            "scarcity": {
                "surviving_cantorian_families_in_v1_0_7": "1/11",
                "surviving_target_models_unnormalized": f"{target_loco_pass}/6",
                "carved_recipient_void_fraction": "2/6",
                "compositional_unlock_cliff_fraction": f"{sum(1 for g in unlock_gaps if g < 0.0)}/30",
            },
            "unlock_potential": {
                "capability_question": (
                    "Can train-only recipient normalization + matched diagonal self-probes "
                    "(A->A, B->B, A->B, B->A) unlock training-free cross-family linear steering "
                    "into previously obstructed recipients (Llama-3-3B, BGE-Small-v1.5), and where "
                    "does horizon H break linear transport?"
                ),
                "previously_infeasible_contrast": (
                    "Zero-word cross-paradigm state transfer across dense causal, hybrid GDN, "
                    "multimodal VL, and bidirectional encoder architectures without fine-tuning."
                ),
                "market_payback_gate_applied": False,
                "prospective_candidate_id": "PDK-DARK-07",
                "prospective_status": "UNVERIFIED_U_AWAITING_BLIND_GYM_RUN",
            },
        },
        "caveat_seams_B": {
            "seam_1_recipient_asymmetry": {
                "obstructed_recipients": non_qwens,
                "per_target": per_target_summary,
                "cross_regime_8pair_mean_asymmetry": round(
                    mean(r["asymmetry_fwd_minus_rev"] for r in cross_reversals), 6
                ),
                "cross_regime_8pair_mean_vs_sym_mid": round(
                    mean(r["fwd_minus_sym_midpoint"] for r in cross_reversals), 6
                ),
                "cross_regime_pairs": cross_reversals,
            },
            "seam_2_multistep_unlock_cliff": {
                "pairs_carry_gt_unlock": sum(1 for g in unlock_gaps if g < 0.0),
                "total_pairs": 30,
                "mean_avoid_acc": round(mean(avoid_vals), 4),
                "mean_carry_acc": round(mean(carry_vals), 4),
                "mean_unlock_rate": round(mean(unlock_vals), 4),
                "mean_unlock_minus_carry": round(mean(unlock_gaps), 4),
            },
            "seam_3_part_b_anchor_budget_crossover": part_b_curve,
        },
        "corridor_T": corridor_T,
        "void_F": void_F,
    }
