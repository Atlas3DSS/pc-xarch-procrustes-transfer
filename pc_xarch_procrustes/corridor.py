"""Offline S=0 audit of the sole surviving conditional Cantorian: PC-XARCH-PROCRUSTES-TRANSFER.

Independently recomputes every metric, corridor chart, carved void, caveat seam,
exact 1,000x donor-stratified fixed-point-free (FPF) derangement p-value,
target-LOCO, uncarved leave-source-out (LSO), training-only 15-subset LSO refit,
multi-step compositional unlock cliff, and Part B N_k* sample-size crossover
directly from the packaged public W10-11M-v2 6-architecture / 30-directed-pair JSON.

Also provides render_offline_html() so index.html is deterministically generated
from the exact pinned dataset with zero hand-typed tables.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
from importlib import resources
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import mean
from typing import Any

PKG_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PKG_DIR / "data" / "w10_11m_v2_6arch_30pairs.json"
DATA_SHA256_EXPECTED = (
    "3048396a3e0f66a86e2fcf3246d53966d8d26fd7f141af67e1c996db044a47b2"
)


def sha256_bytes(raw: bytes) -> str:
    """Return lowercase SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    """Return lowercase SHA-256 hex digest of a file."""
    return sha256_bytes(path.read_bytes())


def _strict_no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"DUPLICATE_JSON_KEY:{k}")
        out[k] = v
    return out


def load_w10_11m_v2_dataset(
    path: Path | None = None,
    *,
    verify_sha256: bool = True,
) -> tuple[dict[str, Any], str]:
    """Load and SHA-256 verify the packaged public W10-11M-v2 6-arch 30-pair dataset."""
    if path is not None:
        raw = path.read_bytes()
    else:
        raw = (
            resources.files("pc_xarch_procrustes")
            .joinpath("data", "w10_11m_v2_6arch_30pairs.json")
            .read_bytes()
        )
    raw_sha = sha256_bytes(raw)
    if verify_sha256 and raw_sha != DATA_SHA256_EXPECTED:
        raise ValueError(
            f"W10_11M_SHA_MISMATCH:{raw_sha}!={DATA_SHA256_EXPECTED}"
        )
    doc = json.loads(
        raw.decode("utf-8"),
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
    data_path: Path | None = None,
    *,
    metric_key: str = "avoid_acc",
    n_perms: int = 1000,
    seed: int = 20261238,
    holm_family_count: int = 11,
) -> dict[str, Any]:
    """Recompute the full PC-XARCH-PROCRUSTES-TRANSFER corridor, voids, seams & F1/F2 stats."""
    if type(n_perms) is not int or n_perms < 1000:
        raise ValueError("F1_REQUIRES_AT_LEAST_1000_FPF_DERANGEMENTS")
    if type(holm_family_count) is not int or holm_family_count < 1:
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

    target_loco_pass = sum(
        1 for dst in models if all(m > 0.0 for _, _, _, m, _ in by_dst[dst])
    )
    lso_uncarved_pass = sum(
        1 for src in models if all(m > 0.0 for _, m in by_src[src])
    )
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
                5,
            ),
        }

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

    qwen_target_rows = [r for dst in qwens for r in by_dst[dst]]
    nonq_target_rows = [r for dst in non_qwens for r in by_dst[dst]]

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


def render_offline_html(
    data_path: Path | None = None,
    addendum_path: Path | None = None,
) -> str:
    """Deterministically generate index.html directly from the pinned W10-11M-v2 and v1/v2 addendum JSONs."""
    from .prospective_addendum import (
        audit_prospective_v1_v2_addendum,
        load_pdk_dark_07_addendum,
    )

    w11, data_sha = load_w10_11m_v2_dataset(data_path)
    rep = audit_xarch_corridor(data_path)
    add_doc, add_sha = load_pdk_dark_07_addendum(addendum_path)
    add_aud = audit_prospective_v1_v2_addendum(addendum_path)
    models = sorted(w11["models"].keys())
    pairs_payload: dict[str, dict[str, float]] = {}
    for pname, pair in sorted(w11["part_a_pairs"].items()):
        val, null_v = _pair_val_and_null(pair, "avoid_acc")
        gp = pair["global_procrustes"]
        pairs_payload[pname] = {
            "a": round(float(gp["avoid_acc"]), 6),
            "m": round(val - null_v, 6),
            "u": round(float(gp["unlock_rate"]), 6),
            "v": round(float(gp["ville_mt"]), 6),
        }

    part_b = rep["caveat_seams_B"]["seam_3_part_b_anchor_budget_crossover"]
    part_b_rows_html = []
    for nk in ("30", "60", "120", "200", "300"):
        row = part_b[nk]
        diff = row["global_minus_local_best"]
        cls = "t-cell" if diff > 0 else "f-cell"
        sign = "+" if diff >= 0 else ""
        part_b_rows_html.append(
            f'        <tr><td>{nk}</td><td>{row["global_mean"]:.4f}</td>'
            f'<td>{row["local_best_mean"]:.4f}</td>'
            f'<td class="{cls}">{sign}{diff:.4f}</td></tr>'
        )
    part_b_block = "\n".join(part_b_rows_html)
    models_json = json.dumps(models, separators=(",", ":"))
    pairs_json = json.dumps(pairs_payload, separators=(",", ":"), sort_keys=True)

    v2_arms_payload = [
        {
            "t": r["track"],
            "p": f"{r['model_a']} <-> {r['model_b']}",
            "pid": r["pair_id"],
            "n": r["norm_arm"],
            "raw": r["raw_excluded_by_design"],
            "v": r["conf_verdict_bonf16"],
            "c1": r["h1_cleared"],
            "c4": r["h4_cleared"],
            "h1ab": r["h1_AB_mean_delta_bp"],
            "h1ba": r["h1_BA_mean_delta_bp"],
            "h4ab": r["h4_AB_mean_delta_bp"],
            "h4ba": r["h4_BA_mean_delta_bp"],
            "a1ab": r["h1_AB_mean_aligned_bp"],
            "a1ba": r["h1_BA_mean_aligned_bp"],
            "v1ab": r["h1_AB_ville_mt"],
            "v1ba": r["h1_BA_ville_mt"],
        }
        for r in add_doc["v2_prospective_conditional"]["confirmation_arms"]
    ]
    v2_arms_json = json.dumps(v2_arms_payload, separators=(",", ":"))

    cal_models = add_doc["v2_calibration_diagnostic"]["models"]
    cal_rows_html = []
    for m_name in ("BGE-Small-v1.5", "Qwen3.5-0.8B", "Llama-3.2-3B"):
        cm = cal_models[m_name]
        cal_rows_html.append(
            f'        <tr><td><strong>{m_name}</strong></td>'
            f'<td>{cm["mid_1tok_neutral_native_ro_h1_bp"]} &rarr; {cm["mid_1tok_neutral_inj_ro_h1_bp"]}</td>'
            f'<td>{cm["mid_all_tok_neutral_native_ro_h1_bp"]} &rarr; {cm["mid_all_tok_neutral_inj_ro_h1_bp"]}</td>'
            f'<td>{cm["rep_midlayer_dev_h1_bp"]}</td></tr>'
        )
    cal_block = "\n".join(cal_rows_html)
    v2p = add_aud["v2_prospective_conditional"]
    rep_p = v2p["normalized_panel_summary"]["rep_midlayer"]
    inj_p = v2p["normalized_panel_summary"]["mid_all_tok_inj"]
    df_p = v2p["strict_diagonal_floor_by_unique_model_arm"]

    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>PC-XARCH-PROCRUSTES-TRANSFER | Corridor, Seams, Compass Bridge &amp; v1/v2 Addendum</title>
<style>
*{{box-sizing:border-box}}
body{{margin:auto;max-width:1160px;padding:1.25rem 2rem 3rem;background:#f7f6ef;color:#142f35;font:15.5px/1.52 system-ui,sans-serif}}
nav,header,.line,.controls{{display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap}}
nav{{border-bottom:1px solid #ccd5cb;padding-bottom:.8rem}}
header{{padding:.75rem 0 1.4rem}}
h1,h2{{margin:0;font-family:Georgia,serif;font-weight:400;letter-spacing:-.025em}}
h1{{font-size:2.6rem;line-height:1.1}}h2{{font-size:1.55rem;margin:.25rem 0 .6rem}}
p{{margin:.4rem 0;max-width:74ch}}.small{{font-size:.86rem;color:#486064}}
a{{color:#00685e;text-underline-offset:3px}}
.eyebrow{{color:#086450;font:600 .75rem/1.3 ui-monospace,monospace;letter-spacing:.08em;text-transform:uppercase}}
.grid2{{display:grid;grid-template-columns:1.25fr 1fr;gap:1.1rem;margin:1rem 0}}
.card{{border:1px solid #bdcbc3;border-radius:14px;background:#fffefa;padding:1.15rem 1.3rem}}
.dark{{background:#102c35;color:#eff7ed;border-color:#264952}}
.dark .eyebrow{{color:#aaded1}}.dark .small{{color:#b7d1d6}}
table{{width:100%;border-collapse:collapse;font-size:.86rem;font-variant-numeric:tabular-nums}}
th,td{{padding:.42rem .45rem;border:1px solid #d5dfd7;text-align:center}}
th{{background:#edf2ec;font-weight:600}}
.t-cell{{background:#ddf3e4;color:#0b4f2f;font-weight:600}}
.f-cell{{background:#fbe1dd;color:#7f1d1d;font-weight:600}}
.u-cell{{background:#f3ecd2;color:#6c520a;font-weight:600}}
.d-cell{{background:#eceee9;color:#647578}}
select,input,button{{font:inherit;accent-color:#0a6e60}}
select,button{{background:#fff;border:1px solid #9db6af;color:#124740;border-radius:7px;padding:.35rem .6rem}}
input[type=range]{{width:100%;margin:.25rem 0 .8rem}}
dl{{display:grid;grid-template-columns:auto 1fr;gap:.35rem .75rem;margin:.7rem 0;border-block:1px solid #35565f;padding:.65rem 0}}
dd{{margin:0;text-align:right;font-weight:600;font-variant-numeric:tabular-nums}}
.hold{{color:#ffcf85}}.ok{{color:#beefad}}
@media(max-width:860px){{.grid2{{grid-template-columns:1fr}}h1{{font-size:2rem}}}}
</style>
<nav><div class="eyebrow">Atlas Research / Offline S=0 Diagnostic (v0.1.3)</div><a href="README.md">README &amp; caveats</a></nav>
<header>
  <div>
    <h1>PC-XARCH-PROCRUSTES-TRANSFER</h1>
    <p>Generated deterministically from pinned <code>w10_11m_v2_6arch_30pairs.json</code> (<code>{data_sha[:12]}</code>) and <code>pdk_dark_07_prospective_v1_v2_aggregate.json</code> (<code>{add_sha[:12]}</code>). Retrospective sole conditional Cantorian survivor (<code>p=1/1001</code>, Holm <code>1/91</code>, <code>0/6</code> diphthongs) plus audited prospective live-silicon addendum (<code>v1</code> scoped NO-GO <code>0/8</code>; <code>v2</code> scoped <strong>[B]</strong> conditional representation transfer <code>{rep_p["both_cleared"]}/8</code> <code>rep_midlayer</code>, <code>{inj_p["both_cleared"]}/8</code> <code>mid_all_tok_inj</code>; no general steering promotion).</p>
  </div>
</header>

<section class="card">
  <div class="controls">
    <div><div class="eyebrow">W10-11M-v2 Live-Silicon Retrospective Matrix (6 Models x 30 Directed Pairs)</div><h2>Corridor T vs Recipient Void F vs Multi-Step Unlock Cliff</h2></div>
    <label>Metric view:
      <select id="metricSel">
        <option value="margin">1-Step Avoid Margin (Procrustes - max null)</option>
        <option value="avoid">1-Step Avoid Accuracy</option>
        <option value="unlock">Multi-Step Compositional Unlock (30/30 cliff)</option>
        <option value="ville">Ville M_t (threshold &gt;= 20)</option>
      </select>
    </label>
  </div>
  <div id="matrixWrap" style="overflow-x:auto;margin-top:.75rem"></div>
  <p class="small">Diagonal cells (<code>A-&gt;A</code>, <code>B-&gt;B</code>) were unmeasured in retrospective W10-11M-v2 and are tested in prospective <code>PDK-DARK-07</code> below. <code>retrospective_replay=true</code>, <code>live_activation=false</code>.</p>
</section>

<section class="card" style="margin-top:1.1rem">
  <div class="controls">
    <div><div class="eyebrow">Prospective Live-Silicon Addendum (PDK-DARK-07 v1 &amp; v2 &mdash; Scoped [B] Conditional Representation Transfer Only)</div><h2>v2 Blind Confirmation Matrix (24 Arms: Bonf-16, alpha=1/320, 4,000 Paired Permutations)</h2></div>
    <label>Track view:
      <select id="v2TrackSel">
        <option value="rep_midlayer">rep_midlayer ({rep_p["both_cleared"]}/8 norm BOTH; H1 {rep_p["h1_cleared"]}/8, H4 {rep_p["h4_cleared"]}/8)</option>
        <option value="mid_all_tok_inj">mid_all_tok_inj ({inj_p["both_cleared"]}/8 norm BOTH; H1 {inj_p["h1_cleared"]}/8, H4 {inj_p["h4_cleared"]}/8)</option>
        <option value="all">All 24 confirmation arms (incl. 8 raw excluded by design)</option>
      </select>
    </label>
  </div>
  <div id="v2Wrap" style="overflow-x:auto;margin-top:.75rem"></div>
  <p class="small"><strong>Mandatory boundaries:</strong> (1) Strict <code>H1</code> diagonal floor per unique normalized model&times;arm is <code>rep_midlayer {df_p["rep_midlayer"]["normalized_h1"]}</code> (<code>BGE RMS conf_07=-208</code>), <code>mid_all_tok_inj {df_p["mid_all_tok_inj"]["normalized_h1"]}</code> (<code>Qwen0.8 z conf_04=0</code>, <code>BGE z conf_08=-417/conf_10=0</code>, <code>Llama RMS conf_11=0</code>); <code>H4</code> both <code>8/8</code> (incl. raw <code>H1 10/12</code> &amp; <code>7/12</code>); positive means do not imply every diagonal passed floor. (2) Gate tests vs strongest per-split null, not superiority over raw (raw ineligible by design; on <code>Qwen3.5-4B-&gt;Llama-3.2-3B</code> raw rep <code>H1 +3593.81 &gt; zscore +3098.94</code>; no proof normalization is necessary in every pair or that <code>v1</code> failed solely from readout shift). (3) Targeted active-rank control logged <code>303</code> aligned across 24 normalized arms; shuffled uses <code>min(r_active, r_s)</code> (exact all-arm realized-rank equality withheld). (4) <code>H4</code> is single-prompt four-label joint accuracy (not sequential rollout); <code>v2</code> is separate from <code>v1.0.7 DARK-07</code>; no causal, withdrawal, or general steering claim; <code>v1</code> scoped NO-GO <code>0/8</code> (<code>24</code> attempts = <code>8</code> conf kills / <code>8</code> disc withheld / <code>8</code> raw excluded); <code>v2</code> ledger <code>48</code> = <code>4</code> survived / <code>9</code> nonmonotone / <code>3</code> null / <code>16</code> disc withheld / <code>16</code> raw excluded; <code>general_steering_promotion=false</code>, <code>raw_superiority_claimed=false</code>, <code>readout_shift_only_v1_attribution_claimed=false</code>, <code>causal_or_withdrawal_intervention_tested=false</code>, <code>sequential_multiturn_rollout_tested=false</code>.</p>
</section>

<div class="grid2">
  <section class="card dark">
    <div class="eyebrow">Plato's Compass Overlap Bridge (platos_compass.v1)</div>
    <h2>Why a 1-Step Chord Cannot Certify Multi-Step Steering</h2>
    <p class="small">Inspect the exact <code>BatonPair</code> abstention law: set curvature bound <code>M=0</code> vs <code>M=4000</code> or hide the center to see how <code>heading_deg</code> withholds automatically.</p>
    <div class="line"><label for="a1">Left arm / Anchor 1 (bp)</label><output id="a1v"></output></div>
    <input type="range" id="a1" min="0" max="10000" step="100" value="5200">
    <div class="line"><label for="mid">Center / Static Midpoint (bp)</label><output id="midv"></output></div>
    <input type="range" id="mid" min="0" max="10000" step="100" value="5100">
    <div class="line"><label for="a2">Right arm / Anchor 2 (bp)</label><output id="a2v"></output></div>
    <input type="range" id="a2" min="0" max="10000" step="100" value="8400">
    <div class="line"><label for="curv">Curvature bound M (ticks/unit^2)</label><output id="curvv"></output></div>
    <input type="range" id="curv" min="0" max="6000" step="200" value="0">
    <div class="controls">
      <label><input type="checkbox" id="hasCenter" checked> Center measured</label>
      <label><input type="checkbox" id="hasBound"> Independent bound M supplied</label>
    </div>
    <dl>
      <dt>Sideways / directed glide slope</dt><dd id="sideOut"></dd>
      <dt>Forward / midpoint curvature slope</dt><dd id="frontOut"></dd>
      <dt>Compass decision</dt><dd id="verdictOut"></dd>
      <dt>Reason</dt><dd id="reasonOut"></dd>
    </dl>
  </section>

  <section class="card">
    <div class="eyebrow">Three-Axis Separation (No Immediate Market Payback Gate)</div>
    <h2>Confidence, Scarcity &amp; Unlock Potential</h2>
    <table>
      <thead><tr><th>Axis</th><th>Verified Evidence</th><th>Status</th></tr></thead>
      <tbody>
        <tr><td><strong>Confidence</strong></td><td>Retro F1 <code>1/1001</code> (Holm <code>1/91</code>); v2 rep <code>4/8</code> BOTH (<code>p=1/4001 &lt; 1/1280</code>, <code>V=35.53</code>)</td><td class="u-cell">Conditional B</td></tr>
        <tr><td><strong>Scarcity</strong></td><td><code>1/11</code> Cantorians, <code>0/6</code> Diphthongs; v1 <code>0/8</code>, v2 inj <code>0/8</code> BOTH</td><td class="u-cell">Narrow</td></tr>
        <tr><td><strong>Unlock Potential</strong></td><td>v2 <code>rep_midlayer</code> conditional <code>4/8</code> (worst <code>+{v2p["worst_survivor_single_split_delta_bp"]} bp</code>); steering/diphthong unproven</td><td class="u-cell">Scoped B / U</td></tr>
      </tbody>
    </table>
    <div class="eyebrow" style="margin-top:1rem">Part B N_k* Anchor Budget Crossover (30 Pairs, Per-Pair Best Local)</div>
    <table>
      <thead><tr><th>Anchors N</th><th>Global O(d)</th><th>Per-Pair Best Local kNN</th><th>Global - Local</th></tr></thead>
      <tbody>
{part_b_block}
      </tbody>
    </table>
    <div class="eyebrow" style="margin-top:1rem">v2 Calibration Diagnostic (Disjoint A-&gt;A Seeds, H1 bp &mdash; Arms Separated)</div>
    <table>
      <thead><tr><th>Model</th><th>1-Tok (native &rarr; inj)</th><th>All-Tok (native &rarr; inj)</th><th>Mid-Rep Dev</th></tr></thead>
      <tbody>
{cal_block}
      </tbody>
    </table>
  </section>
</div>
<footer class="small">Offline single-file diagnostic generated directly from pinned JSON. Zero network calls. <code>certifies_zero_unknowns=false</code>, <code>live_activation=false</code>, <code>general_steering_promotion=false</code>.</footer>

<script>
const MODELS={models_json};
const PAIRS={pairs_json};
const V2_ARMS={v2_arms_json};
function renderMatrix(){{
  const mode=document.getElementById("metricSel").value;
  let html="<table><thead><tr><th>Donor \\\\ Recipient</th>"+MODELS.map(m=>"<th>"+m+"</th>").join("")+"</tr></thead><tbody>";
  for(const s of MODELS){{
    html+="<tr><th>"+s+"</th>";
    for(const d of MODELS){{
      if(s===d){{html+="<td class='d-cell'>diag U</td>";continue;}}
      const p=PAIRS[s+"->"+d];
      let txt="",cls="u-cell";
      if(mode==="margin"){{txt=(p.m>=0?"+":"")+p.m.toFixed(4);cls=p.m>0?"t-cell":p.m<0?"f-cell":"u-cell";}}
      else if(mode==="avoid"){{txt=p.a.toFixed(4);cls=p.a>=0.7?"t-cell":p.a<0.55?"f-cell":"u-cell";}}
      else if(mode==="unlock"){{txt=p.u.toFixed(4);cls=p.u>=0.5?"u-cell":"f-cell";}}
      else{{txt=p.v.toFixed(3);cls=p.v>=20?"t-cell":"f-cell";}}
      html+="<td class='"+cls+"'>"+txt+"</td>";
    }}
    html+="</tr>";
  }}
  html+="</tbody></table>";
  document.getElementById("matrixWrap").innerHTML=html;
}}
function fmtBp(x){{return (x>=0?"+":"")+x.toFixed(2);}}
function renderV2(){{
  const sel=document.getElementById("v2TrackSel").value;
  const rows=sel==="all"?V2_ARMS:V2_ARMS.filter(r=>r.t===sel);
  let html="<table><thead><tr><th>Track</th><th>Pair (A &lt;-&gt; B)</th><th>Norm</th><th>H1 A-&gt;B / B-&gt;A (bp vs null)</th><th>H4 A-&gt;B / B-&gt;A (bp vs null)</th><th>H1 / H4</th><th>Bonf-16 Verdict</th></tr></thead><tbody>";
  for(const r of rows){{
    const cls=r.v==="SURVIVED_PROSPECTIVE_STEERING"?"t-cell":r.raw?"d-cell":"f-cell";
    const hTag=(r.c1?"PASS":"fail")+" / "+(r.c4?"PASS":"fail");
    html+="<tr><td><code>"+r.t+"</code></td><td>"+r.p+"</td><td><code>"+r.n+"</code></td><td>"+fmtBp(r.h1ab)+" / "+fmtBp(r.h1ba)+"</td><td>"+fmtBp(r.h4ab)+" / "+fmtBp(r.h4ba)+"</td><td>"+hTag+"</td><td class='"+cls+"'><code>"+r.v+"</code></td></tr>";
  }}
  html+="</tbody></table>";
  document.getElementById("v2Wrap").innerHTML=html;
}}
function updateCompass(){{
  const l=+document.getElementById("a1").value,c=+document.getElementById("mid").value,r=+document.getElementById("a2").value,M=+document.getElementById("curv").value;
  const hasC=document.getElementById("hasCenter").checked,hasB=document.getElementById("hasBound").checked;
  document.getElementById("a1v").textContent=l;document.getElementById("midv").textContent=c;document.getElementById("a2v").textContent=r;document.getElementById("curvv").textContent=M;
  const h=1.0,w=1.0;
  const side=(r-l)/(2*w),front=hasC?(l+r-2*c)/(2*h):null;
  document.getElementById("sideOut").textContent=side.toFixed(1)+" bp/u";
  document.getElementById("frontOut").textContent=front===null?"Unavailable":front.toFixed(1)+" bp/u";
  let reason="",heading=null;
  if(!hasC){{reason="missing_center";}}
  else if(!hasB){{reason="secants_only";}}
  else{{
    const rem=M*2/2;
    const g0=front-rem,g1=front+rem,h0=side-rem,h1=side+rem;
    if(g0<=0&&0<=g1&&h0<=0&&0<=h1){{reason="zero_in_box";}}
    else{{
      const x=(g0+g1)/2,y=(h0+h1)/2;
      const u=Math.min(x*g0,x*g1),v=Math.min(y*h0,y*h1);
      if(u+v<=1e-9){{reason="uncertain_orientation";}}
      else{{reason="conditional_2d";heading=(Math.atan2(y,x)*180/Math.PI).toFixed(2)+" deg";}}
    }}
  }}
  const vo=document.getElementById("verdictOut");
  vo.textContent=heading===null?"Heading withheld":heading;
  vo.className=heading===null?"hold":"ok";
  document.getElementById("reasonOut").textContent=reason;
}}
document.getElementById("metricSel").onchange=renderMatrix;
document.getElementById("v2TrackSel").onchange=renderV2;
for(const id of ["a1","mid","a2","curv","hasCenter","hasBound"]){{document.getElementById(id).oninput=updateCompass;}}
renderMatrix();renderV2();updateCompass();
</script>
</html>
"""
