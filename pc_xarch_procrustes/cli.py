"""Offline CLI for PC-XARCH-PROCRUSTES-TRANSFER audit, Compass overlap, HTML gen, and self-tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .compass_bridge import analyze_platos_compass_overlap
from .corridor import audit_xarch_corridor, render_offline_html
from .diphthong_protocol import run_diphthong_synthetic_selftest
from .prospective_steering import run_steering_synthetic_selftest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "PC-XARCH-PROCRUSTES-TRANSFER offline audit, Plato's Compass overlap, "
            "and prospective steering/diphthong self-tests (zero network, live_activation=False)."
        )
    )
    ap.add_argument(
        "--audit-corridor",
        action="store_true",
        help="Recompute the full W10-11M-v2 PC-XARCH-PROCRUSTES-TRANSFER corridor & seams.",
    )
    ap.add_argument(
        "--compass-overlap",
        action="store_true",
        help="Emit the machine-verifiable overlap & bridge audit with Atlas3DSS/platos-compass.",
    )
    ap.add_argument(
        "--self-test-prospective",
        action="store_true",
        help="Run clean-room synthetic PASS/KILL self-tests for PDK-DARK-07 steering & Diphthong M>=16.",
    )
    ap.add_argument(
        "--render-html",
        type=Path,
        default=None,
        help="Deterministically write offline index.html from the packaged dataset to this path.",
    )
    ap.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional override path to public w10_11m_v2_6arch_30pairs.json (defaults to packaged data).",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON report instead of concise summary.",
    )
    args = ap.parse_args(argv)
    if args.render_html is not None:
        args.render_html.write_text(render_offline_html(args.data), encoding="utf-8")
        print(f"RENDERED_HTML: {args.render_html}")
        return 0

    if not (args.audit_corridor or args.compass_overlap or args.self_test_prospective):
        args.audit_corridor = True
        args.compass_overlap = True
        args.self_test_prospective = True

    out: dict[str, object] = {}
    if args.audit_corridor:
        out["corridor_audit"] = audit_xarch_corridor(args.data)
    if args.compass_overlap:
        out["compass_overlap"] = analyze_platos_compass_overlap()
    if args.self_test_prospective:
        out["prospective_steering_selftest"] = run_steering_synthetic_selftest()
        out["prospective_diphthong_selftest"] = run_diphthong_synthetic_selftest()

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        if "corridor_audit" in out:
            ca = out["corridor_audit"]
            cc = ca["corridor_counts"]
            ta = ca["three_axis_assessment"]
            cf = ta["confidence"]
            s2 = ca["caveat_seams_B"]["seam_2_multistep_unlock_cliff"]
            print(
                f"PC-XARCH-PROCRUSTES-TRANSFER: T={cc['corridor_T']} F={cc['void_F']} U={cc['ties_U']} "
                f"| Qwen={cc['qwen_targets_positive']}/{cc['qwen_targets_total']} (ville>=20:{cc['qwen_targets_ville_ge_20']}/20 vs nonQ:{cc['non_qwen_targets_ville_ge_20']}/10) "
                f"| F1={cf['p_raw_exact']} Holm={cf['p_holm_11family_exact']} "
                f"| LOCO={cf['f2_target_loco']} LSO_raw={cf['f2_lso_uncarved']} LSO_refit={cf['f2_lso_15subset_train_only_refit']} "
                f"| unlock_cliff={s2['pairs_carry_gt_unlock']}/30 ({s2['mean_carry_acc']}->{s2['mean_unlock_rate']})"
            )
        if "compass_overlap" in out:
            co = out["compass_overlap"]
            vm = co["verified_counterexample_match"]
            print(
                f"PLATOS_COMPASS_OVERLAP: core_method_duplication={co['core_method_duplication_exists']} "
                f"stdlib_compat_mirror={co['stdlib_compat_mirror_included']} "
                f"| bridges={len(co['genuine_overlaps_and_bridges'])} "
                f"| unbounded={vm['unbounded_reason']} curved={vm['curved_M4000_reason']} "
                f"| missing_mid={vm['diphthong_missing_mid_reason']}"
            )
        if "prospective_steering_selftest" in out:
            ps = out["prospective_steering_selftest"]
            pd = out["prospective_diphthong_selftest"]
            print(
                f"PROSPECTIVE_SYNTHETIC_SELFTEST (NOT real-model proof): "
                f"steering={ps['checks_passed']}/5 ({ps['cliff_verdict']}) "
                f"| diphthong={pd['checks_passed']}/6 ({pd['pass_verdict']})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
