"""PC-XARCH-PROCRUSTES-TRANSFER: conditional corridor, seams, Compass bridge & prospective falsifiers.

Standard-library-only Python >= 3.10 package. Zero network requests, zero live
activation, zero philosophical universal claims (certifies_zero_unknowns=False).
"""

from .compass_bridge import (
    CompassOverlapReport,
    analyze_platos_compass_overlap,
    compass_3pt_diphthong_decomposition,
    compass_steering_abstention_probe,
)
from .corridor import (
    DATA_SHA256_EXPECTED,
    audit_xarch_corridor,
    load_w10_11m_v2_dataset,
    render_offline_html,
)
from .diphthong_protocol import (
    DiphthongEvaluationReport,
    DiphthongTrial,
    build_synthetic_diphthong_cohort,
    evaluate_prospective_diphthong,
    run_diphthong_synthetic_selftest,
)
from .prospective_addendum import (
    PROSPECTIVE_ADDENDUM_SHA256_EXPECTED,
    audit_prospective_v1_v2_addendum,
    load_pdk_dark_07_addendum,
)
from .prospective_steering import (
    DirectionSlotObservation,
    ExplorationBudgetLedger,
    SteeringEvaluationReport,
    SteeringHorizonPanel,
    build_synthetic_steering_panels,
    evaluate_prospective_steering,
    run_steering_synthetic_selftest,
)

__all__ = [
    "DATA_SHA256_EXPECTED",
    "PROSPECTIVE_ADDENDUM_SHA256_EXPECTED",
    "audit_xarch_corridor",
    "audit_prospective_v1_v2_addendum",
    "load_w10_11m_v2_dataset",
    "load_pdk_dark_07_addendum",
    "render_offline_html",
    "CompassOverlapReport",
    "analyze_platos_compass_overlap",
    "compass_3pt_diphthong_decomposition",
    "compass_steering_abstention_probe",
    "DirectionSlotObservation",
    "ExplorationBudgetLedger",
    "SteeringHorizonPanel",
    "SteeringEvaluationReport",
    "build_synthetic_steering_panels",
    "evaluate_prospective_steering",
    "run_steering_synthetic_selftest",
    "DiphthongTrial",
    "DiphthongEvaluationReport",
    "build_synthetic_diphthong_cohort",
    "evaluate_prospective_diphthong",
    "run_diphthong_synthetic_selftest",
]
