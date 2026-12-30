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
)
from .diphthong_protocol import (
    DiphthongEvaluationReport,
    DiphthongTrial,
    evaluate_prospective_diphthong,
    run_diphthong_synthetic_selftest,
)
from .prospective_steering import (
    ExplorationBudgetLedger,
    SteeringEvaluationReport,
    SteeringHorizonPanel,
    evaluate_prospective_steering,
    run_steering_synthetic_selftest,
)

__all__ = [
    "DATA_SHA256_EXPECTED",
    "audit_xarch_corridor",
    "load_w10_11m_v2_dataset",
    "CompassOverlapReport",
    "analyze_platos_compass_overlap",
    "compass_3pt_diphthong_decomposition",
    "compass_steering_abstention_probe",
    "ExplorationBudgetLedger",
    "SteeringHorizonPanel",
    "SteeringEvaluationReport",
    "evaluate_prospective_steering",
    "run_steering_synthetic_selftest",
    "DiphthongTrial",
    "DiphthongEvaluationReport",
    "evaluate_prospective_diphthong",
    "run_diphthong_synthetic_selftest",
]
