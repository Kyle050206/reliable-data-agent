"""Verify archived reports whose Welch results were computed on another platform."""

from math import isclose

from src.contracts.schemas import DiagnosisReport
from src.tools.attribution import OrderSample, welch_from_samples
from src.validation.evidence_checker import validate_diagnosis_report

WELCH_REPLAY_RELATIVE_TOLERANCE = 1e-12


def validate_archived_report(report: DiagnosisReport) -> bool:
    """Recheck a replay using a verification copy when only Welch precision differs."""
    if not report.validation_passed:
        return False
    passed, errors = validate_diagnosis_report(report)
    if passed:
        return True
    if not errors or any(not error.startswith("Welch p-value or significance does not reproduce") for error in errors):
        return False

    verification_copy = report.model_copy(deep=True)
    recomputed: dict[tuple[str, str], float] = {}
    for evidence in verification_copy.evidence_list:
        if (evidence.execution_status != "success" or evidence.tool_name != "dimension_contribution"
                or evidence.parameters.get("metric") != "aov"):
            continue
        for row in evidence.preview_rows:
            # The first validation already checked the samples, method provenance and report references.
            current = OrderSample(row["current_sample_n"], row.get("current_order_mean"), row.get("current_order_variance"))
            baseline = OrderSample(row["baseline_sample_n"], row.get("baseline_order_mean"), row.get("baseline_order_variance"))
            archived_p = row.get("p_value")
            runtime_p = welch_from_samples(current, baseline).p_value
            if archived_p == runtime_p:
                continue
            if (type(archived_p) not in (int, float) or runtime_p is None
                    or not isclose(archived_p, runtime_p, rel_tol=WELCH_REPLAY_RELATIVE_TOLERANCE, abs_tol=0.0)):
                return False
            row["p_value"] = runtime_p
            recomputed[(evidence.evidence_id, row["segment"])] = runtime_p

    for contributor in verification_copy.top_contributors:
        key = (contributor.evidence_id, contributor.segment)
        if key in recomputed:
            contributor.p_value = recomputed[key]
    # Recheck significance flags and narrative against the recomputed values as well.
    return bool(recomputed) and validate_diagnosis_report(verification_copy)[0]
