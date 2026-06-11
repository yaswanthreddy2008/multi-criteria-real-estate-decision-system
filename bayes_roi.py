"""CO5: Reasoning under uncertainty using Bayes' rule."""

from models import Property


# Each entry stores:
# P(evidence | high ROI) and P(evidence | low ROI)
EVIDENCE_PROBABILITIES = {
    "new transit line": {"high": 0.85, "low": 0.25},
    "job growth": {"high": 0.75, "low": 0.35},
    "low vacancy": {"high": 0.80, "low": 0.40},
}


def calculate_high_roi_probability(property_data: Property) -> tuple[float, str]:
    """Update the probability of high ROI using Bayes' rule.

    Bayes' rule:
        P(high | evidence) =
        P(evidence | high) * P(high) / P(evidence)

    Evidence is treated as conditionally independent for this simple example.
    Complexity: O(e), where e is the number of evidence items.
    """

    high_value = property_data.prior_high_roi
    low_value = 1 - property_data.prior_high_roi
    evidence_used = []

    for evidence in property_data.evidence:
        if evidence in EVIDENCE_PROBABILITIES:
            probabilities = EVIDENCE_PROBABILITIES[evidence]
            high_value *= probabilities["high"]
            low_value *= probabilities["low"]
            evidence_used.append(evidence)

    posterior = high_value / (high_value + low_value)
    explanation = (
        f"Prior={property_data.prior_high_roi:.3f}, "
        f"evidence={evidence_used or ['none']}, posterior={posterior:.3f}"
    )
    return posterior, explanation

