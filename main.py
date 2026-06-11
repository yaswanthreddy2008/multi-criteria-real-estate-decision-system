"""CO6: Beginner-friendly integration and explainable decision pipeline.

Pipeline:
    CSP Filter -> A* Commute -> Bayes ROI -> Utility -> Minimax -> Decision
"""

from astar_search import find_commute
from bayes_roi import calculate_high_roi_probability
from csp_filter import csp_filter
from decision_methods import calculate_utility, minimax_bidding
from models import CandidateResult
from sample_data import load_sample_data


def print_heading(text: str) -> None:
    """Print an easy-to-read section heading."""

    print("\n" + "=" * 72)
    print(text)
    print("=" * 72)


def main() -> None:
    """Run every CO in one clear, explainable pipeline."""

    properties, buyer, graph, rival_maximum_bid = load_sample_data()

    print_heading("SMART REAL ESTATE MULTI-CRITERIA DECISION SUPPORT SYSTEM")
    print("CO1: Loaded Property, Buyer, Point, CityGraph, and CandidateResult states.")
    print(f"Properties loaded: {len(properties)}")
    print(f"City graph nodes: {len(graph.roads)}")

    # CO3: CSP filter.
    print_heading("CO3: CSP FILTER WITH BACKTRACKING, MRV, LCV, FORWARD CHECKING")
    eligible, csp_details = csp_filter(properties, buyer)

    for property_data in properties:
        failures = csp_details["explanations"][property_data.name]
        if failures:
            print(f"\nREJECTED: {property_data.name}")
            for failure in failures:
                print(f"  {failure}")
        else:
            print(f"\nPASSED: {property_data.name}")

    print(
        f"\nCSP profile: backtrack calls={csp_details['backtrack_calls']}, "
        f"forward checks={csp_details['forward_checks']}"
    )

    results: list[CandidateResult] = []

    for property_data in eligible:
        result = CandidateResult(property=property_data)

        # CO2: A* optimal commute.
        commute, path, search_profile = find_commute(graph, property_data.position)
        if commute is None:
            result.reasons.append("Failed: No route to city center")
        elif commute > buyer.maximum_commute:
            result.reasons.append(
                f"Failed: Commute too long ({commute} > {buyer.maximum_commute})"
            )
        else:
            result.commute = commute

        print_heading(f"CO2: A* COMMUTE CHECK - {property_data.name}")
        print(f"Optimal commute: {commute} minutes")
        print(f"Path contains {len(path)} grid points")
        print(
            f"Profile: nodes expanded={search_profile['nodes_expanded']}, "
            f"runtime={search_profile['runtime_ms']} ms"
        )

        if result.reasons:
            print(result.reasons[-1])
            results.append(result)
            continue

        # CO5: Bayesian ROI probability.
        roi_probability, bayes_explanation = calculate_high_roi_probability(property_data)
        result.roi_probability = roi_probability

        print_heading(f"CO5: BAYES ROI CHECK - {property_data.name}")
        print(bayes_explanation)

        if roi_probability < buyer.minimum_roi_probability:
            reason = (
                "Failed: ROI probability too low "
                f"({roi_probability:.3f} < {buyer.minimum_roi_probability:.3f})"
            )
            result.reasons.append(reason)
            print(reason)
            results.append(result)
            continue

        # CO4: Weighted utility.
        utility, utility_explanation = calculate_utility(property_data, buyer, commute)
        result.utility = utility
        print_heading(f"CO4: UTILITY SCORE - {property_data.name}")
        print(utility_explanation)
        results.append(result)

    # Rank only properties that survived every requirement.
    survivors = [result for result in results if not result.reasons]
    survivors.sort(key=lambda result: result.utility, reverse=True)

    print_heading("CO6: FINAL RANKING AND EXPLAINABILITY")
    if not survivors:
        print("No property survived every decision stage.")
        return

    for rank, result in enumerate(survivors, start=1):
        print(
            f"{rank}. {result.property.name}: utility={result.utility:.2f}, "
            f"commute={result.commute}, ROI probability={result.roi_probability:.3f}"
        )

    print("\nEliminated options:")
    for result in results:
        if result.reasons:
            print(f"- {result.property.name}: {'; '.join(result.reasons)}")

    # CO4: Minimax bidding only for the top-ranked property.
    winner = survivors[0]
    recommendation, minimax_profile = minimax_bidding(
        winner.property,
        buyer,
        rival_maximum_bid,
        winner.utility,
    )

    print_heading("CO4: MINIMAX BIDDING WITH ALPHA-BETA PRUNING")
    print(f"Top property: {winner.property.name}")
    print(f"Recommended action: {recommendation}")
    print(
        f"Profile: nodes checked={minimax_profile['nodes_checked']}, "
        f"branches pruned={minimax_profile['branches_pruned']}, "
        f"minimax value={minimax_profile['minimax_value']}"
    )

    print_heading("FINAL DECISION")
    print(f"Selected property: {winner.property.name}")
    print(
        "Reason: It passed strict CSP constraints, has an acceptable optimal "
        "commute and Bayesian ROI probability, and achieved the highest utility."
    )
    print(f"Bidding advice: {recommendation}")


if __name__ == "__main__":
    main()

