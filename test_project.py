"""Small standard-library tests for the beginner-friendly CO1-CO6 project."""

import unittest

from astar_search import find_commute
from bayes_roi import calculate_high_roi_probability
from csp_filter import csp_filter
from decision_methods import calculate_utility, minimax_bidding
from sample_data import load_sample_data


class ProjectTests(unittest.TestCase):
    def setUp(self) -> None:
        self.properties, self.buyer, self.graph, self.rival_maximum = load_sample_data()

    def test_csp_filter_explains_strict_failure(self) -> None:
        eligible, details = csp_filter(self.properties, self.buyer)

        eligible_names = [property_data.name for property_data in eligible]
        self.assertNotIn("Garden Estate", eligible_names)
        self.assertEqual(details["explanations"]["Garden Estate"], ["Failed: Over budget"])
        self.assertGreater(details["backtrack_calls"], 0)
        self.assertGreater(details["forward_checks"], 0)

    def test_astar_finds_optimal_commute(self) -> None:
        cedar_court = next(item for item in self.properties if item.name == "Cedar Court")
        commute, path, profile = find_commute(self.graph, cedar_court.position)

        self.assertEqual(commute, 35)
        self.assertEqual(path[-1], self.graph.city_center)
        self.assertGreater(profile["nodes_expanded"], 0)

    def test_bayes_increases_probability_for_positive_evidence(self) -> None:
        cedar_court = next(item for item in self.properties if item.name == "Cedar Court")
        posterior, _ = calculate_high_roi_probability(cedar_court)
        self.assertGreater(posterior, cedar_court.prior_high_roi)

    def test_utility_and_minimax_return_explainable_results(self) -> None:
        cedar_court = next(item for item in self.properties if item.name == "Cedar Court")
        utility, explanation = calculate_utility(cedar_court, self.buyer, commute=35)
        recommendation, profile = minimax_bidding(
            cedar_court, self.buyer, self.rival_maximum, utility
        )

        self.assertGreater(utility, 0)
        self.assertIn("weighted utility", explanation)
        self.assertTrue(recommendation.startswith("Bid"))
        self.assertGreater(profile["nodes_checked"], 0)
        self.assertGreater(profile["branches_pruned"], 0)


if __name__ == "__main__":
    unittest.main()

