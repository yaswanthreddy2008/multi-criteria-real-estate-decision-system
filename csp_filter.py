"""CO3: Constraint Satisfaction Problem filtering.

The strict constraints are budget, minimum size, and allowed zoning.
Backtracking creates a valid ordering of all eligible properties. MRV chooses
the next variable, LCV orders its values, and forward checking removes a used
property from the other domains.
"""

from models import Buyer, Property


def strict_failures(property_data: Property, buyer: Buyer) -> list[str]:
    """Return exact explanations for every failed strict constraint."""

    failures = []

    if property_data.price > buyer.budget:
        failures.append("Failed: Over budget")

    if property_data.size < buyer.minimum_size:
        failures.append("Failed: Below minimum square footage")

    if property_data.zoning not in buyer.allowed_zoning:
        failures.append("Failed: Zoning type is not allowed")

    return failures


def csp_filter(properties: list[Property], buyer: Buyer) -> tuple[list[Property], dict]:
    """Filter invalid properties and demonstrate CSP search heuristics."""

    eligible = []
    explanations: dict[str, list[str]] = {}

    # Unary constraint checking immediately removes impossible values.
    for property_data in properties:
        failures = strict_failures(property_data, buyer)
        explanations[property_data.name] = failures
        if not failures:
            eligible.append(property_data)

    if not eligible:
        return [], {
            "explanations": explanations,
            "backtrack_calls": 0,
            "forward_checks": 0,
        }

    # A variable represents each place in the eligible-property shortlist.
    variables = [f"shortlist_position_{number}" for number in range(len(eligible))]
    domains = {variable: eligible.copy() for variable in variables}
    statistics = {"backtrack_calls": 0, "forward_checks": 0}

    assignment = backtrack({}, domains, statistics)
    ordered_eligible = [assignment[variable] for variable in variables]

    return ordered_eligible, {
        "explanations": explanations,
        "backtrack_calls": statistics["backtrack_calls"],
        "forward_checks": statistics["forward_checks"],
    }


def backtrack(
    assignment: dict[str, Property],
    domains: dict[str, list[Property]],
    statistics: dict[str, int],
) -> dict[str, Property] | None:
    """Use backtracking, MRV, LCV, and forward checking."""

    statistics["backtrack_calls"] += 1

    if len(assignment) == len(domains):
        return assignment.copy()

    # MRV: select the unassigned variable with the fewest remaining values.
    unassigned = [variable for variable in domains if variable not in assignment]
    variable = min(unassigned, key=lambda item: len(domains[item]))

    # LCV: try the property that removes the fewest choices from other domains.
    values = sorted(
        domains[variable],
        key=lambda property_data: count_removed_values(
            property_data, variable, assignment, domains
        ),
    )

    for property_data in values:
        if property_data in assignment.values():
            continue

        assignment[variable] = property_data
        copied_domains = {
            domain_variable: domain.copy()
            for domain_variable, domain in domains.items()
        }

        if forward_check(variable, property_data, assignment, copied_domains, statistics):
            result = backtrack(assignment, copied_domains, statistics)
            if result is not None:
                return result

        del assignment[variable]

    return None


def count_removed_values(
    property_data: Property,
    selected_variable: str,
    assignment: dict[str, Property],
    domains: dict[str, list[Property]],
) -> int:
    """LCV helper: count how many future values this choice removes."""

    removed = 0
    for variable, domain in domains.items():
        if variable != selected_variable and variable not in assignment:
            if property_data in domain:
                removed += 1
    return removed


def forward_check(
    selected_variable: str,
    selected_property: Property,
    assignment: dict[str, Property],
    domains: dict[str, list[Property]],
    statistics: dict[str, int],
) -> bool:
    """Remove the selected property from every future domain."""

    statistics["forward_checks"] += 1

    for variable in domains:
        if variable == selected_variable or variable in assignment:
            continue

        domains[variable] = [
            property_data
            for property_data in domains[variable]
            if property_data != selected_property
        ]

        if not domains[variable]:
            return False

    return True

