"""CO4: Utility scoring and minimax bidding with alpha-beta pruning."""

from models import Buyer, Property


def calculate_utility(property_data: Property, buyer: Buyer, commute: int) -> tuple[float, str]:
    """Calculate a weighted utility score showing criteria trade-offs."""

    # Lower price and commute are better. Larger size is better.
    price_score = max(0, (buyer.budget - property_data.price) / buyer.budget)
    commute_score = max(0, (buyer.maximum_commute - commute) / buyer.maximum_commute)
    size_score = min(1, property_data.size / (buyer.minimum_size * 1.5))

    utility = 100 * (
        price_score * buyer.weights["price"]
        + commute_score * buyer.weights["commute"]
        + size_score * buyer.weights["size"]
    )

    explanation = (
        f"price={price_score:.3f}, commute={commute_score:.3f}, "
        f"size={size_score:.3f}, weighted utility={utility:.2f}/100"
    )
    return utility, explanation


def minimax_bidding(
    property_data: Property,
    buyer: Buyer,
    rival_maximum_bid: int,
    utility: float,
    depth: int = 5,
) -> tuple[str, dict]:
    """Simulate a simple bidding war using minimax and alpha-beta pruning.

    The buyer maximizes value; the rival minimizes the buyer's value.
    Complexity: O(b^d) worst-case, reduced by alpha-beta pruning.
    """

    statistics = {"nodes_checked": 0, "branches_pruned": 0}
    increments = [20000, 10000, 5000]

    value, action = minimax(
        current_bid=property_data.price,
        buyer_turn=True,
        current_leader="none",
        buyer_maximum=buyer.maximum_bid,
        rival_maximum=rival_maximum_bid,
        utility=utility,
        depth=depth,
        alpha=float("-inf"),
        beta=float("inf"),
        increments=increments,
        statistics=statistics,
    )

    if action == 0:
        recommendation = "Withdraw from bidding"
    else:
        recommendation = f"Bid {action:,}"

    statistics["minimax_value"] = round(value, 2)
    return recommendation, statistics


def minimax(
    current_bid: int,
    buyer_turn: bool,
    current_leader: str,
    buyer_maximum: int,
    rival_maximum: int,
    utility: float,
    depth: int,
    alpha: float,
    beta: float,
    increments: list[int],
    statistics: dict[str, int],
) -> tuple[float, int]:
    """Recursive minimax search. Action 0 means withdraw."""

    statistics["nodes_checked"] += 1

    if depth == 0:
        if current_leader == "buyer":
            return buyer_payoff(current_bid, buyer_maximum, utility), current_bid
        return 0, 0

    maximum = buyer_maximum if buyer_turn else rival_maximum
    possible_bids = [
        current_bid + increment
        for increment in increments
        if current_bid + increment <= maximum
    ]

    # Withdrawing is always available. Its payoff is zero for the buyer.
    actions = possible_bids + [0]

    if buyer_turn:
        best_value = float("-inf")
        best_action = 0

        for action in actions:
            if action == 0:
                value = 0
            else:
                value, _ = minimax(
                    action,
                    False,
                    "buyer",
                    buyer_maximum,
                    rival_maximum,
                    utility,
                    depth - 1,
                    alpha,
                    beta,
                    increments,
                    statistics,
                )

            if value > best_value:
                best_value = value
                best_action = action

            alpha = max(alpha, best_value)
            if beta <= alpha:
                statistics["branches_pruned"] += 1
                break

        return best_value, best_action

    best_value = float("inf")
    best_action = 0

    for action in actions:
        if action == 0 and current_leader == "buyer":
            # Rival withdrawal allows the buyer to win when already leading.
            value = buyer_payoff(current_bid, buyer_maximum, utility)
        elif action == 0:
            value = 0
        else:
            value, _ = minimax(
                action,
                True,
                "rival",
                buyer_maximum,
                rival_maximum,
                utility,
                depth - 1,
                alpha,
                beta,
                increments,
                statistics,
            )

        if value < best_value:
            best_value = value
            best_action = action

        beta = min(beta, best_value)
        if beta <= alpha:
            statistics["branches_pruned"] += 1
            break

    return best_value, best_action


def buyer_payoff(current_bid: int, buyer_maximum: int, utility: float) -> float:
    """Reward useful properties that can be purchased below the maximum bid."""

    savings_score = max(0, buyer_maximum - current_bid) / buyer_maximum * 100
    return utility + savings_score
