"""CO1: Problem formulation and knowledge representation.

Dataclasses describe the important states in the decision problem. Lists,
dictionaries, and sets are used throughout the project for simple and
efficient state tracking.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Point:
    """One position in the city grid."""

    row: int
    column: int


@dataclass
class Property:
    """One property alternative considered by the decision agent."""

    name: str
    price: int
    size: int
    zoning: str
    position: Point
    prior_high_roi: float
    evidence: list[str] = field(default_factory=list)


@dataclass
class Buyer:
    """The buyer's strict requirements and scoring preferences."""

    budget: int
    minimum_size: int
    allowed_zoning: set[str]
    maximum_commute: int
    minimum_roi_probability: float
    maximum_bid: int
    weights: dict[str, float]


@dataclass
class CityGraph:
    """A graph represented with an adjacency dictionary."""

    roads: dict[Point, list[Point]]
    city_center: Point
    minutes_per_road: int = 5


@dataclass
class CandidateResult:
    """Stores all calculated information for one property."""

    property: Property
    commute: int = 0
    roi_probability: float = 0.0
    utility: float = 0.0
    reasons: list[str] = field(default_factory=list)

