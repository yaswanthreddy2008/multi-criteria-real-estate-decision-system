"""Small sample dataset used by the beginner-friendly demonstration."""

from models import Buyer, CityGraph, Point, Property


def create_city_graph(width: int, height: int, blocked: set[Point]) -> CityGraph:
    """Create a grid graph and connect neighboring road positions."""

    roads: dict[Point, list[Point]] = {}

    for row in range(height):
        for column in range(width):
            point = Point(row, column)
            if point in blocked:
                continue

            roads[point] = []
            possible_neighbors = [
                Point(row - 1, column),
                Point(row + 1, column),
                Point(row, column - 1),
                Point(row, column + 1),
            ]

            for neighbor in possible_neighbors:
                inside_grid = 0 <= neighbor.row < height and 0 <= neighbor.column < width
                if inside_grid and neighbor not in blocked:
                    roads[point].append(neighbor)

    return CityGraph(roads=roads, city_center=Point(0, 0), minutes_per_road=5)


def load_sample_data() -> tuple[list[Property], Buyer, CityGraph, int]:
    """Return properties, buyer requirements, city graph, and rival bid limit."""

    buyer = Buyer(
        budget=800000,
        minimum_size=1200,
        allowed_zoning={"Residential", "Mixed Use"},
        maximum_commute=50,
        minimum_roi_probability=0.65,
        maximum_bid=850000,
        weights={"price": 0.40, "commute": 0.35, "size": 0.25},
    )

    properties = [
        Property(
            "Metro Heights",
            750000,
            1600,
            "Mixed Use",
            Point(5, 4),
            0.55,
            ["new transit line", "low vacancy"],
        ),
        Property(
            "Garden Estate",
            830000,
            1850,
            "Residential",
            Point(4, 2),
            0.60,
            ["job growth"],
        ),
        Property(
            "Compact Central",
            620000,
            900,
            "Residential",
            Point(1, 1),
            0.65,
            ["low vacancy"],
        ),
        Property(
            "Foundry Loft",
            690000,
            1500,
            "Industrial",
            Point(3, 1),
            0.62,
            ["new transit line"],
        ),
        Property(
            "Riverside Residences",
            680000,
            1450,
            "Residential",
            Point(6, 1),
            0.42,
            ["job growth"],
        ),
        Property(
            "Cedar Court",
            710000,
            1500,
            "Residential",
            Point(4, 3),
            0.58,
            ["new transit line", "job growth", "low vacancy"],
        ),
        Property(
            "Outer Ring Villas",
            640000,
            1700,
            "Residential",
            Point(7, 7),
            0.70,
            ["low vacancy"],
        ),
    ]

    graph = create_city_graph(
        width=8,
        height=8,
        blocked={Point(2, 2), Point(2, 3), Point(3, 3)},
    )
    rival_maximum_bid = 790000
    return properties, buyer, graph, rival_maximum_bid

