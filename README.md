# Beginner-Friendly Smart Real Estate MCDSS

This is a teaching-oriented Multi-Criteria Decision Support System. It keeps
the code easy to follow while implementing every required course outcome.

## Purpose

The agent recommends a property when criteria conflict:

- Cheaper properties may be smaller.
- Larger properties may have longer commutes.
- Market evidence creates uncertainty about ROI.
- A rival may increase the final purchase price.

The program filters invalid options, evaluates trade-offs, and clearly explains
the final recommendation.

## Files and Course Outcomes

| File | Concept |
|---|---|
| `models.py` | **CO1:** Dataclasses, typing, lists, dictionaries, and sets |
| `astar_search.py` | **CO2:** A* search, Manhattan heuristic, expansions, runtime |
| `csp_filter.py` | **CO3:** Constraints, backtracking, MRV, LCV, forward checking |
| `decision_methods.py` | **CO4:** Utility scoring, minimax, alpha-beta pruning |
| `bayes_roi.py` | **CO5:** Bayes' rule and uncertain market evidence |
| `main.py` | **CO6:** Complete integrated pipeline and explanations |
| `sample_data.py` | Easy-to-edit demonstration data |
| `test_project.py` | Automated correctness tests |

## How to Run

Open `D:\CFAI2` in PyCharm, open `main.py`, right-click, and select **Run
'main'**.

From PowerShell:

```powershell
cd D:\CFAI2
py main.py
```

Run tests:

```powershell
py -m unittest -v test_project.py
```

No third-party packages are required.

## Complete Pipeline

```text
CO1 Load typed states
    -> CO3 CSP strict filtering
    -> CO2 A* commute calculation
    -> CO5 Bayesian ROI calculation
    -> CO4 weighted utility ranking
    -> CO4 minimax bidding simulation
    -> CO6 final explainable decision
```

## What to Explain During a Presentation

1. **CO1:** Dataclasses organize properties, the buyer, and city graph.
2. **CO3:** Strict constraints reject over-budget, undersized, or incorrectly
   zoned properties. Backtracking, MRV, LCV, and forward checking form the CSP.
3. **CO2:** A* finds the shortest route to the city center. Manhattan distance
   is admissible because it never overestimates required grid movements.
4. **CO5:** Bayes' rule updates high-ROI probability using uncertain evidence.
5. **CO4:** Weighted utility balances price, commute, and size. Minimax models
   bidding against a rival, while alpha-beta pruning skips unnecessary paths.
6. **CO6:** `main.py` combines everything and explains every rejection and the
   final selection.

## Customize the Demonstration

Edit `sample_data.py` to change:

- Buyer budget and requirements
- Criterion weights
- Property details
- Market evidence
- Rival maximum bid

The buyer weights must total `1.0`.

