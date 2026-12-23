"""Classical baselines scored by the same checker as every other solver.

Solvers with heavy dependencies (PyVRP, OR-Tools) are imported from their own modules:
`skyroute.baselines.pyvrp_solver.solve_pyvrp` and `skyroute.baselines.ortools_solver.solve_ortools`.
"""

from .greedy import repair_energy, solve_greedy
from .legacy_ga import solve_legacy_ga
from .local_search import improve

__all__ = ["improve", "repair_energy", "solve_greedy", "solve_legacy_ga"]
