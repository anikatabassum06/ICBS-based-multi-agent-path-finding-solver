"""Classifies ICBS conflicts by severity."""

from __future__ import annotations

import sys

from searchclient.state import State
from searchclient.icbs_lowlevel_api import Constraint
from searchclient.icbs_types import Conflict, CTNode
from searchclient.icbs_decision_diagrams import build_mdd, mdd_transitions
from searchclient.icbs_costs import path_length_or_none



CARDINAL = 0       # Both agents forced; cost must increase
SEMI_CARDINAL = 1  # One agent forced; cost may increase
NON_CARDINAL = 2   # Neither forced; cost may not increase



def _classify_via_children(
    conflict: Conflict,
    solution: dict[int, list[State] | None],
    initial_state: State,
    constraints: frozenset[Constraint],
    groups: tuple[tuple[int, ...], ...],
) -> int:
    """
    Classify a conflict involving at least one meta-agent (merged group)
    by simulating both child nodes and observing cost changes.

    For each of the two constraints that would resolve the conflict, a
    child solution is computed.  If the child's cost for either involved
    agent increases compared to the current solution, that branch is
    considered 'forced'.

    Parameters
    ----------
    conflict : Conflict
        The conflict to classify.
    solution : dict[int, list[State] | None]
        Current solution at the parent CT node.
    initial_state : State
        Root state of the search problem.
    constraints : frozenset[Constraint]
        Constraints active at the parent CT node.
    groups : tuple[tuple[int,...],...]
        Current agent groupings (MA-CBS meta-agents).

    Returns
    -------
    int
        CARDINAL, SEMI_CARDINAL, or NON_CARDINAL.
    """

    # Import here to avoid circular imports at module load time
    from searchclient.icbs_groups import find_group, plan_group

    ai, aj = conflict.agent_i, conflict.agent_j
    base_cost_i = path_length_or_none(solution.get(ai))
    base_cost_j = path_length_or_none(solution.get(aj))

    cost_increases = []
    for branch in conflict.branches():
        child_constraints = frozenset(set(constraints) | set(branch))
        child_solution: dict[int, list[State] | None] = {}
        for a, p in solution.items():
            if p is None:
                child_solution[a] = None
            else:
                child_solution[a] = p[:]
        replanned_groups = {find_group(groups, constraint.agent_idx) for constraint in branch}
        feasible = True
        for group in replanned_groups:
            res = plan_group(group, initial_state, child_constraints, child_solution)
            if res is None:
                feasible = False
                break
            child_solution.update(res)
        if not feasible:
            cost_increases.append(True)
            continue
        new_cost_i = path_length_or_none(child_solution.get(ai))
        new_cost_j = path_length_or_none(child_solution.get(aj))
        increased = (
            (base_cost_i is not None and new_cost_i is not None and new_cost_i > base_cost_i) or
            (base_cost_j is not None and new_cost_j is not None and new_cost_j > base_cost_j)
        )
        cost_increases.append(increased)

    if len(cost_increases) == 2:
        if cost_increases[0] and cost_increases[1]:
            return CARDINAL
        if cost_increases[0] or cost_increases[1]:
            return SEMI_CARDINAL
    return NON_CARDINAL



def _get_or_build_mdd(
    key: tuple[int, int],
    agent_idx: int,
    cost: int,
    initial_state: State,
    constraints: frozenset[Constraint],
    mdd_cache: dict[tuple[int, int], dict[int, set[tuple[int, int]]]],
) -> dict[int, set[tuple[int, int]]]:
    """
    Retrieve a cached MDD or build it if not yet cached.

    The cache is keyed by (agent_idx, path_cost) and stored on each CT
    node.  Caching avoids rebuilding the same MDD multiple times during
    conflict selection at the same node.

    Parameters
    ----------
    key : tuple[int, int]
        Cache key (agent_idx, cost).
    agent_idx : int
        Index of the agent.
    cost : int
        Path cost for which the MDD is needed.
    initial_state : State
        Root state of the search.
    constraints : frozenset[Constraint]
        Active constraints (used when building the MDD).
    mdd_cache : dict
        The per-node MDD cache; updated in-place on cache miss.

    Returns
    -------
    dict[int, set[tuple[int,int]]]
        The MDD layers for the agent at the given cost.
    """

    if key not in mdd_cache:
        mdd_cache[key] = build_mdd(agent_idx, cost, initial_state, constraints)
    return mdd_cache[key]



def _classify_individual_conflict(
    conflict: Conflict,
    solution: dict[int, list[State] | None],
    initial_state: State,
    constraints: frozenset[Constraint],
    mdd_cache: dict[tuple[int, int], dict[int, set[tuple[int, int]]]],
) -> int:
    """
    Classify a conflict between two singleton agents using MDD width.

    For a vertex conflict at time t:
      - Width of mdd_i[t] == 1 means agent i is forced to that cell.

    For an edge/follow conflict at time t:
      - |transitions in mdd_i at t-1| == 1 means agent i is forced to
        make that exact move.

    Parameters
    ----------
    conflict : Conflict
        The conflict to classify.
    solution : dict[int, list[State] | None]
        Current per-agent paths.
    initial_state : State
        Root state of the search.
    constraints : frozenset[Constraint]
        Active constraints at this CT node.
    mdd_cache : dict
        Per-node MDD cache (shared with the caller, updated in-place).

    Returns
    -------
    int
        CARDINAL, SEMI_CARDINAL, or NON_CARDINAL.
    """

    ai, aj = conflict.agent_i, conflict.agent_j
    cost_i = len(solution[ai]) - 1
    cost_j = len(solution[aj]) - 1
    t = conflict.timestep

    try:
        mdd_i = _get_or_build_mdd((ai, cost_i), ai, cost_i, initial_state, constraints, mdd_cache)
        mdd_j = _get_or_build_mdd((aj, cost_j), aj, cost_j, initial_state, constraints, mdd_cache)
    except Exception:
        return NON_CARDINAL

    if conflict.kind == "vertex":
        wi = len(mdd_i.get(t, set()))
        wj = len(mdd_j.get(t, set()))
        if wi == 1 and wj == 1:
            return CARDINAL
        if wi == 1 or wj == 1:
            return SEMI_CARDINAL
        return NON_CARDINAL
    ti_trans = mdd_transitions(mdd_i, t - 1)
    tj_trans = mdd_transitions(mdd_j, t - 1)
    fi = len(ti_trans) == 1
    fj = len(tj_trans) == 1
    if fi and fj:
        return CARDINAL
    if fi or fj:
        return SEMI_CARDINAL
    return NON_CARDINAL



def classify(
    conflict: Conflict,
    solution: dict[int, list[State] | None],
    initial_state: State,
    constraints: frozenset[Constraint],
    groups: tuple[tuple[int, ...], ...],
    mdd_cache: dict[tuple[int, int], dict[int, set[tuple[int, int]]]],
) -> int:
    """
    Classify a conflict as CARDINAL, SEMI_CARDINAL, or NON_CARDINAL.

    Dispatches to the appropriate strategy:
      - If either involved agent belongs to a meta-agent group (size > 1),
        use _classify_via_children (generate-both-children approach).
      - Otherwise, use _classify_individual_conflict (fast MDD-width check).

    If either agent has no solution (path is None), returns NON_CARDINAL
    conservatively.

    Parameters
    ----------
    conflict : Conflict
        The conflict to classify.
    solution : dict[int, list[State] | None]
        Current per-agent paths.
    initial_state : State
        Root state of the search.
    constraints : frozenset[Constraint]
        Active constraints at the current CT node.
    groups : tuple[tuple[int,...],...]
        Current agent groupings (MA-CBS meta-agents).
    mdd_cache : dict
        Per-node MDD cache; updated in-place on cache miss.

    Returns
    -------
    int
        CARDINAL (0), SEMI_CARDINAL (1), or NON_CARDINAL (2).
    """

    from searchclient.icbs_groups import find_group

    ai, aj = conflict.agent_i, conflict.agent_j
    if solution.get(ai) is None or solution.get(aj) is None:
        return NON_CARDINAL

    group_i = find_group(groups, ai)
    group_j = find_group(groups, aj)
    if len(group_i) > 1 or len(group_j) > 1 or conflict.constraint_sets is not None:
        return _classify_via_children(conflict, solution, initial_state, constraints, groups)

    if conflict.kind not in {"vertex", "edge", "follow"}:
        return _classify_via_children(conflict, solution, initial_state, constraints, groups)

    return _classify_individual_conflict(conflict, solution, initial_state, constraints, mdd_cache)
