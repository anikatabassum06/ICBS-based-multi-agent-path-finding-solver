"""Independence detection for ICBS agent grouping."""

from __future__ import annotations

import sys
import time

from searchclient.state import State
from searchclient.icbs_lowlevel_api import Constraint, low_level_single
from searchclient.icbs_costs import agent_pos
from searchclient.icbs_conflict_detector import _pair_has_execution_conflict

ID_SINGLE_AGENT_PROBE_BUDGET = 2.0



def _paths_conflict(path_i: list[State], ai: int, path_j: list[State], aj: int) -> bool:
    """
    Return True if the two individually-planned paths cannot be executed
    together at any timestep.

    This is an unconstrained check — it does not consider any CT
    constraints.  It is used only during ID pre-processing to decide
    whether two agents need to be placed in the same independence group.

    Parameters
    ----------
    path_i : list[State]
        Path of agent ai.
    ai : int
        Index of agent i.
    path_j : list[State]
        Path of agent aj.
    aj : int
        Index of agent j.

    Returns
    -------
    bool
        True if the paths conflict (vertex or swap), False otherwise.
    """

    horizon = max(len(path_i), len(path_j)) - 1
    for t in range(max(0, horizon)):
        if _pair_has_execution_conflict(path_i, ai, path_j, aj, t):
            return True
    return False



def _plan_all_agents_independently(
    initial_state: State, num_agents: int
) -> dict[int, list[State] | None]:
    """
    Plan each agent independently (no constraints, no CAT) using the
    single-agent constrained A* planner.

    The resulting paths are optimal for each agent in isolation and are
    used to determine which agents can potentially collide.

    Parameters
    ----------
    initial_state : State
        Root state of the search.
    num_agents : int
        Total number of agents.

    Returns
    -------
    dict[int, list[State] | None]
        Mapping from agent index → individual optimal path (or None if
        the agent has no solution even in isolation).
    """

    ind_paths: dict[int, list[State] | None] = {}
    for a in range(num_agents):
        ind_paths[a] = low_level_single(
            a,
            initial_state,
            frozenset(),
            {},
            deadline=time.perf_counter() + ID_SINGLE_AGENT_PROBE_BUDGET,
        )
    return ind_paths



def _build_conflict_graph(
    num_agents: int, ind_paths: dict[int, list[State] | None]
) -> dict[int, set[int]]:
    """
    Build an undirected conflict graph over agents.

    An edge (ai, aj) exists when:
      - Either agent has no individual path (conservative: assume dependent), OR
      - Their individual paths conflict (_paths_conflict returns True).

    Parameters
    ----------
    num_agents : int
        Total number of agents.
    ind_paths : dict[int, list[State] | None]
        Individual optimal paths computed by _plan_all_agents_independently.

    Returns
    -------
    dict[int, set[int]]
        Adjacency list of the conflict graph.  conflict_graph[a] is the
        set of agents that conflict with agent a.
    """

    conflict_graph: dict[int, set[int]] = {a: set() for a in range(num_agents)}
    for ai in range(num_agents):
        for aj in range(ai + 1, num_agents):
            pi = ind_paths.get(ai)
            pj = ind_paths.get(aj)
            if pi is None or pj is None:
                # Cannot determine independence — keep them together
                conflict_graph[ai].add(aj)
                conflict_graph[aj].add(ai)
                continue
            if _paths_conflict(pi, ai, pj, aj):
                conflict_graph[ai].add(aj)
                conflict_graph[aj].add(ai)
    return conflict_graph



def _connected_components(
    num_agents: int, conflict_graph: dict[int, set[int]]
) -> list[tuple[int, ...]]:
    """
    Compute connected components of the conflict graph via iterative DFS.

    Each connected component is one independence group — agents within the
    same component may interact and must be solved together by ICBS.
    Agents in different components can be solved independently.

    Parameters
    ----------
    num_agents : int
        Total number of agents (nodes in the graph).
    conflict_graph : dict[int, set[int]]
        Adjacency list of the conflict graph.

    Returns
    -------
    list[tuple[int, ...]]
        List of groups, each group being a sorted tuple of agent indices.
    """

    visited: set[int] = set()
    groups: list[tuple[int, ...]] = []
    for start in range(num_agents):
        if start in visited:
            continue
        comp: list[int] = []
        stack = [start]
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            comp.append(node)
            stack.extend(conflict_graph[node] - visited)
        groups.append(tuple(sorted(comp)))
    return groups



def _id_groups(
    initial_state: State, num_agents: int
) -> tuple[list[tuple[int, ...]], dict[int, list[State] | None]]:
    """
    Run full Independence Detection pre-processing.

    Steps:
      1. Plan every agent individually ignoring all others.
      2. Build the conflict graph from pairwise path comparisons.
      3. Extract connected components as the independence groups.

    Parameters
    ----------
    initial_state : State
        Root state of the search.
    num_agents : int
        Total number of agents.

    Returns
    -------
    tuple[list[tuple[int,...]], dict[int, list[State] | None]]
        - groups      : list of independence groups (sorted tuples of agent
                        indices).  Agents in different groups never interact
                        and are solved separately.
        - ind_paths   : the individual paths computed in step 1 (returned
                        so the caller can reuse them if desired).
    """

    ind_paths = _plan_all_agents_independently(initial_state, num_agents)
    conflict_graph = _build_conflict_graph(num_agents, ind_paths)
    groups = _connected_components(num_agents, conflict_graph)
    return groups, ind_paths
