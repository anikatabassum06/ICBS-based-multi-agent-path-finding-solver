"""Builds decision diagrams used in ICBS conflict classification."""

from __future__ import annotations

import sys

from searchclient.state import State
from searchclient.icbs_lowlevel_api import Constraint, bfs



def _build_mdd_forward_layers(
    agent_idx: int,
    cost: int,
    start: tuple[int, int],
    vertex_forbidden: set[tuple[int, int, int]],
    edge_forbidden: set[tuple[int, int, int, int, int]],
) -> dict[int, set[tuple[int, int]]]:
    """
    Expand the MDD layer-by-layer from `start` up to depth `cost`.

    At each depth t, a cell (nr, nc) is added to layer t+1 only if:
      - It is within the grid and not a wall.
      - It does not appear in vertex_forbidden at time t+1.
      - The move (r,c) → (nr,nc) at time t+1 is not in edge_forbidden.

    NoOp (wait in place) is represented by the self-edge (r,c) → (r,c).

    Parameters
    ----------
    agent_idx : int
        Index of the agent (used only for logging context).
    cost : int
        The target path cost (number of actions).
    start : tuple[int, int]
        Starting cell (row, col) of the agent.
    vertex_forbidden : set[tuple[int, int, int]]
        Set of (row, col, timestep) tuples forbidden for this agent.
    edge_forbidden : set[tuple[int, int, int, int, int]]
        Set of (r, c, nr, nc, timestep) tuples forbidden for this agent.

    Returns
    -------
    dict[int, set[tuple[int, int]]]
        Mapping depth → set of reachable cells (before backward pruning).
    """
    layers: dict[int, set[tuple[int, int]]] = {0: {start}}
    for t in range(cost):
        curr = layers.get(t, set())
        nxt: set[tuple[int, int]] = set()
        for r, c in curr:
            for nr, nc in [(r, c), (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]:
                if not (0 <= nr < len(State.walls) and 0 <= nc < len(State.walls[0])):
                    continue
                if State.walls[nr][nc]:
                    continue
                if (nr, nc, t + 1) in vertex_forbidden:
                    continue
                if (r, c, nr, nc, t + 1) in edge_forbidden:
                    continue
                nxt.add((nr, nc))
        layers[t + 1] = nxt
    return layers



def _prune_mdd_backward(
    layers: dict[int, set[tuple[int, int]]],
    cost: int,
    d_goal: list[list[int]],
) -> dict[int, set[tuple[int, int]]]:
    """
    Remove cells from each MDD layer that cannot reach the goal within
    the remaining budget.

    A cell (r, c) at depth t is kept only if d_goal[r][c] ≤ (cost - t),
    i.e. the BFS distance from (r,c) to the goal is achievable in the
    remaining steps.

    Parameters
    ----------
    layers : dict[int, set[tuple[int, int]]]
        Forward MDD layers produced by _build_mdd_forward_layers.
        Modified in-place.
    cost : int
        Target path cost.
    d_goal : list[list[int]]
        Grid of BFS distances from the agent's goal cell (walls-only BFS).

    Returns
    -------
    dict[int, set[tuple[int, int]]]
        The pruned layers (same object, modified in-place).
    """
    for t in range(cost + 1):
        remain = cost - t
        layers[t] = {(r, c) for (r, c) in layers.get(t, set()) if d_goal[r][c] <= remain}
    return layers

def build_mdd(
    agent_idx: int,
    cost: int,
    initial_state: State,
    constraints: frozenset[Constraint],
) -> dict[int, set[tuple[int, int]]]:
    """
    Build the complete MDD for a single agent at a given cost.

    Steps:
      1. Locate the agent's start position from initial_state.
      2. Locate the agent's goal cell from State.goals.
         If no goal exists, every cell is trivially reachable → return
         a dict where every layer contains just {start}.
      3. Extract this agent's vertex/edge forbidden sets from constraints.
      4. Forward BFS layer expansion (_build_mdd_forward_layers).
      5. Backward goal-reachability pruning (_prune_mdd_backward).

    Parameters
    ----------
    agent_idx : int
        Index of the agent.
    cost : int
        The path cost for which the MDD is built.
    initial_state : State
        The root state of the search (gives starting positions).
    constraints : frozenset[Constraint]
        All constraints active at the current CT node.

    Returns
    -------
    dict[int, set[tuple[int, int]]]
        MDD: mapping depth t → set of valid cells at that depth.
    """
    start = (initial_state.agent_rows[agent_idx], initial_state.agent_cols[agent_idx])
    goal: tuple[int, int] | None = None
    for row in range(len(State.goals)):
        for col in range(len(State.goals[row])):
            if State.goals[row][col] == str(agent_idx):
                goal = (row, col)
                break
        if goal is not None:
            break
    if goal is None:
        return {t: {start} for t in range(cost + 1)}
    vertex_forbidden: set[tuple[int, int, int]] = set()
    edge_forbidden: set[tuple[int, int, int, int, int]] = set()
    for c in constraints:
        if c.agent_idx != agent_idx:
            continue
        if c.kind == "vertex":
            vertex_forbidden.add((c.row, c.col, c.timestep))
        elif c.kind == "edge" and c.row2 is not None and c.col2 is not None:
            edge_forbidden.add((c.row, c.col, c.row2, c.col2, c.timestep))

    layers = _build_mdd_forward_layers(agent_idx, cost, start, vertex_forbidden, edge_forbidden)
    d_goal = bfs(goal[0], goal[1])
    layers = _prune_mdd_backward(layers, cost, d_goal)
    return layers



def mdd_transitions(
    mdd: dict[int, set[tuple[int, int]]], t: int
) -> set[tuple[tuple[int, int], tuple[int, int]]]:
    """
    Enumerate all valid (from_cell, to_cell) transitions in the MDD
    between depth t and depth t+1.

    A transition (r,c) → (nr,nc) is valid when:
      - (r,c)  ∈ mdd[t]
      - (nr,nc) ∈ mdd[t+1]
      - (nr,nc) is a neighbour of (r,c) or equal to it (wait/NoOp)

    Used by the conflict classifier to measure transition cardinality:
    if |transitions| == 1, the agent is forced onto a single move at
    this timestep and the conflict is at least semi-cardinal.

    Parameters
    ----------
    mdd : dict[int, set[tuple[int, int]]]
        The MDD for one agent.
    t : int
        The 'from' depth.

    Returns
    -------
    set[tuple[tuple[int,int], tuple[int,int]]]
        Set of valid (from, to) cell-pair transitions at depth t.
    """
    curr = mdd.get(t, set())
    nxt = mdd.get(t + 1, set())
    trans = set()
    for r, c in curr:
        for nr, nc in [(r, c), (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]:
            if (nr, nc) in nxt:
                trans.add(((r, c), (nr, nc)))
    return trans
