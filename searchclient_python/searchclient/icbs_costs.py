"""Cost and path helpers for ICBS solutions."""

from __future__ import annotations

import sys

from searchclient.state import State  # noqa: E402


def path_length(path: list[State] | None) -> int:
    """Return the number of actions in a path, or 0 when missing."""

    if path is None:
        return 0
    return len(path) - 1


def path_length_or_none(path: list[State] | None) -> int | None:
    """Return the number of actions in a path, or None when missing."""

    if path is None:
        return None
    return len(path) - 1


def node_cost(solution: dict[int, list[State] | None]) -> int:
    """
    Compute the sum-of-costs for a complete solution.

    Each agent contributes (path_length - 1) to the total cost.
    An agent whose path is None (unsolvable) contributes a large
    penalty (10 000) so that infeasible nodes sort to the back of
    the open list.

    Parameters
    ----------
    solution : dict[int, list[State] | None]
        Mapping from agent index to its path (list of States) or None.

    Returns
    -------
    int
        The total sum-of-costs.
    """

    total = 0
    for p in solution.values():
        if p is None:
            total += 10000
        else:
            total += len(p) - 1
    return total



def state_at(path: list[State], t: int) -> State:
    """
    Return the State at timestep t along a path, clamping to the last
    state if t exceeds the path length (agent has already reached its goal
    and stays put).

    Parameters
    ----------
    path : list[State]
        The agent's path as a sequence of States.
    t : int
        The requested timestep.

    Returns
    -------
    State
        The state at time min(t, len(path) - 1).
    """

    return path[min(t, len(path) - 1)]



def agent_pos(path: list[State], agent_idx: int, t: int) -> tuple[int, int]:
    """
    Return the (row, col) position of agent_idx at timestep t along its path.

    Uses state_at for safe clamped access so agents that have already
    finished are treated as stationary at their goal cell.

    Parameters
    ----------
    path : list[State]
        The agent's path as a sequence of States.
    agent_idx : int
        The agent whose position is requested.
    t : int
        The requested timestep.

    Returns
    -------
    tuple[int, int]
        (row, col) of the agent at time t.
    """

    s = state_at(path, t)
    return s.agent_rows[agent_idx], s.agent_cols[agent_idx]
