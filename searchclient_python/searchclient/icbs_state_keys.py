"""State keys and constraint checks for low-level ICBS search."""

from __future__ import annotations

from searchclient.state import State
from searchclient.icbs_constraints import Constraint

def _single_key(state: State, agent_idx: int, t: int) -> tuple:
    """
    Compute a hashable identity key for a state in single-agent A*.

    The key captures only what is relevant to this agent's planning:
      - The agent's own (row, col) position.
      - The positions and labels of own-colour boxes only.
        Foreign boxes are invisible to the low-level planner.
      - The current timestep t (needed for time-indexed constraints).

    Parameters
    ----------
    state : State
        The state to identify.
    agent_idx : int
        The agent whose position is included in the key.
    t : int
        Current timestep.

    Returns
    -------
    tuple
        Hashable key uniquely identifying this (state, time) pair for
        this agent.
    """

    agent_color = State.agent_colors[agent_idx]
    own_boxes = tuple(
        (r, c, state.boxes[r][c])
        for r in range(len(state.boxes))
        for c in range(len(state.boxes[r]))
        if state.boxes[r][c]
        and State.box_colors[ord(state.boxes[r][c]) - ord("A")] == agent_color
    )
    return (state.agent_rows[agent_idx], state.agent_cols[agent_idx], own_boxes, t)


def _normalize_timestep(t: int, horizon: int) -> int:
    """
    Collapse all timesteps after `horizon` to a single equivalence class.

    Once all time-indexed hard constraints for an agent have expired, the
    low-level search no longer needs to distinguish "same spatial state at
    time 40" from "same spatial state at time 41". Without this saturation,
    impossible searches can wait forever by generating unbounded NoOp states.
    """

    return min(t, horizon)


def _constraint_horizon(
    constraints: frozenset[Constraint],
    agent_ids: set[int],
) -> int:
    """
    Return the latest hard-constraint timestep relevant to `agent_ids`.
    """

    return max((c.timestep for c in constraints if c.agent_idx in agent_ids), default=0)



def _violates_clear(
    new_state: State,
    new_t: int,
    clear_forbidden: list[tuple[int, int, int]],
) -> bool:
    """
    Return True if any "clear" constraint is violated at timestep new_t.

    A "clear" constraint (row, col, t0) requires that tile (row, col) be
    free of boxes for all timesteps >= t0.

    Parameters
    ----------
    new_state : State
        The state after applying the action being considered.
    new_t : int
        The timestep of new_state.
    clear_forbidden : list[tuple[int, int, int]]
        List of (row, col, t0) clear constraints active for this agent.

    Returns
    -------
    bool
        True if any clear constraint is violated by a box.
    """

    for row, col, t0 in clear_forbidden:
        if new_t >= t0 and new_state.boxes[row][col]:
            return True
    return False


def _violates_box_vertex(
    new_state: State,
    new_t: int,
    box_vertex_forbidden: list[tuple[int, int, int]],
) -> bool:
    """
    Return True if any exact-time box occupancy constraint is violated.

    A "box_vertex" constraint (row, col, t0) requires that tile (row, col)
    contain no box exactly at timestep t0.
    """

    for row, col, t0 in box_vertex_forbidden:
        if new_t == t0 and new_state.boxes[row][col]:
            return True
    return False
