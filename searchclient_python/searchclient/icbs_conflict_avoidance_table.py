"""Builds CAT penalties for low-level ICBS search."""

from __future__ import annotations

import sys

from searchclient.state import State



def build_cat(
    solution: dict[int, list[State] | None],
    ignore_agents: set[int],
) -> dict[tuple[int, int, int], int]:
    """
    Build a Conflict-Avoidance Table from the current solution.

    For every agent *not* in `ignore_agents`, each cell it occupies at
    each timestep is recorded in the table.  The last state of each path
    is also extended 50 steps into the future to account for agents that
    have already reached their goal and are waiting.

    The resulting table is passed to the low-level planner so it can
    add a soft penalty for visiting cells already claimed by other agents,
    breaking ties in favour of less-conflicting paths.

    Parameters
    ----------
    solution : dict[int, list[State] | None]
        Current per-agent paths.  Agents with None paths are skipped.
    ignore_agents : set[int]
        Agents to exclude from the table (typically the group currently
        being re-planned).

    Returns
    -------
    dict[tuple[int, int, int], int]
        Mapping (row, col, timestep) → number of other agents at that
        cell at that time.
    """

    cat: dict[tuple[int, int, int], int] = {}
    for agent, path in solution.items():
        if agent in ignore_agents or path is None:
            continue
        for t, s in enumerate(path):
            r = s.agent_rows[agent]
            c = s.agent_cols[agent]
            cat[(r, c, t)] = cat.get((r, c, t), 0) + 1
        last = path[-1]
        r = last.agent_rows[agent]
        c = last.agent_cols[agent]
        for extra_t in range(len(path), len(path) + 50):
            cat[(r, c, extra_t)] = cat.get((r, c, extra_t), 0) + 1
    return cat
