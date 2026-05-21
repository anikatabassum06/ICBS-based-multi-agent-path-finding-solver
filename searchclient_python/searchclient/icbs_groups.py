"""Group helpers for MA-CBS merges and replanning."""

from __future__ import annotations

import sys

from searchclient.state import State
from searchclient.icbs_lowlevel_api import Constraint, build_cat, low_level_single, joint_low_level_group



def find_group(groups: tuple[tuple[int, ...], ...], agent: int) -> tuple[int, ...]:
    """
    Return the group tuple that contains `agent`.

    Parameters
    ----------
    groups : tuple[tuple[int,...],...]
        The current group partition — a tuple of non-overlapping agent
        index tuples that together cover all agents.
    agent : int
        The agent index to look up.

    Returns
    -------
    tuple[int, ...]
        The group containing `agent`.

    Raises
    ------
    KeyError
        If `agent` is not found in any group (should never happen in a
        correctly maintained partition).
    """

    for g in groups:
        if agent in g:
            return g
    raise KeyError(agent)



def merge_groups(
    groups: tuple[tuple[int, ...], ...], a: int, b: int
) -> tuple[tuple[int, ...], ...]:
    """
    Merge the groups of agents `a` and `b` into a single meta-agent group.

    If `a` and `b` already belong to the same group, the partition is
    returned unchanged.  Otherwise, the two groups are removed and replaced
    by their sorted union.  The resulting partition is kept sorted for
    deterministic behaviour.

    Parameters
    ----------
    groups : tuple[tuple[int,...],...]
        Current group partition.
    a : int
        First agent index.
    b : int
        Second agent index.

    Returns
    -------
    tuple[tuple[int,...],...]
        Updated partition with the two groups merged.
    """

    ga = find_group(groups, a)
    gb = find_group(groups, b)
    if ga == gb:
        return groups
    merged = tuple(sorted(set(ga) | set(gb)))
    out = [g for g in groups if g not in (ga, gb)]
    out.append(merged)
    out.sort()
    return tuple(out)



def plan_group(
    group: tuple[int, ...],
    initial_state: State,
    constraints: frozenset[Constraint],
    solution: dict[int, list[State] | None],
    deadline: float | None = None,
) -> dict[int, list[State] | None] | None:
    """
    Run the low-level planner for all agents in `group`.

    For singleton groups (size 1) the fast single-agent constrained A*
    planner is used.  For meta-agent groups (size > 1) the joint
    low-level planner is used, which searches the joint state space of
    the entire group simultaneously.

    A conflict-avoidance table (CAT) is built from all agents *outside*
    the group so the planner gently prefers paths that avoid collisions
    with agents it is not directly planning for.

    Parameters
    ----------
    group : tuple[int, ...]
        The agent indices in this meta-agent group.
    initial_state : State
        Root state of the search.
    constraints : frozenset[Constraint]
        All constraints active at the current CT node.
    solution : dict[int, list[State] | None]
        The current solution for all agents (used to build the CAT).

    Returns
    -------
    dict[int, list[State] | None] | None
        Mapping from agent index → new path for each agent in the group,
        or None if the group is unsolvable under the given constraints.
    """

    cat = build_cat(solution, set(group))
    if len(group) == 1:
        a = group[0]
        p = low_level_single(a, initial_state, constraints, cat, deadline=deadline)
        if p is None:
            return None
        return {a: p}
    joint_path = joint_low_level_group(group, initial_state, constraints, cat, deadline=deadline)
    if joint_path is None:
        return None
    return {a: joint_path for a in group}
