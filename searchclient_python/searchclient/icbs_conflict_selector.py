"""Selects which ICBS conflict to branch on next."""

from __future__ import annotations

import sys
from collections import defaultdict

from searchclient.state import State
from searchclient.icbs_lowlevel_api import Constraint
from searchclient.icbs_types import Conflict
from searchclient.icbs_conflict_classifier import classify, CARDINAL, NON_CARDINAL



def _sort_conflicts_by_participation(conflicts: list[Conflict]) -> list[Conflict]:
    """
    Sort conflicts so that agent pairs with the highest total conflict
    participation come first.

    For each conflict, participation[agent] is incremented.  Conflicts are
    then sorted in descending order of the sum of both agents' participation
    counts.  This heuristic (paper footnote 5) tends to surface cardinal
    conflicts faster, reducing the number of MDD builds needed.

    Parameters
    ----------
    conflicts : list[Conflict]
        The unsorted list of detected conflicts.

    Returns
    -------
    list[Conflict]
        A new list sorted by descending combined participation count.
    """

    participation: dict[int, int] = defaultdict(int)
    for c in conflicts:
        participation[c.agent_i] += 1
        participation[c.agent_j] += 1
    return sorted(conflicts, key=lambda c: -(participation[c.agent_i] + participation[c.agent_j]))



def best_conflict(
    conflicts: list[Conflict],
    solution: dict[int, list[State] | None],
    initial_state: State,
    constraints: frozenset[Constraint],
    groups: tuple[tuple[int, ...], ...],
    mdd_cache: dict[tuple[int, int], dict[int, set[tuple[int, int]]]],
) -> tuple[Conflict, int]:
    """
    Select the highest-priority conflict from the given list.

    Iterates over conflicts in participation-sorted order and classifies
    each one.  Returns as soon as a CARDINAL conflict is found (since no
    higher priority exists).  Otherwise returns the best non-cardinal or
    semi-cardinal conflict found.

    Parameters
    ----------
    conflicts : list[Conflict]
        All conflicts detected at the current CT node.
    solution : dict[int, list[State] | None]
        Current per-agent paths.
    initial_state : State
        Root state of the search.
    constraints : frozenset[Constraint]
        Active constraints at this CT node.
    groups : tuple[tuple[int,...],...]
        Current agent groupings (MA-CBS meta-agents).
    mdd_cache : dict
        Per-node MDD cache; may be updated as MDDs are built.

    Returns
    -------
    tuple[Conflict, int]
        (best_conflict, conflict_type) where conflict_type is one of
        CARDINAL (0), SEMI_CARDINAL (1), or NON_CARDINAL (2).
    """

    ordered = _sort_conflicts_by_participation(conflicts)

    best = ordered[0]
    best_type = NON_CARDINAL
    for c in ordered:
        ct = classify(c, solution, initial_state, constraints, groups, mdd_cache)
        if ct < best_type:
            best = c
            best_type = ct
        if best_type == CARDINAL:
            break  # Cannot improve further

    return best, best_type
