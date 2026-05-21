"""Constraint-tree updates for ICBS."""

from __future__ import annotations

import sys
import heapq
import time

from searchclient.state import State
from searchclient.icbs_lowlevel_api import Constraint, low_level_single
from searchclient.icbs_types import Conflict, CTNode
from searchclient.icbs_costs import node_cost, path_length
from searchclient.icbs_conflict_detector import detect_all
from searchclient.icbs_groups import find_group, merge_groups, plan_group
from searchclient.icbs_conflict_classifier import CARDINAL

DEPENDENCY_MERGE_ENABLED = False

ENABLE_BYPASS = True
MERGE_THRESHOLD = 25
DEPENDENCY_MERGE_THRESHOLD = 5
MAX_META_AGENT_SIZE = 2
ROOT_SINGLE_AGENT_PROBE_BUDGET = 2.0
ROOT_PAIR_PROBE_BUDGET = 10.0



def _count_conflicts(
    solution: dict[int, list[State] | None],
    num_agents: int,
    initial_state: State | None = None,
) -> int:
    """
    Count the total number of conflicts in a solution.

    Delegates to detect_all and returns the length of the result.

    Parameters
    ----------
    solution : dict[int, list[State] | None]
        Current per-agent paths.
    num_agents : int
        Total number of agents.

    Returns
    -------
    int
        Total number of detected conflicts.
    """

    return len(detect_all(solution, num_agents, initial_state))



def _build_initial_group_solution(
    group: tuple[int, ...],
    initial_state: State,
) -> tuple[tuple[tuple[int, ...], ...], dict[int, list[State] | None]]:
    """
    Build the initial (unconstrained) solution for a group of agents.

    Each agent is planned individually with no constraints and no CAT.
    This forms the root CT node solution before any conflicts have been
    resolved.

    Parameters
    ----------
    group : tuple[int, ...]
        The agent indices in this group.
    initial_state : State
        Root state of the search.

    Returns
    -------
    tuple[tuple[tuple[int, ...], ...], dict[int, list[State] | None]]
        Root MA-CBS groups together with the unconstrained solution.
    """

    ct_groups = tuple((a,) for a in group)
    group_solution: dict[int, list[State] | None] = {}
    for a in group:
        p = low_level_single(
            a,
            initial_state,
            frozenset(),
            {},
            deadline=time.perf_counter() + ROOT_SINGLE_AGENT_PROBE_BUDGET,
        )
        group_solution[a] = p

    # If some agent is unsolvable in isolation, first probe small cooperative
    # pairs before escalating to a full-group joint search.
    if len(group) > 1 and any(path is None for path in group_solution.values()):
        remaining_unsolved = {a for a, path in group_solution.items() if path is None}
        while remaining_unsolved:
            agent = min(remaining_unsolved)
            candidates = [
                other for other in group
                if other != agent and find_group(ct_groups, other) != find_group(ct_groups, agent)
            ]
            candidates.sort(key=lambda other: (
                group_solution[other] is None,
                path_length(group_solution.get(other)),
                other,
            ))

            best_pair: tuple[int, int] | None = None
            best_pair_solution: dict[int, list[State] | None] | None = None
            best_pair_cost: int | None = None

            for other in candidates:
                pair_group = tuple(sorted((agent, other)))
                pair_solution = plan_group(
                    pair_group,
                    initial_state,
                    frozenset(),
                    {},
                    deadline=time.perf_counter() + ROOT_PAIR_PROBE_BUDGET,
                )
                if pair_solution is None:
                    continue
                pair_cost = node_cost(pair_solution)
                if best_pair_cost is None or pair_cost < best_pair_cost:
                    best_pair = pair_group
                    best_pair_solution = pair_solution
                    best_pair_cost = pair_cost

            if best_pair is None or best_pair_solution is None:
                break

            ct_groups = merge_groups(ct_groups, best_pair[0], best_pair[1])
            group_solution.update(best_pair_solution)
            remaining_unsolved -= set(best_pair)

        if all(path is not None for path in group_solution.values()):
            print(
                "ICBS/MA-CBS: root pair groups "
                + ", ".join(str(g) for g in ct_groups),
                file=sys.stderr,
                flush=True,
            )
            return ct_groups, group_solution

        joint_solution = plan_group(
            group,
            initial_state,
            frozenset(),
            {},
            deadline=time.perf_counter() + ROOT_PAIR_PROBE_BUDGET,
        )
        if joint_solution is not None:
            return (group,), joint_solution

    if len(group) > 1 and all(path is not None for path in group_solution.values()):
        conflicts = detect_all(group_solution, max(group) + 1, initial_state)
        corridor_pairs: list[tuple[int, int]] = []
        seen_pairs: set[tuple[int, int]] = set()
        for conflict in conflicts:
            if conflict.kind != "corridor":
                continue
            pair = tuple(sorted((conflict.agent_i, conflict.agent_j)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            corridor_pairs.append(pair)

        for ai, aj in corridor_pairs:
            merged_groups = merge_groups(ct_groups, ai, aj)
            if len(find_group(merged_groups, ai)) > MAX_META_AGENT_SIZE:
                continue
            ct_groups = merged_groups

        if ct_groups != tuple((a,) for a in group):
            merged_solution: dict[int, list[State] | None] = {}
            feasible = True
            for merged_group in ct_groups:
                res = plan_group(merged_group, initial_state, frozenset(), merged_solution)
                if res is None:
                    feasible = False
                    break
                merged_solution.update(res)
            if feasible:
                print(
                    "ICBS/MA-CBS: root pre-merge groups "
                    + ", ".join(str(g) for g in ct_groups),
                    file=sys.stderr,
                    flush=True,
                )
                return ct_groups, merged_solution

    return ct_groups, group_solution



def _try_bypass(
    node_solution: dict[int, list[State] | None],
    conflict: Conflict,
    initial_state: State,
    constraints: frozenset[Constraint],
    groups: tuple[tuple[int, ...], ...],
    num_agents: int,
    nc_before: int,
) -> dict[int, list[State] | None] | None:
    """
    Attempt to find a *helpful bypass* for the given conflict.

    A bypass is helpful when:
      1. The new path for the re-planned agent resolves the conflict.
      2. The total solution cost does not increase (cost-neutral).
      3. The total number of conflicts strictly decreases.

    If such a bypass is found, the updated solution is returned and the
    node should be re-inserted into OPEN rather than split.

    Parameters
    ----------
    node_solution : dict[int, list[State] | None]
        Current solution at this CT node.
    conflict : Conflict
        The conflict we are trying to bypass.
    initial_state : State
        Root state of the search.
    constraints : frozenset[Constraint]
        Active constraints at this CT node.
    groups : tuple[tuple[int,...],...]
        Current agent groupings.
    num_agents : int
        Total number of agents (used for conflict counting).
    nc_before : int
        Number of conflicts before the bypass attempt.

    Returns
    -------
    dict[int, list[State] | None] | None
        Updated solution if a helpful bypass was found, else None.
    """

    for branch in conflict.branches():
        branch_set = set(branch)
        child_constraints = frozenset(set(constraints) | branch_set)
        child_solution = dict(node_solution)
        replanned_groups = {find_group(groups, constraint.agent_idx) for constraint in branch}
        for replanned_group in sorted(replanned_groups):
            res = plan_group(replanned_group, initial_state, child_constraints, child_solution)
            if res is None:
                child_solution = None
                break
            child_solution.update(res)
        if child_solution is None:
            continue
        old_cost = sum(len(p) - 1 for p in node_solution.values() if p is not None)
        new_cost = sum(len(p) - 1 for p in child_solution.values() if p is not None)
        if new_cost > old_cost:
            continue
        remaining = detect_all(child_solution, num_agents, initial_state)
        still_has = any(
            c.agent_i == conflict.agent_i and c.agent_j == conflict.agent_j
            and c.timestep == conflict.timestep and c.kind == conflict.kind
            for c in remaining
        )
        if still_has:
            continue
        if len(remaining) < nc_before:
            return child_solution

    return None



def _handle_bypass(
    node: CTNode,
    conflict: Conflict,
    ctype: int,
    initial_state: State,
    group: tuple[int, ...],
    open_list: list,
    tie: int,
) -> tuple[bool, int]:
    """
    Attempt a bypass for a non-cardinal conflict and push the result
    back onto the open list if successful.

    When bypass succeeds the updated node is pushed with the same cost
    (cost-neutral) so it will be expanded next, effectively implementing
    the 'immediate-expand' bypass described in the paper.  The MDD cache
    is invalidated for any re-planned agents.

    Parameters
    ----------
    node : CTNode
        The current CT node being processed.
    conflict : Conflict
        The selected conflict (non-cardinal).
    ctype : int
        The conflict type (should be SEMI_CARDINAL or NON_CARDINAL).
    initial_state : State
        Root state of the search.
    group : tuple[int, ...]
        The agent group being solved.
    open_list : list
        The heapq open list; updated in-place if bypass succeeds.
    tie : int
        Current tie-breaking counter.

    Returns
    -------
    tuple[bool, int]
        (bypassed, new_tie) — True if a bypass was applied.
    """

    nc_before = len(detect_all(node.solution, max(group) + 1, initial_state))
    bypass_sol = _try_bypass(
        node.solution, conflict, initial_state,
        node.constraints, node.groups,
        max(group) + 1, nc_before,
    )
    if bypass_sol is not None:
        tie += 1
        new_cache = dict(node.mdd_cache)
        for a in group:
            old_len = path_length(node.solution.get(a))
            new_len = path_length(bypass_sol.get(a))
            if old_len != new_len:
                new_cache.pop((a, old_len), None)
        heapq.heappush(open_list, CTNode(
            node_cost(bypass_sol), tie,
            node.constraints, bypass_sol,
            node.groups, node.merge_counts, new_cache,
        ))
        return True, tie
    return False, tie


def _force_merge_and_restart(
    node: CTNode,
    a: int,
    b: int,
    initial_state: State,
    open_list: list,
    tie: int,
) -> tuple[bool, int]:
    """
    Force an immediate merge-and-restart for a pair of agents.

    This is used for dependency conflicts: a blocked singleton path cannot be
    repaired by ordinary CBS splitting because the blocker is a foreign box,
    not just another agent's position at a particular time.
    """

    if find_group(node.groups, a) == find_group(node.groups, b):
        return False, tie

    new_groups = merge_groups(node.groups, a, b)
    merged_group = find_group(new_groups, a)
    if len(merged_group) > MAX_META_AGENT_SIZE:
        return False, tie
    print(
        f"ICBS/MA-CBS: forced merge on dependency ({a}, {b}) -> {merged_group}",
        file=sys.stderr, flush=True,
    )

    restart_solution: dict[int, list[State] | None] = {}
    for g in new_groups:
        res = plan_group(g, initial_state, frozenset(), restart_solution)
        if res is None:
            for agent in g:
                restart_solution[agent] = None
        else:
            restart_solution.update(res)

    tie += 1
    open_list.clear()
    heapq.heappush(open_list, CTNode(
        node_cost(restart_solution), tie,
        frozenset(), restart_solution,
        new_groups, {},
        {},
    ))
    return True, tie



def _handle_merge_and_restart(
    node: CTNode,
    conflict: Conflict,
    pair: tuple[int, int],
    merge_counts: dict[tuple[int, int], int],
    initial_state: State,
    open_list: list,
    tie: int,
) -> tuple[bool, int]:
    """
    Attempt MA-CBS merge-and-restart for an agent pair that has exceeded
    the merge threshold.

    When the number of times a pair (ai, aj) has been split at exceeds
    MERGE_THRESHOLD, the two agents' groups are merged into a single
    meta-agent and CBS is restarted from scratch with the new grouping.
    The new root node is pushed onto the open list with a fresh constraint
    set and an empty MDD cache.

    Parameters
    ----------
    node : CTNode
        The current CT node.
    conflict : Conflict
        The conflict driving the potential merge.
    pair : tuple[int, int]
        Sorted (ai, aj) pair that may be merged.
    merge_counts : dict[tuple[int,int], int]
        Updated conflict-pair counters (already incremented by caller).
    initial_state : State
        Root state of the search.
    open_list : list
        The heapq open list; updated in-place if merge occurs.
    tie : int
        Current tie-breaking counter.

    Returns
    -------
    tuple[bool, int]
        (merged, new_tie) — True if a merge-and-restart was triggered.
    """

    if (merge_counts[pair] > MERGE_THRESHOLD and
            find_group(node.groups, conflict.agent_i) != find_group(node.groups, conflict.agent_j)):
        new_groups = merge_groups(node.groups, conflict.agent_i, conflict.agent_j)
        merged_group = find_group(new_groups, conflict.agent_i)
        if len(merged_group) > MAX_META_AGENT_SIZE:
            return False, tie
        print(
            f"ICBS/MA-CBS: merge-and-restart on {pair} -> {merged_group}",
            file=sys.stderr, flush=True,
        )
        restart_solution: dict[int, list[State] | None] = {}
        for g in new_groups:
            res = plan_group(g, initial_state, frozenset(), restart_solution)
            if res is None:
                for a in g:
                    restart_solution[a] = None
            else:
                restart_solution.update(res)
        tie += 1
        open_list.clear()
        heapq.heappush(open_list, CTNode(
            node_cost(restart_solution), tie,
            frozenset(), restart_solution,
            new_groups, {},
            {},  # Fresh MDD cache after restart
        ))
        return True, tie
    return False, tie


def _handle_dependency_conflict(
    node: CTNode,
    conflict: Conflict,
    pair: tuple[int, int],
    merge_counts: dict[tuple[int, int], int],
    initial_state: State,
    open_list: list,
    tie: int,
) -> tuple[bool, int]:
    """Try precedence splits before falling back to a merge."""

    tie, created = _split_conflict_children(
        node, conflict, initial_state, merge_counts, open_list, tie, skip_existing=True
    )
    if created > 0:
        return True, tie

    if not DEPENDENCY_MERGE_ENABLED:
        return True, tie

    if merge_counts.get(pair, 0) > DEPENDENCY_MERGE_THRESHOLD:
        merged, tie = _force_merge_and_restart(
            node, conflict.agent_i, conflict.agent_j, initial_state, open_list, tie
        )
        if merged:
            return True, tie

    merged, tie = _force_merge_and_restart(
        node, conflict.agent_i, conflict.agent_j, initial_state, open_list, tie
    )
    if merged:
        return True, tie

    return True, tie



def _split_conflict_children(
    node: CTNode,
    conflict: Conflict,
    initial_state: State,
    merge_counts: dict[tuple[int, int], int],
    open_list: list,
    tie: int,
    skip_existing: bool,
) -> tuple[int, int]:
    created = 0

    for branch in conflict.branches():
        branch_set = set(branch)
        if skip_existing and branch_set.issubset(node.constraints):
            continue

        child_constraints = frozenset(set(node.constraints) | branch_set)
        child_solution = dict(node.solution)
        replanned_groups = {find_group(node.groups, constraint.agent_idx) for constraint in branch}
        for group_for_agent in sorted(replanned_groups):
            res = plan_group(group_for_agent, initial_state, child_constraints, child_solution)
            if res is None:
                for a in group_for_agent:
                    child_solution[a] = None
            else:
                child_solution.update(res)

        child_cache = dict(node.mdd_cache)
        for group_for_agent in replanned_groups:
            for a in group_for_agent:
                old_len = path_length(node.solution.get(a))
                new_len = path_length(child_solution.get(a))
                if old_len != new_len:
                    child_cache.pop((a, old_len), None)

        tie += 1
        created += 1
        heapq.heappush(open_list, CTNode(
            node_cost(child_solution), tie,
            child_constraints, child_solution,
            node.groups, merge_counts,
            child_cache,
        ))

    return tie, created

def _standard_split(
    node: CTNode,
    conflict: Conflict,
    initial_state: State,
    merge_counts: dict[tuple[int, int], int],
    open_list: list,
    tie: int,
) -> int:
    """
    Perform the standard CBS split: generate two child CT nodes, one for
    each constraint in the conflict.

    For each constraint:
      1. Create a new constraint set = parent's constraints + new constraint.
      2. Re-plan the affected group under the new constraints.
      3. Inherit the parent's MDD cache, invalidating entries for
         re-planned agents whose path length changed.
      4. Push the child node onto the open list.

    Parameters
    ----------
    node : CTNode
        The parent CT node being split.
    conflict : Conflict
        The conflict to resolve (provides the two constraints).
    initial_state : State
        Root state of the search.
    merge_counts : dict[tuple[int,int], int]
        Updated conflict-pair counters to pass to children.
    open_list : list
        The heapq open list; children are pushed in-place.
    tie : int
        Current tie-breaking counter (incremented per child).

    Returns
    -------
    int
        Updated tie-breaking counter after generating both children.
    """

    tie, _ = _split_conflict_children(
        node, conflict, initial_state, merge_counts, open_list, tie, skip_existing=True
    )
    return tie
