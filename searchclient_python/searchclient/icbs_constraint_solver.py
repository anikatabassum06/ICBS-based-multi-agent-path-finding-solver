"""Runs the top-level ICBS search."""

from __future__ import annotations

import sys
import heapq
import time
from itertools import combinations

from searchclient import memory
from searchclient.state import State
from searchclient.action import Action, ActionType
from searchclient.icbs_lowlevel_api import Constraint

from searchclient.icbs_types import CTNode, Conflict
from searchclient.icbs_costs import node_cost, path_length
from searchclient.icbs_conflict_detector import detect_all
from searchclient.icbs_conflict_selector import best_conflict
from searchclient.icbs_corridor_logic import build_corridor_conflict
from searchclient.icbs_groups import find_group, plan_group
from searchclient.icbs_independence_detection import _id_groups
from searchclient.icbs_constraint_tree_ops import (
    CARDINAL,
    ENABLE_BYPASS,
    _build_initial_group_solution,
    _force_merge_and_restart,
    _handle_bypass,
    _handle_dependency_conflict,
    _handle_merge_and_restart,
    _standard_split,
)

def _state_signature(state: State) -> tuple:
    return (
        tuple(state.agent_rows),
        tuple(state.agent_cols),
        tuple(tuple(row) for row in state.boxes),
    )


def _build_group_incumbent(
    groups: tuple[tuple[int, ...], ...],
    initial_state: State,
    root_solution: dict[int, list[State] | None],
) -> dict[int, list[State] | None] | None:
    """
    Build an executable incumbent for the current root groups.

    First try to schedule the already-planned root-group paths in parallel:
    whenever two groups' next actions are jointly applicable and non-conflicting,
    execute them in the same timestep. This preserves obvious concurrency.

    If that fails, fall back to the older serial construction that solves the
    groups one at a time on the evolving full state.
    """

    if len(groups) <= 1 or len(groups) > 6:
        return None

    ordered_groups = tuple(sorted(groups, key=lambda g: (-len(g), g)))
    dead_ends: set[tuple[tuple, tuple[tuple[int, ...], ...]]] = set()

    def paths_to_solution(trajectory: list[State]) -> dict[int, list[State] | None]:
        last_active_step = {agent_idx: 0 for group in groups for agent_idx in group}
        for timestep, state in enumerate(trajectory[1:], start=1):
            joint_action = state.joint_action
            if joint_action is None:
                continue
            for agent_idx, action in enumerate(joint_action):
                if action.type is not ActionType.NoOp:
                    last_active_step[agent_idx] = timestep

        incumbent: dict[int, list[State] | None] = {}
        for group in groups:
            for agent_idx in group:
                incumbent[agent_idx] = trajectory[: last_active_step[agent_idx] + 1]
        return incumbent

    def build_parallel_trajectory() -> list[State] | None:
        group_paths: dict[tuple[int, ...], list[State]] = {}
        group_progress: dict[tuple[int, ...], int] = {}
        num_agents = len(initial_state.agent_rows)

        for group in ordered_groups:
            path = root_solution.get(group[0])
            if path is None:
                return None
            group_paths[group] = path
            group_progress[group] = 0

        current_state = initial_state
        trajectory = [initial_state]

        while True:
            active_groups = [
                group for group in ordered_groups
                if group_progress[group] < len(group_paths[group]) - 1
            ]
            if not active_groups:
                return trajectory

            candidate_actions: list[tuple[tuple[int, ...], list[Action]]] = []
            for group in active_groups:
                path = group_paths[group]
                next_state = path[group_progress[group] + 1]
                next_joint_action = next_state.joint_action
                if next_joint_action is None:
                    return None
                individually_applicable = True
                for agent_idx in group:
                    if not current_state.is_applicable(agent_idx, next_joint_action[agent_idx]):
                        individually_applicable = False
                        break
                if individually_applicable:
                    candidate_actions.append((group, next_joint_action))

            best_joint_action: list[Action] | None = None
            best_groups: list[tuple[int, ...]] = []
            best_score = (-1, -1)

            for subset_size in range(1, len(candidate_actions) + 1):
                for subset in combinations(candidate_actions, subset_size):
                    tentative = [Action.NoOp for _ in range(num_agents)]
                    for group, next_joint_action in subset:
                        for agent_idx in group:
                            tentative[agent_idx] = next_joint_action[agent_idx]
                    if current_state.is_conflicting(tentative):
                        continue
                    moved_agents = sum(1 for action in tentative if action.type is not ActionType.NoOp)
                    score = (moved_agents, subset_size)
                    if score > best_score:
                        best_score = score
                        best_joint_action = tentative
                        best_groups = [group for group, _ in subset]

            if best_joint_action is None:
                return None

            current_state = current_state.result(best_joint_action)
            trajectory.append(current_state)
            for group in best_groups:
                group_progress[group] += 1

    def dfs(
        current_state: State,
        remaining_groups: tuple[tuple[int, ...], ...],
    ) -> list[State] | None:
        if not remaining_groups:
            return [current_state]

        key = (_state_signature(current_state), remaining_groups)
        if key in dead_ends:
            return None

        for index, group in enumerate(remaining_groups):
            res = plan_group(group, current_state, frozenset(), {})
            if res is None:
                continue
            path = res.get(group[0])
            if path is None:
                continue

            next_state = current_state
            prefix = [current_state]
            feasible = True
            for successor in path[1:]:
                joint_action = successor.joint_action
                if joint_action is None:
                    feasible = False
                    break
                if any(not next_state.is_applicable(agent_idx, action) for agent_idx, action in enumerate(joint_action)):
                    feasible = False
                    break
                if next_state.is_conflicting(joint_action):
                    feasible = False
                    break
                next_state = next_state.result(joint_action)
                prefix.append(next_state)

            if not feasible:
                continue

            tail = dfs(
                next_state,
                remaining_groups[:index] + remaining_groups[index + 1:],
            )
            if tail is not None:
                return prefix + tail[1:]

        dead_ends.add(key)
        return None

    parallel_trajectory = build_parallel_trajectory()
    if parallel_trajectory is not None and parallel_trajectory[-1].is_goal_state():
        return paths_to_solution(parallel_trajectory)

    trajectory = dfs(initial_state, ordered_groups)
    if trajectory is None or not trajectory[-1].is_goal_state():
        return None
    return paths_to_solution(trajectory)


def _plan_is_executable(initial_state: State, plan: list[list[Action]]) -> bool:
    """
    Return True iff every joint action is individually applicable, jointly
    non-conflicting, and the final state satisfies the goals.
    """

    state = initial_state
    for joint_action in plan:
        for agent_idx, action in enumerate(joint_action):
            if not state.is_applicable(agent_idx, action):
                return False
        if state.is_conflicting(joint_action):
            return False
        state = state.result(joint_action)
    return state.is_goal_state()


def _trim_noop_steps(plan: list[list[Action]]) -> list[list[Action]]:
    return [
        step for step in plan
        if any(action.type is not ActionType.NoOp for action in step)
    ]


def _left_shift_plan(initial_state: State, plan: list[list[Action]]) -> list[list[Action]]:
    """
    Greedily move individual actions earlier when a preceding NoOp slot for the
    same agent can absorb them without breaking executability.
    """

    shifted = [list(step) for step in plan]
    changed = True
    while changed:
        changed = False
        for timestep in range(1, len(shifted)):
            for agent_idx, action in enumerate(shifted[timestep]):
                if action.type is ActionType.NoOp:
                    continue
                if shifted[timestep - 1][agent_idx].type is not ActionType.NoOp:
                    continue

                shifted[timestep - 1][agent_idx] = action
                shifted[timestep][agent_idx] = Action.NoOp
                if _plan_is_executable(initial_state, shifted):
                    changed = True
                else:
                    shifted[timestep][agent_idx] = action
                    shifted[timestep - 1][agent_idx] = Action.NoOp
        shifted = _trim_noop_steps(shifted)
    return shifted


def _window_prune_plan(
    initial_state: State,
    plan: list[list[Action]],
    max_window: int = 4,
) -> list[list[Action]]:
    """
    Remove short windows of now-irrelevant actions from one agent when they can
    all be replaced by NoOps while keeping the joint plan executable.
    """

    pruned = [list(step) for step in plan]
    changed = True
    while changed:
        changed = False
        for window in range(max_window, 1, -1):
            if changed:
                break
            for start in range(len(pruned) - window + 1):
                if changed:
                    break
                for agent_idx in range(len(pruned[start])):
                    if all(pruned[start + offset][agent_idx].type is ActionType.NoOp for offset in range(window)):
                        continue

                    old_actions = [pruned[start + offset][agent_idx] for offset in range(window)]
                    for offset in range(window):
                        pruned[start + offset][agent_idx] = Action.NoOp

                    if _plan_is_executable(initial_state, pruned):
                        changed = True
                        break

                    for offset, action in enumerate(old_actions):
                        pruned[start + offset][agent_idx] = action
        pruned = _trim_noop_steps(pruned)
    return pruned


def _postprocess_plan(initial_state: State, plan: list[list[Action]]) -> list[list[Action]]:
    """
    Reduce makespan where possible and strip redundant local motion from an
    already-valid plan.
    """

    optimized = _trim_noop_steps(plan)
    optimized = _left_shift_plan(initial_state, optimized)
    optimized = _window_prune_plan(initial_state, optimized)
    optimized = _left_shift_plan(initial_state, optimized)
    return optimized


def _agent_that_placed_box(
    solution: dict[int, list[State] | None],
    row: int,
    col: int,
    upto_timestep: int,
    exclude_agent: int,
) -> int | None:
    """
    Best-effort attribution of a box occupying (row, col) to an agent path
    that moved a box into that cell no later than `upto_timestep`.
    """

    for agent_idx, path in solution.items():
        if agent_idx == exclude_agent or path is None:
            continue
        upper = min(upto_timestep + 1, len(path) - 1)
        for step in range(1, upper + 1):
            if not path[step - 1].boxes[row][col] and path[step].boxes[row][col]:
                return agent_idx
    return None


def _find_execution_dependency(
    solution: dict[int, list[State] | None],
    initial_state: State,
    num_agents: int,
) -> Conflict | None:
    """
    Find the first dependency conflict whose separately planned paths are not
    jointly executable because of a changed box world.
    """

    plan = _convert_solution_to_actions(solution, num_agents)
    state = initial_state

    for timestep, joint_action in enumerate(plan):
        for agent_idx, action in enumerate(joint_action):
            if state.is_applicable(agent_idx, action):
                continue

            blocked_cell: tuple[int, int] | None = None
            row = state.agent_rows[agent_idx]
            col = state.agent_cols[agent_idx]

            if action.type is ActionType.Move:
                blocked_cell = (row + action.agent_row_delta, col + action.agent_col_delta)
            elif action.type is ActionType.Push:
                box_r = row + action.agent_row_delta
                box_c = col + action.agent_col_delta
                if (
                    not (0 <= box_r < len(state.boxes) and 0 <= box_c < len(state.boxes[box_r]))
                    or not state.boxes[box_r][box_c]
                ):
                    continue
                dest_r = box_r + action.box_row_delta
                dest_c = box_c + action.box_col_delta
                blocked_cell = (dest_r, dest_c)
            elif action.type is ActionType.Pull:
                dest_r = row + action.agent_row_delta
                dest_c = col + action.agent_col_delta
                blocked_cell = (dest_r, dest_c)

            if blocked_cell is None:
                continue

            blocker_agent = state.agent_at(*blocked_cell)
            if blocker_agent is not None:
                blocker_idx = ord(blocker_agent) - ord("0")
                if blocker_idx != agent_idx:
                    corridor_conflict = build_corridor_conflict(
                        solution, agent_idx, blocker_idx, blocked_cell, timestep + 1
                    )
                    if corridor_conflict is not None:
                        return corridor_conflict
                    return Conflict(
                        agent_idx,
                        blocker_idx,
                        timestep + 1,
                        "dependency",
                        [
                            Constraint(agent_idx, "vertex", timestep + 1, blocked_cell[0], blocked_cell[1]),
                            Constraint(blocker_idx, "vertex", timestep + 1, blocked_cell[0], blocked_cell[1]),
                        ],
                        row=blocked_cell[0],
                        col=blocked_cell[1],
                    )

            box = state.boxes[blocked_cell[0]][blocked_cell[1]]
            if box:
                placed_by = _agent_that_placed_box(
                    solution, blocked_cell[0], blocked_cell[1], timestep, agent_idx
                )
                if placed_by is not None:
                    corridor_conflict = build_corridor_conflict(
                        solution, agent_idx, placed_by, blocked_cell, timestep + 1
                    )
                    if corridor_conflict is not None:
                        return corridor_conflict
                    return Conflict(
                        agent_idx,
                        placed_by,
                        timestep + 1,
                        "dependency",
                        [
                            Constraint(agent_idx, "vertex", timestep + 1, blocked_cell[0], blocked_cell[1]),
                            Constraint(placed_by, "clear", timestep + 1, blocked_cell[0], blocked_cell[1]),
                        ],
                        row=blocked_cell[0],
                        col=blocked_cell[1],
                    )

                owners = [
                    other
                    for other in range(num_agents)
                    if other != agent_idx
                    and State.agent_colors[other] == State.box_colors[ord(box) - ord("A")]
                ]
                if len(owners) == 1:
                    owner_idx = owners[0]
                    corridor_conflict = build_corridor_conflict(
                        solution, agent_idx, owner_idx, blocked_cell, timestep + 1
                    )
                    if corridor_conflict is not None:
                        return corridor_conflict
                    return Conflict(
                        agent_idx,
                        owner_idx,
                        timestep + 1,
                        "dependency",
                        [
                            Constraint(agent_idx, "vertex", timestep + 1, blocked_cell[0], blocked_cell[1]),
                            Constraint(owner_idx, "clear", timestep + 1, blocked_cell[0], blocked_cell[1]),
                        ],
                        row=blocked_cell[0],
                        col=blocked_cell[1],
                    )

        if any(not state.is_applicable(a, act) for a, act in enumerate(joint_action)):
            return None
        if state.is_conflicting(joint_action):
            return None
        state = state.result(joint_action)

    return None


def _try_execution_joint_bypass(
    node: CTNode,
    pair: tuple[int, int],
    initial_state: State,
    group: tuple[int, ...],
    open_list: list[CTNode],
    tie: int,
) -> tuple[bool, int]:
    """
    Try an exact joint replan for a dependent singleton pair.

    Some levels, such as MAsimple5, have no ordinary CBS conflicts left but
    still fail the execution check because independently planned paths move
    boxes through each other. For a singleton pair, an exact joint low-level
    replan can often repair this immediately once ordinary CBS conflicts have
    already been resolved. In that situation there is no cheaper standard split
    left to explore on the current node, so we can treat the repaired node as a
    direct execution-level bypass even if its cost increases.
    """

    if len(group) != 2:
        return False, tie

    ai, aj = pair
    group_i = find_group(node.groups, ai)
    group_j = find_group(node.groups, aj)
    if group_i == group_j or len(group_i) != 1 or len(group_j) != 1:
        return False, tie

    pair_group = tuple(sorted(pair))
    candidate_solution = dict(node.solution)
    res = plan_group(pair_group, initial_state, node.constraints, candidate_solution)
    if res is None:
        return False, tie
    candidate_solution.update(res)

    new_cost = node_cost(candidate_solution)

    remaining_conflicts = detect_all(candidate_solution, max(group) + 1, initial_state)
    remaining_conflicts = [
        c for c in remaining_conflicts
        if c.agent_i in group and c.agent_j in group
    ]
    if remaining_conflicts:
        return False, tie
    if _find_execution_dependency(candidate_solution, initial_state, len(initial_state.agent_rows)) is not None:
        return False, tie

    tie += 1
    child_cache = dict(node.mdd_cache)
    for agent in pair_group:
        old_len = path_length(node.solution.get(agent))
        new_len = path_length(candidate_solution.get(agent))
        if old_len != new_len:
            child_cache.pop((agent, old_len), None)
    heapq.heappush(open_list, CTNode(
        new_cost, tie,
        node.constraints, candidate_solution,
        node.groups, node.merge_counts, child_cache,
    ))
    return True, tie



def _solve_group(
    group: tuple[int, ...],
    initial_state: State,
    start_time: float,
) -> dict[int, list[State] | None] | None:
    """
    Run the full ICBS algorithm for one independence group.

    Maintains a min-heap open list ordered by sum-of-costs.  At each
    iteration, the lowest-cost CT node is expanded:
      - If conflict-free → return its solution.
      - Otherwise, select the best conflict (PC), attempt bypass (BP),
        check merge threshold (MR), and finally perform a standard split.

    Hard limits:
      - Memory : aborts if process memory exceeds memory.max_usage.
      - Time   : aborts if elapsed wall-clock time exceeds 170 seconds.

    Parameters
    ----------
    group : tuple[int, ...]
        Agent indices in this independence group.
    initial_state : State
        Root state of the search.
    start_time : float
        Wall-clock time at which the overall solve started (perf_counter).

    Returns
    -------
    dict[int, list[State] | None] | None
        Optimal (or best found) solution for this group, or None on
        failure / timeout.
    """
    ct_groups, group_solution = _build_initial_group_solution(group, initial_state)
    incumbent_solution = _build_group_incumbent(ct_groups, initial_state, group_solution)
    if incumbent_solution is not None:
        horizon = max(len(path) for path in incumbent_solution.values() if path is not None) - 1
        print(
            f"ICBS: built incumbent for group {group} with horizon {horizon}.",
            file=sys.stderr,
            flush=True,
        )
        if any(len(root_group) > 1 for root_group in ct_groups):
            print(
                f"ICBS: keeping root incumbent as fallback for cooperative group {group}.",
                file=sys.stderr,
                flush=True,
            )
    root = CTNode(
        cost=node_cost(group_solution),
        tie=0,
        constraints=frozenset(),
        solution=group_solution,
        groups=ct_groups,
        merge_counts={},
        mdd_cache={},
    )
    open_list = [root]
    heapq.heapify(open_list)
    tie = 0
    expanded = 0

    while open_list:
        if memory.get_usage() > memory.max_usage:
            print("ICBS: memory limit reached.", file=sys.stderr, flush=True)
            if incumbent_solution is not None:
                print("ICBS: returning incumbent after memory limit.", file=sys.stderr, flush=True)
                return incumbent_solution
            return None
        if time.perf_counter() - start_time > 170:
            print("ICBS: time limit approached.", file=sys.stderr, flush=True)
            if incumbent_solution is not None:
                print("ICBS: returning incumbent after time limit.", file=sys.stderr, flush=True)
                return incumbent_solution
            return None

        node = heapq.heappop(open_list)
        expanded += 1
        has_missing_path = any(node.solution.get(a) is None for a in group)
        conflicts = detect_all(node.solution, max(group) + 1, initial_state)
        conflicts = [c for c in conflicts if c.agent_i in group and c.agent_j in group]
        dep_conflicts = [c for c in conflicts if c.kind == "dependency"]

        if has_missing_path and dep_conflicts:
            conflict = dep_conflicts[0]
            pair = tuple(sorted((conflict.agent_i, conflict.agent_j)))
            merge_counts = dict(node.merge_counts)
            merge_counts[pair] = merge_counts.get(pair, 0) + 1
            handled, tie = _handle_dependency_conflict(
                node, conflict, pair, merge_counts, initial_state, open_list, tie
            )
            if handled:
                continue
            continue

        if has_missing_path:
            continue

        if len(group) > 1:
            execution_conflict = _find_execution_dependency(
                node.solution, initial_state, len(initial_state.agent_rows)
            )
            if execution_conflict is not None:
                pair = tuple(sorted((execution_conflict.agent_i, execution_conflict.agent_j)))
                if not conflicts:
                    bypassed, tie = _try_execution_joint_bypass(
                        node, pair, initial_state, group, open_list, tie
                    )
                    if bypassed:
                        continue
                merge_counts = dict(node.merge_counts)
                merge_counts[pair] = merge_counts.get(pair, 0) + 1
                handled, tie = _handle_dependency_conflict(
                    node, execution_conflict, pair, merge_counts, initial_state, open_list, tie
                )
                if handled:
                    continue

        if not conflicts:
            return node.solution
        conflict, ctype = best_conflict(
            conflicts, node.solution, initial_state,
            node.constraints, node.groups, node.mdd_cache,
        )
        if ENABLE_BYPASS and ctype != CARDINAL:
            bypassed, tie = _handle_bypass(node, conflict, ctype, initial_state, group, open_list, tie)
            if bypassed:
                continue
        pair = tuple(sorted((conflict.agent_i, conflict.agent_j)))
        merge_counts = dict(node.merge_counts)
        merge_counts[pair] = merge_counts.get(pair, 0) + 1

        merged, tie = _handle_merge_and_restart(
            node, conflict, pair, merge_counts, initial_state, open_list, tie
        )
        if merged:
            continue
        if ctype == CARDINAL:
            pass
        tie = _standard_split(node, conflict, initial_state, merge_counts, open_list, tie)

    return None



def _convert_solution_to_actions(
    merged_solution: dict[int, list[State] | None],
    num_agents: int,
) -> list[list[Action]]:
    """
    Convert per-agent State-path solutions into a joint action sequence.

    For each timestep t from 0 to horizon-1, reads the joint_action stored
    on each agent's State at t+1.  Agents that have already reached their
    goal (path ended early) emit NoOp actions for the remaining timesteps.

    Parameters
    ----------
    merged_solution : dict[int, list[State] | None]
        Conflict-free solution: agent index → list of States.
    num_agents : int
        Total number of agents.

    Returns
    -------
    list[list[Action]]
        Joint action sequence: result[t][a] is the Action for agent a
        at timestep t.
    """
    horizon = max(len(p) for p in merged_solution.values() if p is not None)
    result: list[list[Action]] = []
    for t in range(horizon - 1):
        step = []
        for a in range(num_agents):
            p = merged_solution.get(a)
            if p is None or t >= len(p) - 1:
                step.append(Action.NoOp)
            else:
                ns = p[t + 1]
                if ns.joint_action is None:
                    step.append(Action.NoOp)
                else:
                    step.append(ns.joint_action[a])
        result.append(step)
    return result



def solve(initial_state: State) -> list[list[Action]] | None:
    """
    Solve a multi-agent pathfinding problem using ICBS with ID, PC, BP,
    and MA-CBS (MR).

    Steps:
      1. Run Independence Detection to split agents into non-interacting
         groups.
      2. Solve each group independently with _solve_group.
      3. Merge all group solutions and convert to a joint action sequence.

    Parameters
    ----------
    initial_state : State
        The initial state of the level (all agents at start positions).

    Returns
    -------
    list[list[Action]] | None
        Joint action plan where result[t] is the list of actions for all
        agents at timestep t, or None if no solution was found.
    """
    num_agents = len(initial_state.agent_rows)
    start_time = time.perf_counter()
    print(f"ICBS: starting for {num_agents} agents.", file=sys.stderr, flush=True)
    id_groups, _ = _id_groups(initial_state, num_agents)
    print(
        f"ICBS/ID: {num_agents} agents split into {len(id_groups)} independent group(s): "
        + ", ".join(str(g) for g in id_groups),
        file=sys.stderr, flush=True,
    )
    merged_solution: dict[int, list[State] | None] = {}
    for group in id_groups:
        group_sol = _solve_group(group, initial_state, start_time)
        if group_sol is None:
            print(f"ICBS: failed to solve group {group}.", file=sys.stderr, flush=True)
            return None
        merged_solution.update(group_sol)
    result = _convert_solution_to_actions(merged_solution, num_agents)
    if not _plan_is_executable(initial_state, result):
        print("ICBS: produced a non-executable plan.", file=sys.stderr, flush=True)
        return None
    result = _postprocess_plan(initial_state, result)
    if not _plan_is_executable(initial_state, result):
        print("ICBS: produced a non-executable postprocessed plan.", file=sys.stderr, flush=True)
        return None

    elapsed = time.perf_counter() - start_time
    print(
        f"ICBS: solved! total cost={node_cost(merged_solution)}, t={elapsed:.2f}s",
        file=sys.stderr, flush=True,
    )
    return result
