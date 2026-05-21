"""Single-agent low-level search for ICBS."""

from __future__ import annotations

import sys
import heapq
import time

from searchclient import memory
from searchclient.state import State
from searchclient.action import Action, ActionType
from searchclient.icbs_constraints import Constraint
from searchclient.icbs_goal_heuristics import (
    _same_colour_goal_maps,
    _single_goal,
    _single_h,
)
from searchclient.icbs_state_keys import (
    _single_key,
    _normalize_timestep,
    _constraint_horizon,
    _violates_clear,
    _violates_box_vertex,
)


def low_level_single(
    agent_idx: int,
    initial_state: State,
    constraints: frozenset[Constraint],
    cat: dict[tuple[int, int, int], int] | None = None,
    deadline: float | None = None,
) -> list[State] | None:
    """Plan one agent with constraints and CAT tie-breaking."""

    num_agents = len(initial_state.agent_rows)
    projected_agent_rows = initial_state.agent_rows[:]
    projected_agent_cols = initial_state.agent_cols[:]
    for other_idx in range(num_agents):
        if other_idx == agent_idx:
            continue
        projected_agent_rows[other_idx] = -1
        projected_agent_cols[other_idx] = -1
    search_state = State(
        projected_agent_rows,
        projected_agent_cols,
        [row[:] for row in initial_state.boxes],
    )
    if cat is None:
        cat = {}

    vertex_forbidden: set[tuple[int, int, int]] = set()
    box_vertex_forbidden: list[tuple[int, int, int]] = []
    edge_forbidden: set[tuple[int, int, int, int, int]] = set()
    clear_forbidden: list[tuple[int, int, int]] = []
    for c in constraints:
        if c.agent_idx != agent_idx:
            continue
        if c.kind == "vertex":
            vertex_forbidden.add((c.row, c.col, c.timestep))
        elif c.kind == "box_vertex":
            box_vertex_forbidden.append((c.row, c.col, c.timestep))
        elif c.kind == "edge" and c.row2 is not None and c.col2 is not None:
            edge_forbidden.add((c.row, c.col, c.row2, c.col2, c.timestep))
        elif c.kind == "clear":
            clear_forbidden.append((c.row, c.col, c.timestep))

    agent_goal_pos, dist_to_agent_goal, box_goals, label_box_move_dist = _same_colour_goal_maps(agent_idx)
    time_horizon = _constraint_horizon(constraints, {agent_idx})

    if (search_state.agent_rows[agent_idx], search_state.agent_cols[agent_idx], 0) in vertex_forbidden:
        return None
    if _violates_clear(search_state, 0, clear_forbidden):
        return None
    if _violates_box_vertex(search_state, 0, box_vertex_forbidden):
        return None

    def cat_penalty(row: int, col: int, t: int) -> int:
        return cat.get((row, col, t), 0)

    heuristic_cache: dict[tuple, int] = {}

    def cached_h(state: State) -> int:
        h_key = _single_key(state, agent_idx, 0)
        cached = heuristic_cache.get(h_key)
        if cached is not None:
            return cached
        value = _single_h(
            state, agent_idx,
            agent_goal_pos, dist_to_agent_goal, box_goals,
        )
        heuristic_cache[h_key] = value
        return value

    counter = 0
    start_h = cached_h(search_state)
    start_cat = cat_penalty(
        search_state.agent_rows[agent_idx],
        search_state.agent_cols[agent_idx],
        0,
    )
    open_list: list[tuple[int, int, int, int, int, int, State]] = []
    heapq.heappush(open_list, (
        start_h, start_h, start_cat, 0, 0, counter,
        search_state,
    ))
    best_g: dict[tuple, int] = {}
    parent: dict[int, int | None] = {counter: None}
    node_state: dict[int, State] = {counter: search_state}

    def reconstruct_path(node_id: int) -> list[State]:
        path: list[State] = []
        current: int | None = node_id
        while current is not None:
            path.append(node_state[current])
            current = parent[current]
        path.reverse()
        return path

    while open_list:
        if deadline is not None and time.perf_counter() > deadline:
            return None

        _, _, cat_score, _, g, node_id, state = heapq.heappop(open_list)
        t = g
        key = _single_key(state, agent_idx, _normalize_timestep(t, time_horizon))
        if key in best_g and best_g[key] <= g:
            continue
        best_g[key] = g

        if _single_goal(state, agent_idx, agent_goal_pos, box_goals):
            return reconstruct_path(node_id)

        if memory.get_usage() > memory.max_usage:
            return None

        new_t = t + 1

        for action in Action:
            if not state.is_applicable(agent_idx, action):
                continue

            curr_r = state.agent_rows[agent_idx]
            curr_c = state.agent_cols[agent_idx]

            if action.type is ActionType.NoOp:
                next_r, next_c = curr_r, curr_c
                box_dest_r = box_dest_c = None
            elif action.type is ActionType.Move:
                next_r = curr_r + action.agent_row_delta
                next_c = curr_c + action.agent_col_delta
                box_dest_r = box_dest_c = None
            elif action.type is ActionType.Push:
                box_r = curr_r + action.agent_row_delta
                box_c = curr_c + action.agent_col_delta
                moved_box = state.boxes[box_r][box_c]
                next_r, next_c = box_r, box_c
                box_dest_r = box_r + action.box_row_delta
                box_dest_c = box_c + action.box_col_delta
            else:  # Pull
                moved_box = state.boxes[curr_r - action.box_row_delta][curr_c - action.box_col_delta]
                next_r = curr_r + action.agent_row_delta
                next_c = curr_c + action.agent_col_delta
                box_dest_r, box_dest_c = curr_r, curr_c

            if (next_r, next_c, new_t) in vertex_forbidden:
                continue
            if box_dest_r is not None and (box_dest_r, box_dest_c, new_t) in vertex_forbidden:
                continue
            if (curr_r, curr_c, next_r, next_c, new_t) in edge_forbidden:
                continue

            joint_action = [Action.NoOp] * num_agents
            joint_action[agent_idx] = action
            new_state = state.result(joint_action)

            if _violates_clear(new_state, new_t, clear_forbidden):
                continue
            if _violates_box_vertex(new_state, new_t, box_vertex_forbidden):
                continue

            if box_dest_r is not None:
                label_dist = label_box_move_dist.get(moved_box)
                if label_dist is not None and label_dist[box_dest_r][box_dest_c] >= 10 ** 9:
                    continue

            new_g = g + 1
            new_key = _single_key(new_state, agent_idx, _normalize_timestep(new_t, time_horizon))
            if new_key in best_g and best_g[new_key] <= new_g:
                continue

            counter += 1
            new_h = cached_h(new_state)
            new_f = new_g + new_h
            if action.type is ActionType.NoOp:
                action_bias = 1
            else:
                action_bias = 0
            new_cat = cat_score + cat_penalty(next_r, next_c, new_t)
            parent[counter] = node_id
            node_state[counter] = new_state
            heapq.heappush(open_list, (
                new_f, new_h, new_cat, action_bias, new_g, counter,
                new_state,
            ))

    return None
