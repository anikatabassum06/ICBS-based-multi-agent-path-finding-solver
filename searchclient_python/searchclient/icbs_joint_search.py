"""Joint low-level search for merged ICBS groups."""

from __future__ import annotations

import sys
import heapq
import time
from dataclasses import dataclass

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

MERGED_GROUP_SEARCH_WEIGHT = 1


@dataclass(frozen=True)
class _ActionFootprint:
    agent_from: tuple[int, int]
    agent_to: tuple[int, int]
    box_from: tuple[int, int] | None
    box_to: tuple[int, int] | None
    moved_box: str | None
def joint_low_level_group(
    group: tuple[int, ...],
    initial_state: State,
    constraints: frozenset[Constraint],
    cat: dict[tuple[int, int, int], int] | None = None,
    deadline: float | None = None,
) -> list[State] | None:
    """Plan a merged group with exact joint A*."""

    if cat is None:
        cat = {}
    group_set = set(group)
    group_colors = {State.agent_colors[a] for a in group}
    search_weight = MERGED_GROUP_SEARCH_WEIGHT

    vertex_forbidden: dict[int, set[tuple[int, int, int]]] = {a: set() for a in group}
    box_vertex_forbidden: dict[int, list[tuple[int, int, int]]] = {a: [] for a in group}
    edge_forbidden: dict[int, set[tuple[int, int, int, int, int]]] = {a: set() for a in group}
    clear_forbidden: dict[int, list[tuple[int, int, int]]] = {a: [] for a in group}
    for c in constraints:
        if c.agent_idx not in group_set:
            continue
        if c.kind == "vertex":
            vertex_forbidden[c.agent_idx].add((c.row, c.col, c.timestep))
        elif c.kind == "box_vertex":
            box_vertex_forbidden[c.agent_idx].append((c.row, c.col, c.timestep))
        elif c.kind == "edge" and c.row2 is not None and c.col2 is not None:
            edge_forbidden[c.agent_idx].add((c.row, c.col, c.row2, c.col2, c.timestep))
        elif c.kind == "clear":
            clear_forbidden[c.agent_idx].append((c.row, c.col, c.timestep))

    goal_maps = {a: _same_colour_goal_maps(a) for a in group}
    group_label_box_move_dist: dict[str, list[list[int]]] = {}
    for a in group:
        for label, dist in goal_maps[a][3].items():
            existing = group_label_box_move_dist.get(label)
            if existing is None:
                group_label_box_move_dist[label] = dist
                continue
            rows = len(existing)
            cols = len(existing[0])
            group_label_box_move_dist[label] = [
                [min(existing[row][col], dist[row][col]) for col in range(cols)]
                for row in range(rows)
            ]
    time_horizon = _constraint_horizon(constraints, group_set)

    for a in group:
        if (initial_state.agent_rows[a], initial_state.agent_cols[a], 0) in vertex_forbidden[a]:
            return None
        if _violates_clear(initial_state, 0, clear_forbidden[a]):
            return None
        if _violates_box_vertex(initial_state, 0, box_vertex_forbidden[a]):
            return None

    def goal(state: State) -> bool:
        """Return True when every agent in the group has satisfied its goals."""

        return all(
            _single_goal(state, a, goal_maps[a][0], goal_maps[a][2])
            for a in group
        )

    def h(state: State) -> int:
        """Sum heuristic over all agents in the group."""

        return sum(cached_single_h(state, a) for a in group)

    def key(state: State, t: int) -> tuple:
        """Hashable joint state key including group agents and movable boxes."""

        t = _normalize_timestep(t, time_horizon)
        agents_key = tuple((a, state.agent_rows[a], state.agent_cols[a]) for a in group)
        boxes = tuple(
            (r, c, state.boxes[r][c])
            for r in range(len(state.boxes))
            for c in range(len(state.boxes[r]))
            if state.boxes[r][c]
            and State.box_colors[ord(state.boxes[r][c]) - ord("A")] in group_colors
        )
        return (agents_key, boxes, t)

    def cat_penalty(state: State, t: int) -> int:
        """Sum CAT penalties for all agents in the group at timestep t."""

        return sum(
            cat.get((state.agent_rows[a], state.agent_cols[a], t), 0)
            for a in group
        )

    def action_footprint(state: State, agent: int, action: Action) -> _ActionFootprint:
        curr_r = state.agent_rows[agent]
        curr_c = state.agent_cols[agent]
        agent_from = (curr_r, curr_c)

        if action.type is ActionType.NoOp:
            return _ActionFootprint(agent_from, agent_from, None, None, None)

        if action.type is ActionType.Move:
            return _ActionFootprint(
                agent_from,
                (curr_r + action.agent_row_delta, curr_c + action.agent_col_delta),
                None,
                None,
                None,
            )

        if action.type is ActionType.Push:
            box_r = curr_r + action.agent_row_delta
            box_c = curr_c + action.agent_col_delta
            return _ActionFootprint(
                agent_from,
                (box_r, box_c),
                (box_r, box_c),
                (box_r + action.box_row_delta, box_c + action.box_col_delta),
                state.boxes[box_r][box_c],
            )

        box_r = curr_r - action.box_row_delta
        box_c = curr_c - action.box_col_delta
        return _ActionFootprint(
            agent_from,
            (curr_r + action.agent_row_delta, curr_c + action.agent_col_delta),
            (box_r, box_c),
            agent_from,
            state.boxes[box_r][box_c],
        )

    def footprint_violates_hard_constraints(agent: int, fp: _ActionFootprint, t_next: int) -> bool:
        if (fp.agent_to[0], fp.agent_to[1], t_next) in vertex_forbidden[agent]:
            return True
        if fp.box_to is not None and (fp.box_to[0], fp.box_to[1], t_next) in vertex_forbidden[agent]:
            return True
        if (fp.agent_from[0], fp.agent_from[1], fp.agent_to[0], fp.agent_to[1], t_next) in edge_forbidden[agent]:
            return True
        return False

    def footprint_hits_box_deadlock(fp: _ActionFootprint) -> bool:
        if fp.box_to is None or fp.moved_box is None:
            return False
        label_dist = group_label_box_move_dist.get(fp.moved_box)
        return label_dist is not None and label_dist[fp.box_to[0]][fp.box_to[1]] >= 10 ** 9

    def footprints_conflict(fp1: _ActionFootprint, fp2: _ActionFootprint) -> bool:
        if fp1.agent_to == fp2.agent_to:
            return True

        if fp1.agent_to == fp2.agent_from and fp2.agent_to == fp1.agent_from:
            return True
        if fp1.agent_to == fp2.agent_from and fp2.agent_to != fp2.agent_from:
            return True
        if fp2.agent_to == fp1.agent_from and fp1.agent_to != fp1.agent_from:
            return True

        if fp1.box_from is not None and fp1.box_from == fp2.box_from:
            return True
        if fp1.box_to is not None and fp1.box_to == fp2.box_to:
            return True

        if fp2.box_from is not None and fp1.agent_to == fp2.box_from:
            return True
        if fp1.box_from is not None and fp2.agent_to == fp1.box_from:
            return True
        if fp2.box_to is not None and fp1.agent_to == fp2.box_to:
            return True
        if fp1.box_to is not None and fp2.agent_to == fp1.box_to:
            return True

        if fp1.box_to is not None and fp2.box_from is not None and fp1.box_to == fp2.box_from:
            return True
        if fp2.box_to is not None and fp1.box_from is not None and fp2.box_to == fp1.box_from:
            return True

        return False

    counter = 0
    single_h_cache: dict[tuple[int, tuple], int] = {}

    def cached_single_h(state: State, agent: int) -> int:
        h_key = (agent, _single_key(state, agent, 0))
        cached = single_h_cache.get(h_key)
        if cached is not None:
            return cached
        value = _single_h(state, agent, goal_maps[agent][0], goal_maps[agent][1], goal_maps[agent][2])
        single_h_cache[h_key] = value
        return value

    start_h = h(initial_state)
    open_list: list[
        tuple[
            int, int, int, int, int, int, int,
            State, int, int,
            tuple[int, ...],
            tuple[tuple[int, Action], ...],
            tuple[tuple[int, _ActionFootprint], ...],
        ]
    ] = []
    heapq.heappush(open_list, (
        search_weight * start_h, start_h, cat_penalty(initial_state, 0),
        0, 0, 0, counter, initial_state, counter, 0, (), (), (),
    ))
    best_g: dict[tuple, int] = {}
    parent: dict[int, int | None] = {counter: None}
    node_state: dict[int, State] = {counter: initial_state}
    state_id_counter = counter

    def feasible_actions(
        state: State,
        agent: int,
        t_next: int,
    ) -> list[tuple[Action, _ActionFootprint]]:
        result: list[tuple[Action, _ActionFootprint]] = []
        for act in Action:
            if not state.is_applicable(agent, act):
                continue
            fp = action_footprint(state, agent, act)
            if footprint_violates_hard_constraints(agent, fp, t_next):
                continue
            if footprint_hits_box_deadlock(fp):
                continue
            result.append((act, fp))
        return result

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

        _, state_h, cat_score, phase_bias, noop_bias, g, heap_id, state, state_id, next_idx, ordered_group, chosen_actions_t, chosen_footprints_t = heapq.heappop(open_list)
        t = g

        # Full state node: exact duplicate check, goal test, then spawn the
        # first operator-decomposition layer.
        if next_idx == 0:
            k = key(state, t)
            if k in best_g and best_g[k] <= g:
                continue
            best_g[k] = g

            if goal(state):
                return reconstruct_path(state_id)
            if memory.get_usage() > memory.max_usage:
                return None

            new_t = t + 1
            options_by_agent = {a: feasible_actions(state, a, new_t) for a in group}
            ordered_group = tuple(sorted(group, key=lambda agent: len(options_by_agent[agent])))
            base_f = g + search_weight * state_h

            first_agent = ordered_group[0]
            for act, fp in options_by_agent[first_agent]:
                counter += 1
                if act.type is ActionType.NoOp:
                    first_noop_bias = 1
                else:
                    first_noop_bias = 0
                heapq.heappush(open_list, (
                    base_f, state_h, cat_score, -1, first_noop_bias, g, counter,
                    state, state_id, 1, ordered_group,
                    ((first_agent, act),),
                    ((first_agent, fp),),
                ))
            continue

        if memory.get_usage() > memory.max_usage:
            return None

        new_t = t + 1
        chosen_footprints = dict(chosen_footprints_t)
        base_f = g + search_weight * state_h
        next_agent = ordered_group[next_idx]

        for act, fp in feasible_actions(state, next_agent, new_t):
            if any(footprints_conflict(fp, other_fp) for other_fp in chosen_footprints.values()):
                continue

            new_actions_t = chosen_actions_t + ((next_agent, act),)
            new_footprints_t = chosen_footprints_t + ((next_agent, fp),)

            if next_idx + 1 < len(ordered_group):
                counter += 1
                partial_noop_bias = 0
                for _, chosen_action in new_actions_t:
                    if chosen_action.type is ActionType.NoOp:
                        partial_noop_bias += 1
                heapq.heappush(open_list, (
                    base_f, state_h, cat_score, -(next_idx + 1), partial_noop_bias, g, counter,
                    state, state_id, next_idx + 1, ordered_group,
                    new_actions_t, new_footprints_t,
                ))
                continue

            joint = [Action.NoOp] * len(state.agent_rows)
            for agent, chosen_action in new_actions_t:
                joint[agent] = chosen_action

            if state.is_conflicting(joint):
                continue

            new_state = state.result(joint)

            if any(_violates_clear(new_state, new_t, clear_forbidden[a]) for a in group):
                continue
            if any(_violates_box_vertex(new_state, new_t, box_vertex_forbidden[a]) for a in group):
                continue

            new_g = g + 1
            new_key = key(new_state, new_t)
            if new_key in best_g and best_g[new_key] <= new_g:
                continue

            counter += 1
            state_id_counter += 1
            new_h = h(new_state)
            new_f = new_g + search_weight * new_h
            new_noop_bias = 0
            for a in group:
                if joint[a].type is ActionType.NoOp:
                    new_noop_bias += 1
            new_cat = cat_score + cat_penalty(new_state, new_t)
            parent[state_id_counter] = state_id
            node_state[state_id_counter] = new_state
            heapq.heappush(open_list, (
                new_f, new_h, new_cat, 0, new_noop_bias, new_g, counter,
                new_state, state_id_counter, 0, (), (), (),
            ))

    return None
