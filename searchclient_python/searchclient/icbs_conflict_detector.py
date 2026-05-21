"""Finds execution conflicts between ICBS agent paths."""

from __future__ import annotations

import sys

from searchclient.state import State
from searchclient.action import Action, ActionType
from searchclient.icbs_corridor_logic import build_corridor_conflict
from searchclient.icbs_lowlevel_api import Constraint
from searchclient.icbs_types import Conflict
from searchclient.icbs_costs import agent_pos, state_at
from searchclient.icbs_dependency_detector import detect_dependency


def _action_footprint_from_path(
    path: list[State],
    agent_idx: int,
    t: int,
) -> tuple[
    tuple[int, int],
    tuple[int, int],
    tuple[int, int] | None,
    tuple[int, int] | None,
]:
    """
    Return (current_agent_pos, next_agent_pos, current_box_pos, next_box_pos)
    for one agent on timestep t -> t+1.
    """

    curr_state = state_at(path, t)
    curr_pos = (curr_state.agent_rows[agent_idx], curr_state.agent_cols[agent_idx])
    next_pos = agent_pos(path, agent_idx, t + 1)

    if t + 1 >= len(path):
        return curr_pos, next_pos, None, None

    next_state = path[t + 1]
    joint_action = next_state.joint_action
    if joint_action is None:
        action = Action.NoOp
    else:
        action = joint_action[agent_idx]

    if action.type is ActionType.Push:
        box_r = curr_pos[0] + action.agent_row_delta
        box_c = curr_pos[1] + action.agent_col_delta
        return curr_pos, next_pos, (box_r, box_c), (box_r + action.box_row_delta, box_c + action.box_col_delta)
    if action.type is ActionType.Pull:
        return (
            curr_pos,
            next_pos,
            (curr_pos[0] - action.box_row_delta, curr_pos[1] - action.box_col_delta),
            curr_pos,
        )
    return curr_pos, next_pos, None, None


def _pair_has_execution_conflict(
    path_i: list[State],
    ai: int,
    path_j: list[State],
    aj: int,
    t: int,
) -> bool:
    """
    Return True if the two paths are jointly in conflict on timestep t -> t+1.
    """

    pi0, pi1, box_i_from, box_i_to = _action_footprint_from_path(path_i, ai, t)
    pj0, pj1, box_j_from, box_j_to = _action_footprint_from_path(path_j, aj, t)

    if pi1 == pj1:
        return True
    if pi0 == pj1 and pj0 == pi1:
        return True
    if pj1 == pi0 and pi1 != pi0:
        return True
    if pi1 == pj0 and pj1 != pj0:
        return True

    if box_i_to is not None and (pj1 == box_i_to or pj0 == box_i_to):
        return True
    if box_j_to is not None and (pi1 == box_j_to or pi0 == box_j_to):
        return True

    if box_i_from is not None and (pj1 == box_i_from or box_j_to == box_i_from):
        return True
    if box_j_from is not None and (pi1 == box_j_from or box_i_to == box_j_from):
        return True

    if box_i_to is not None and box_j_to == box_i_to:
        return True
    if box_i_to is not None and box_j_from == box_i_to:
        return True
    if box_j_to is not None and box_i_from == box_j_to:
        return True
    return False



def _detect_vertex_conflicts(
    solution: dict[int, list[State] | None],
    num_agents: int,
    t: int,
    next_t: int,
    next_positions: dict[tuple[int, int], list[int]],
    seen: set[tuple],
    conflicts: list[Conflict],
) -> None:
    """Detect vertex-style occupancy conflicts at timestep next_t."""
    occupancy: dict[tuple[int, int], set[int]] = {
        cell: set(agents) for cell, agents in next_positions.items()
    }

    for a in range(num_agents):
        path = solution.get(a)
        if path is None:
            continue
        _, _, _, box_to = _action_footprint_from_path(path, a, t)
        if box_to is not None:
            occupancy.setdefault(box_to, set()).add(a)

    for (row, col), agents in occupancy.items():
        if len(agents) < 2:
            continue
        agents = sorted(agents)
        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):
                ai, aj = agents[i], agents[j]
                key = ("vertex", min(ai, aj), max(ai, aj), row, col, next_t)
                if key in seen:
                    continue
                seen.add(key)
                conflicts.append(Conflict(
                    ai, aj, next_t, "vertex",
                    [Constraint(ai, "vertex", next_t, row, col),
                     Constraint(aj, "vertex", next_t, row, col)],
                    row=row, col=col,
                ))



def _detect_edge_and_follow_conflicts(
    solution: dict[int, list[State] | None],
    num_agents: int,
    t: int,
    next_t: int,
    seen: set[tuple],
    conflicts: list[Conflict],
) -> None:
    """
    Detect edge (swap) and follow conflicts between t and next_t.
    """
    for ai in range(num_agents):
        pi = solution.get(ai)
        if pi is None:
            continue
        ri0, ci0 = agent_pos(pi, ai, t)
        ri1, ci1 = agent_pos(pi, ai, next_t)
        for aj in range(ai + 1, num_agents):
            pj = solution.get(aj)
            if pj is None:
                continue
            rj0, cj0 = agent_pos(pj, aj, t)
            rj1, cj1 = agent_pos(pj, aj, next_t)
            if (ri0, ci0) == (rj1, cj1) and (rj0, cj0) == (ri1, ci1) and (ri0, ci0) != (ri1, ci1):
                key = ("edge", ai, aj, ri0, ci0, ri1, ci1, rj0, cj0, rj1, cj1, next_t)
                if key not in seen:
                    seen.add(key)
                    conflicts.append(Conflict(
                        ai, aj, next_t, "edge",
                        [Constraint(ai, "edge", next_t, ri0, ci0, ri1, ci1),
                         Constraint(aj, "edge", next_t, rj0, cj0, rj1, cj1)],
                        row_i_from=ri0, col_i_from=ci0, row_i_to=ri1, col_i_to=ci1,
                        row_j_from=rj0, col_j_from=cj0, row_j_to=rj1, col_j_to=cj1,
                    ))
            if (rj1, cj1) == (ri0, ci0) and (ri1, ci1) != (ri0, ci0):
                if not ((ri0, ci0) == (rj1, cj1) and (rj0, cj0) == (ri1, ci1)):
                    corridor_conflict = build_corridor_conflict(solution, aj, ai, (ri0, ci0), next_t)
                    if corridor_conflict is not None:
                        key = (
                            "corridor",
                            corridor_conflict.agent_i,
                            corridor_conflict.agent_j,
                            corridor_conflict.constraint_sets,
                        )
                        if key not in seen:
                            seen.add(key)
                            conflicts.append(corridor_conflict)
                    else:
                        key = ("follow", ai, aj, ri0, ci0, t, next_t)
                        if key not in seen:
                            seen.add(key)
                            conflicts.append(Conflict(
                                ai, aj, next_t, "follow",
                                [Constraint(aj, "vertex", next_t, ri0, ci0),
                                 Constraint(ai, "vertex", t, ri0, ci0)],
                                row=ri0, col=ci0,
                                row_i_from=ri0, col_i_from=ci0, row_i_to=ri1, col_i_to=ci1,
                                row_j_from=rj0, col_j_from=cj0, row_j_to=rj1, col_j_to=cj1,
                            ))
            if (ri1, ci1) == (rj0, cj0) and (rj1, cj1) != (rj0, cj0):
                if not ((ri0, ci0) == (rj1, cj1) and (rj0, cj0) == (ri1, ci1)):
                    corridor_conflict = build_corridor_conflict(solution, ai, aj, (rj0, cj0), next_t)
                    if corridor_conflict is not None:
                        key = (
                            "corridor",
                            corridor_conflict.agent_i,
                            corridor_conflict.agent_j,
                            corridor_conflict.constraint_sets,
                        )
                        if key not in seen:
                            seen.add(key)
                            conflicts.append(corridor_conflict)
                    else:
                        key = ("follow", aj, ai, rj0, cj0, t, next_t)
                        if key not in seen:
                            seen.add(key)
                            conflicts.append(Conflict(
                                aj, ai, next_t, "follow",
                                [Constraint(ai, "vertex", next_t, rj0, cj0),
                                 Constraint(aj, "vertex", t, rj0, cj0)],
                                row=rj0, col=cj0,
                                row_i_from=rj0, col_i_from=cj0, row_i_to=rj1, col_i_to=cj1,
                                row_j_from=ri0, col_j_from=ci0, row_j_to=ri1, col_j_to=ci1,
                            ))

            _, _, _, box_i_to = _action_footprint_from_path(pi, ai, t)
            _, _, _, box_j_to = _action_footprint_from_path(pj, aj, t)

            # Box-follow conflict: a moved box cannot enter a cell occupied at
            # the start of the timestep, even if the occupying agent moves away.
            if box_i_to == (rj0, cj0) and (rj1, cj1) != (rj0, cj0):
                corridor_conflict = build_corridor_conflict(solution, ai, aj, (rj0, cj0), next_t)
                if corridor_conflict is not None:
                    key = (
                        "corridor",
                        corridor_conflict.agent_i,
                        corridor_conflict.agent_j,
                        corridor_conflict.constraint_sets,
                    )
                    if key not in seen:
                        seen.add(key)
                        conflicts.append(corridor_conflict)
                else:
                    key = ("box-follow", ai, aj, rj0, cj0, t, next_t)
                    if key not in seen:
                        seen.add(key)
                        conflicts.append(Conflict(
                            ai, aj, next_t, "follow",
                            [Constraint(ai, "vertex", next_t, rj0, cj0),
                             Constraint(aj, "vertex", t, rj0, cj0)],
                            row=rj0, col=cj0,
                            row_i_from=ri0, col_i_from=ci0, row_i_to=ri1, col_i_to=ci1,
                            row_j_from=rj0, col_j_from=cj0, row_j_to=rj1, col_j_to=cj1,
                        ))

            if box_j_to == (ri0, ci0) and (ri1, ci1) != (ri0, ci0):
                corridor_conflict = build_corridor_conflict(solution, aj, ai, (ri0, ci0), next_t)
                if corridor_conflict is not None:
                    key = (
                        "corridor",
                        corridor_conflict.agent_i,
                        corridor_conflict.agent_j,
                        corridor_conflict.constraint_sets,
                    )
                    if key not in seen:
                        seen.add(key)
                        conflicts.append(corridor_conflict)
                else:
                    key = ("box-follow", aj, ai, ri0, ci0, t, next_t)
                    if key not in seen:
                        seen.add(key)
                        conflicts.append(Conflict(
                            aj, ai, next_t, "follow",
                            [Constraint(aj, "vertex", next_t, ri0, ci0),
                             Constraint(ai, "vertex", t, ri0, ci0)],
                            row=ri0, col=ci0,
                            row_i_from=rj0, col_i_from=cj0, row_i_to=rj1, col_i_to=cj1,
                            row_j_from=ri0, col_j_from=ci0, row_j_to=ri1, col_j_to=ci1,
                        ))



def detect_all(
    solution: dict[int, list[State] | None],
    num_agents: int,
    initial_state: State | None = None,
) -> list[Conflict]:
    """Scan all agent paths and return every conflict found."""
    conflicts: list[Conflict] = []
    seen: set[tuple] = set()
    solved = [p for p in solution.values() if p is not None]
    horizon = max((len(p) for p in solved), default=0) - 1

    for t in range(max(0, horizon)):
        next_t = t + 1
        next_positions: dict[tuple[int, int], list[int]] = {}
        for a in range(num_agents):
            p = solution.get(a)
            if p is None:
                continue
            pos = agent_pos(p, a, next_t)
            next_positions.setdefault(pos, []).append(a)

        _detect_vertex_conflicts(solution, num_agents, t, next_t, next_positions, seen, conflicts)
        _detect_edge_and_follow_conflicts(solution, num_agents, t, next_t, seen, conflicts)

    if initial_state is not None:
        conflicts.extend(detect_dependency(solution, num_agents, initial_state))

    return conflicts
