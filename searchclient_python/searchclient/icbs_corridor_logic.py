"""Corridor-specific precedence reasoning for ICBS."""

from __future__ import annotations

from dataclasses import dataclass

from searchclient.icbs_constraints import Constraint
from searchclient.icbs_types import Conflict
from searchclient.state import State


@dataclass(frozen=True, slots=True)
class CorridorInfo:
    cells: tuple[tuple[int, int], ...]
    entry_cells: tuple[tuple[int, int], ...]


_LAYOUT_KEY: tuple | None = None
_CELL_TO_CORRIDOR: dict[tuple[int, int], CorridorInfo] = {}


def _wall_layout_key() -> tuple:
    return tuple(tuple(row) for row in State.walls)


def _reset_cache_if_layout_changed() -> None:
    global _LAYOUT_KEY, _CELL_TO_CORRIDOR

    key = _wall_layout_key()
    if key == _LAYOUT_KEY:
        return
    _LAYOUT_KEY = key
    _CELL_TO_CORRIDOR = {}
    _build_corridor_cache()


def _in_bounds(row: int, col: int) -> bool:
    return 0 <= row < len(State.walls) and 0 <= col < len(State.walls[0])


def _free_neighbors(row: int, col: int) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    for nr, nc in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
        if _in_bounds(nr, nc) and not State.walls[nr][nc]:
            result.append((nr, nc))
    return result


def _build_corridor_cache() -> None:
    degree: dict[tuple[int, int], int] = {}
    for row in range(len(State.walls)):
        for col in range(len(State.walls[row])):
            if State.walls[row][col]:
                continue
            degree[(row, col)] = len(_free_neighbors(row, col))

    visited: set[tuple[int, int]] = set()
    for cell, deg in degree.items():
        if cell in visited or deg > 2:
            continue

        stack = [cell]
        component: set[tuple[int, int]] = set()
        while stack:
            curr = stack.pop()
            if curr in visited or degree.get(curr, 3) > 2:
                continue
            visited.add(curr)
            component.add(curr)
            for nxt in _free_neighbors(*curr):
                if nxt not in visited and degree.get(nxt, 3) <= 2:
                    stack.append(nxt)

        # Require at least one interior corridor cell. A two-cell doorway
        # or start stack is too small for corridor-precedence branching and
        # tends to overconstrain tiny levels such as MAsimple5.
        if len(component) < 3:
            continue

        entry_cells = tuple(sorted(
            cell_pos
            for cell_pos in component
            if any(neigh not in component for neigh in _free_neighbors(*cell_pos))
        ))
        if len(entry_cells) < 2:
            continue

        info = CorridorInfo(tuple(sorted(component)), entry_cells)
        for corridor_cell in component:
            _CELL_TO_CORRIDOR[corridor_cell] = info


def corridor_info_for_cell(row: int, col: int) -> CorridorInfo | None:
    _reset_cache_if_layout_changed()
    return _CELL_TO_CORRIDOR.get((row, col))


def _occupied_corridor_times(
    path: list[State],
    agent_idx: int,
    corridor_cells: set[tuple[int, int]],
) -> set[int]:
    times: set[int] = set()
    controlled_color = State.agent_colors[agent_idx]

    for t, state in enumerate(path):
        agent_cell = (state.agent_rows[agent_idx], state.agent_cols[agent_idx])
        if agent_cell in corridor_cells:
            times.add(t)
        for row, col in corridor_cells:
            box = state.boxes[row][col]
            if box and State.box_colors[ord(box) - ord("A")] == controlled_color:
                times.add(t)
                break

    return times


def _segment_around(times: set[int], reference_t: int) -> tuple[int, int] | None:
    if not times:
        return None

    ordered = sorted(times)
    segments: list[tuple[int, int]] = []
    start = ordered[0]
    prev = ordered[0]
    for value in ordered[1:]:
        if value == prev + 1:
            prev = value
            continue
        segments.append((start, prev))
        start = value
        prev = value
    segments.append((start, prev))

    def distance(segment: tuple[int, int]) -> tuple[int, int]:
        seg_start, seg_end = segment
        if seg_start <= reference_t <= seg_end:
            return (0, seg_end - seg_start)
        if reference_t < seg_start:
            return (seg_start - reference_t, seg_end - seg_start)
        return (reference_t - seg_end, seg_end - seg_start)

    return min(segments, key=distance)


def _corridor_delay_branch(
    delayed_agent: int,
    corridor_cells: tuple[tuple[int, int], ...],
    delay_start: int,
    blocker_exit: int,
) -> tuple[Constraint, ...]:
    start_t = max(1, delay_start)
    if blocker_exit < start_t:
        return ()
    return tuple(
        constraint
        for timestep in range(start_t, blocker_exit + 1)
        for row, col in corridor_cells
        for constraint in (
            Constraint(delayed_agent, "vertex", timestep, row, col),
            Constraint(delayed_agent, "box_vertex", timestep, row, col),
        )
    )


def build_corridor_conflict(
    solution: dict[int, list[State] | None],
    delayed_agent: int,
    blocking_agent: int,
    blocked_cell: tuple[int, int],
    timestep: int,
) -> Conflict | None:
    info = corridor_info_for_cell(*blocked_cell)
    if info is None:
        return None

    delayed_path = solution.get(delayed_agent)
    blocking_path = solution.get(blocking_agent)
    if delayed_path is None or blocking_path is None:
        return None

    corridor_set = set(info.cells)
    delayed_segment = _segment_around(
        _occupied_corridor_times(delayed_path, delayed_agent, corridor_set),
        timestep,
    )
    blocking_segment = _segment_around(
        _occupied_corridor_times(blocking_path, blocking_agent, corridor_set),
        timestep,
    )
    if delayed_segment is None or blocking_segment is None:
        return None

    delayed_first_branch = _corridor_delay_branch(
        blocking_agent, info.cells, blocking_segment[0], delayed_segment[1]
    )
    blocking_first_branch = _corridor_delay_branch(
        delayed_agent, info.cells, delayed_segment[0], blocking_segment[1]
    )
    if not delayed_first_branch or not blocking_first_branch:
        return None

    return Conflict(
        delayed_agent,
        blocking_agent,
        timestep,
        "corridor",
        [blocking_first_branch[0], delayed_first_branch[0]],
        constraint_sets=(blocking_first_branch, delayed_first_branch),
        row=blocked_cell[0],
        col=blocked_cell[1],
    )
