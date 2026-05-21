"""Finds dependency conflicts for blocked low-level plans."""

from __future__ import annotations

from collections import deque

from searchclient.state import State
from searchclient.icbs_constraints import Constraint
from searchclient.icbs_types import Conflict


def _bfs_path_cells(
    src_r: int,
    src_c: int,
    dst_r: int,
    dst_c: int,
) -> list[tuple[int, int]] | None:
    rows = len(State.walls)
    cols = len(State.walls[0])
    inf = 10 ** 9

    dist = [[inf] * cols for _ in range(rows)]
    dist[dst_r][dst_c] = 0
    q = deque([(dst_r, dst_c)])
    while q:
        r, c = q.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not State.walls[nr][nc] and dist[nr][nc] == inf:
                dist[nr][nc] = dist[r][c] + 1
                q.append((nr, nc))

    if dist[src_r][src_c] == inf:
        return None

    path = [(src_r, src_c)]
    r, c = src_r, src_c
    while (r, c) != (dst_r, dst_c):
        best = None
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not State.walls[nr][nc] and dist[nr][nc] < dist[r][c]:
                if best is None or dist[nr][nc] < dist[best[0]][best[1]]:
                    best = (nr, nc)
        if best is None:
            return None
        path.append(best)
        r, c = best
    return path


def _find_box_owner(solution: dict[int, list[State] | None], box_label: str) -> int | None:
    box_color = State.box_colors[ord(box_label) - ord("A")]
    for agent_idx in solution:
        if State.agent_colors[agent_idx] == box_color:
            return agent_idx
    return None


def _find_blocking_box(
    agent_idx: int,
    initial_state: State,
    solution: dict[int, list[State] | None],
) -> tuple[int, int, int] | None:
    agent_color = State.agent_colors[agent_idx]
    src_r = initial_state.agent_rows[agent_idx]
    src_c = initial_state.agent_cols[agent_idx]

    targets: list[tuple[int, int]] = []
    for row in range(len(State.goals)):
        for col in range(len(State.goals[row])):
            goal = State.goals[row][col]
            if goal == str(agent_idx):
                targets.append((row, col))
            elif "A" <= goal <= "Z" and State.box_colors[ord(goal) - ord("A")] == agent_color:
                targets.append((row, col))

    for row in range(len(initial_state.boxes)):
        for col in range(len(initial_state.boxes[row])):
            box = initial_state.boxes[row][col]
            if box and State.box_colors[ord(box) - ord("A")] == agent_color:
                targets.append((row, col))

    targets = list(dict.fromkeys(targets))
    for dst_r, dst_c in targets:
        path_cells = _bfs_path_cells(src_r, src_c, dst_r, dst_c)
        if path_cells is None:
            continue
        for r, c in path_cells:
            box = initial_state.boxes[r][c]
            if not box:
                continue
            if State.box_colors[ord(box) - ord("A")] == agent_color:
                continue
            owner = _find_box_owner(solution, box)
            if owner is not None:
                return r, c, owner
    return None


def detect_dependency(
    solution: dict[int, list[State] | None],
    num_agents: int,
    initial_state: State,
) -> list[Conflict]:
    conflicts: list[Conflict] = []

    for agent_idx in range(num_agents):
        if solution.get(agent_idx) is not None:
            continue

        result = _find_blocking_box(agent_idx, initial_state, solution)
        if result is None:
            continue

        block_r, block_c, owner_idx = result
        path_cells = _bfs_path_cells(
            initial_state.agent_rows[agent_idx],
            initial_state.agent_cols[agent_idx],
            block_r,
            block_c,
        )
        if path_cells is None:
            t_clear = 1
        else:
            t_clear = max(1, len(path_cells) - 1)
        clear_constraint = Constraint(owner_idx, "clear", t_clear, block_r, block_c)
        conflicts.append(Conflict(
            agent_idx,
            owner_idx,
            t_clear,
            "dependency",
            [clear_constraint],
            row=block_r,
            col=block_c,
        ))

    return conflicts
