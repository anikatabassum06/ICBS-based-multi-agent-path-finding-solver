"""Grid BFS utilities for ICBS heuristics and diagrams."""

from __future__ import annotations

import sys
from collections import deque

from searchclient.state import State


_BFS_CACHE: dict[tuple[int, int], list[list[int]]] = {}
_CACHE_WALLS_ID: int | None = None



def bfs(src_r: int, src_c: int) -> list[list[int]]:
    """
    Compute the shortest-distance grid from (src_r, src_c) to every
    reachable cell, ignoring all boxes and agents (walls only).

    Uses standard BFS on the 4-connected grid.  Unreachable cells
    (walled off or outside the grid) receive distance 10^9.

    This function is called frequently — once per agent goal during
    heuristic pre-computation, and again inside build_mdd for backward
    pruning.  It is kept fast by using a deque and early termination
    is intentionally omitted so the full grid is always available.

    Parameters
    ----------
    src_r : int
        Source row.
    src_c : int
        Source column.

    Returns
    -------
    list[list[int]]
        2-D grid dist[row][col] = shortest number of moves from
        (src_r, src_c) to (row, col), or 10^9 if unreachable.
    """

    global _CACHE_WALLS_ID

    walls_id = id(State.walls)
    if _CACHE_WALLS_ID != walls_id:
        _BFS_CACHE.clear()
        _CACHE_WALLS_ID = walls_id

    key = (src_r, src_c)
    cached = _BFS_CACHE.get(key)
    if cached is not None:
        return cached

    rows = len(State.walls)
    cols = len(State.walls[0])
    inf = 10 ** 9
    dist = [[inf] * cols for _ in range(rows)]
    dist[src_r][src_c] = 0
    q = deque([(src_r, src_c)])
    while q:
        r, c = q.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if (0 <= nr < rows and 0 <= nc < cols
                    and not State.walls[nr][nc]
                    and dist[nr][nc] == inf):
                dist[nr][nc] = dist[r][c] + 1
                q.append((nr, nc))
    _BFS_CACHE[key] = dist
    return dist
