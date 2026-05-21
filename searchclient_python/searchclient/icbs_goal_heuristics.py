"""Goal maps and heuristics for ICBS low-level search."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from searchclient.action import Action, ActionType
from searchclient.state import State
from searchclient.icbs_grid_bfs import bfs


INF = 10 ** 9
_BOX_MOVE_ACTIONS = tuple(
    action for action in Action if action.type in (ActionType.Push, ActionType.Pull)
)
_LAYOUT_CACHE_KEY: tuple | None = None
_BOX_MOVE_DIST_CACHE: dict[tuple[int, int], list[list[int]]] = {}
_GOAL_MAP_CACHE: dict[int, tuple] = {}


@dataclass(frozen=True)
class BoxGoalInfo:
    """
    Static, per-goal information reused across low-level searches.

    label
        Required box letter for this goal cell.
    walk_dist
        Walls-only BFS grid from the goal cell.
    box_move_dist
        Reverse box-move distance (push/pull geometry, walls only) from any
        box cell to this goal.
    final_agent_cells
        Cells where the agent may stand immediately after placing the box on
        this goal in the final move.
    """

    label: str
    walk_dist: list[list[int]]
    box_move_dist: list[list[int]]
    final_agent_cells: tuple[tuple[int, int], ...]


def _reset_caches_if_layout_changed() -> None:
    """
    Invalidate static caches whenever the level layout changes.
    """

    global _LAYOUT_CACHE_KEY

    layout_key = (
        id(State.walls),
        id(State.goals),
        tuple(State.agent_colors),
        tuple(State.box_colors),
    )
    if layout_key != _LAYOUT_CACHE_KEY:
        _BOX_MOVE_DIST_CACHE.clear()
        _GOAL_MAP_CACHE.clear()
        _LAYOUT_CACHE_KEY = layout_key


def _in_bounds(row: int, col: int) -> bool:
    return 0 <= row < len(State.walls) and 0 <= col < len(State.walls[0])


def _reverse_box_move_dist(goal_r: int, goal_c: int) -> list[list[int]]:
    """
    Reverse BFS over box positions using both Push and Pull mechanics.

    The distance counts box moves only. Agent repositioning between box moves
    is ignored, making the result an admissible lower bound on the true cost.
    """

    _reset_caches_if_layout_changed()

    key = (goal_r, goal_c)
    cached = _BOX_MOVE_DIST_CACHE.get(key)
    if cached is not None:
        return cached

    rows = len(State.walls)
    cols = len(State.walls[0])
    dist = [[INF] * cols for _ in range(rows)]
    if State.walls[goal_r][goal_c]:
        return dist

    dist[goal_r][goal_c] = 0
    queue = deque([(goal_r, goal_c)])

    while queue:
        row, col = queue.popleft()
        for action in _BOX_MOVE_ACTIONS:
            prev_row = row - action.box_row_delta
            prev_col = col - action.box_col_delta
            if not _in_bounds(prev_row, prev_col) or State.walls[prev_row][prev_col]:
                continue

            if action.type is ActionType.Push:
                support_row = prev_row - action.agent_row_delta
                support_col = prev_col - action.agent_col_delta
            else:
                support_row = row + action.agent_row_delta
                support_col = col + action.agent_col_delta

            if not _in_bounds(support_row, support_col) or State.walls[support_row][support_col]:
                continue

            if dist[prev_row][prev_col] == INF:
                dist[prev_row][prev_col] = dist[row][col] + 1
                queue.append((prev_row, prev_col))

    _BOX_MOVE_DIST_CACHE[key] = dist
    return dist


def _final_agent_cells_for_goal(goal_r: int, goal_c: int) -> tuple[tuple[int, int], ...]:
    """
    Return all wall-feasible cells the agent may occupy after the last box move
    that places a box on the goal at (goal_r, goal_c).
    """

    cells: set[tuple[int, int]] = set()
    for action in _BOX_MOVE_ACTIONS:
        prev_row = goal_r - action.box_row_delta
        prev_col = goal_c - action.box_col_delta
        if not _in_bounds(prev_row, prev_col) or State.walls[prev_row][prev_col]:
            continue

        if action.type is ActionType.Push:
            support_row = prev_row - action.agent_row_delta
            support_col = prev_col - action.agent_col_delta
            if _in_bounds(support_row, support_col) and not State.walls[support_row][support_col]:
                cells.add((prev_row, prev_col))
        else:
            agent_end_row = goal_r + action.agent_row_delta
            agent_end_col = goal_c + action.agent_col_delta
            if _in_bounds(agent_end_row, agent_end_col) and not State.walls[agent_end_row][agent_end_col]:
                cells.add((agent_end_row, agent_end_col))

    return tuple(sorted(cells))


def _merge_min_grids(
    base: list[list[int]] | None,
    other: list[list[int]],
) -> list[list[int]]:
    if base is None:
        return [row[:] for row in other]

    rows = len(base)
    cols = len(base[0])
    return [
        [min(base[row][col], other[row][col]) for col in range(cols)]
        for row in range(rows)
    ]



def _find_agent_goal(agent_idx: int) -> tuple[int, int] | None:
    """
    Locate the goal cell for agent `agent_idx` in the goals grid.

    Scans State.goals for a cell containing the string representation of
    the agent index (e.g. "0", "1", ...).

    Parameters
    ----------
    agent_idx : int
        The agent whose goal cell is sought.

    Returns
    -------
    tuple[int, int] | None
        (row, col) of the agent's goal cell, or None if this agent has
        no positional goal in the level.
    """

    for row in range(len(State.goals)):
        for col in range(len(State.goals[row])):
            if State.goals[row][col] == str(agent_idx):
                return row, col
    return None



def _same_colour_goal_maps(agent_idx: int):
    """
    Build BFS distance grids for all goals belonging to agent `agent_idx`'s
    colour: its own agent-goal cell and all box-goal cells of matching colour.

    Only own-colour goals are considered.  Foreign goals are irrelevant to
    this agent's low-level planning.

    Called once per low-level search invocation; results are reused
    throughout the A* search for that agent.

    Parameters
    ----------
    agent_idx : int
        The agent being planned for.

    Returns
    -------
    tuple of:
        agent_goal_pos : tuple[int,int] | None
            (row, col) of the agent's own goal, or None.
        dist_to_agent_goal : list[list[int]] | None
            BFS distance grid from agent_goal_pos, or None.
        box_goals : dict[tuple[int,int], BoxGoalInfo]
            Mapping from each own-colour box-goal cell to its static goal
            metadata.
        label_box_move_dist : dict[str, list[list[int]]]
            For each relevant box label, the minimum reverse box-move distance
            to any matching goal cell of that label.
    """

    _reset_caches_if_layout_changed()

    cached = _GOAL_MAP_CACHE.get(agent_idx)
    if cached is not None:
        return cached

    agent_color = State.agent_colors[agent_idx]
    agent_goal_pos: tuple[int, int] | None = None
    dist_to_agent_goal: list[list[int]] | None = None

    g = _find_agent_goal(agent_idx)
    if g is not None:
        agent_goal_pos = g
        dist_to_agent_goal = bfs(g[0], g[1])

    box_goals: dict[tuple[int, int], BoxGoalInfo] = {}
    label_box_move_dist: dict[str, list[list[int]]] = {}
    for row in range(len(State.goals)):
        for col in range(len(State.goals[row])):
            goal = State.goals[row][col]
            if ("A" <= goal <= "Z"
                    and State.box_colors[ord(goal) - ord("A")] == agent_color):
                walk_dist = bfs(row, col)
                box_move_dist = _reverse_box_move_dist(row, col)
                info = BoxGoalInfo(
                    label=goal,
                    walk_dist=walk_dist,
                    box_move_dist=box_move_dist,
                    final_agent_cells=_final_agent_cells_for_goal(row, col),
                )
                box_goals[(row, col)] = info
                label_box_move_dist[goal] = _merge_min_grids(
                    label_box_move_dist.get(goal),
                    box_move_dist,
                )

    result = (agent_goal_pos, dist_to_agent_goal, box_goals, label_box_move_dist)
    _GOAL_MAP_CACHE[agent_idx] = result
    return result



def _single_goal(
    state: State,
    agent_idx: int,
    agent_goal_pos,
    box_goals,
) -> bool:
    """
    Return True when agent `agent_idx` has reached its goal and all of
    its own-colour box goals are satisfied.

    Agent goal check: agent must be at agent_goal_pos (if one exists).
    Box goal check  : for every own-colour box-goal cell, the correct box
                      letter must already be present at that cell.

    Parameters
    ----------
    state : State
        The current state to evaluate.
    agent_idx : int
        The agent being checked.
    agent_goal_pos : tuple[int,int] | None
        The agent's own goal cell, or None if it has no positional goal.
    box_goals : dict[tuple[int,int], BoxGoalInfo]
        Mapping from box-goal cells to static goal metadata (only the keys
        — goal cell coordinates — are used here).

    Returns
    -------
    bool
        True if all own-colour goals for this agent are satisfied.
    """

    if agent_goal_pos is not None:
        gr, gc = agent_goal_pos
        if state.agent_rows[agent_idx] != gr or state.agent_cols[agent_idx] != gc:
            return False
    for gr, gc in box_goals:
        if state.boxes[gr][gc] != State.goals[gr][gc]:
            return False
    return True


def _boxes_by_label(state: State, agent_idx: int) -> dict[str, list[tuple[int, int]]]:
    """
    Collect the current positions of all own-colour boxes, grouped by label.
    """

    agent_color = State.agent_colors[agent_idx]
    result: dict[str, list[tuple[int, int]]] = {}

    for row in range(len(state.boxes)):
        for col in range(len(state.boxes[row])):
            box = state.boxes[row][col]
            if not box:
                continue
            if State.box_colors[ord(box) - ord("A")] != agent_color:
                continue
            result.setdefault(box, []).append((row, col))

    return result


def _box_move_attach_lb(
    dist_from_origin: list[list[int]],
    box_pos: tuple[int, int],
    goal_info: BoxGoalInfo,
) -> int:
    """
    Lower bound on how far the agent must travel before it can perform a legal
    first box move that preserves reachability to the target goal.
    """

    box_row, box_col = box_pos
    best = INF

    for action in _BOX_MOVE_ACTIONS:
        dest_row = box_row + action.box_row_delta
        dest_col = box_col + action.box_col_delta
        if not _in_bounds(dest_row, dest_col) or State.walls[dest_row][dest_col]:
            continue
        if goal_info.box_move_dist[dest_row][dest_col] == INF:
            continue

        if action.type is ActionType.Push:
            start_row = box_row - action.agent_row_delta
            start_col = box_col - action.agent_col_delta
            if not _in_bounds(start_row, start_col) or State.walls[start_row][start_col]:
                continue
        else:
            start_row = dest_row
            start_col = dest_col
            agent_end_row = dest_row + action.agent_row_delta
            agent_end_col = dest_col + action.agent_col_delta
            if (not _in_bounds(start_row, start_col)
                    or not _in_bounds(agent_end_row, agent_end_col)
                    or State.walls[start_row][start_col]
                    or State.walls[agent_end_row][agent_end_col]):
                continue

        best = min(best, dist_from_origin[start_row][start_col])

    return best


def _assignment_lb(
    box_positions: list[tuple[int, int]],
    goal_infos: list[BoxGoalInfo],
) -> int:
    """
    Minimum bipartite-assignment lower bound for one label group.
    """

    if not goal_infos:
        return 0
    if len(box_positions) < len(goal_infos):
        return INF

    num_boxes = len(box_positions)
    dp = [INF] * (1 << num_boxes)
    dp[0] = 0

    for goal_idx, goal_info in enumerate(goal_infos):
        next_dp = [INF] * (1 << num_boxes)
        for mask, cost in enumerate(dp):
            if cost == INF or mask.bit_count() != goal_idx:
                continue
            for box_idx, (box_row, box_col) in enumerate(box_positions):
                if mask & (1 << box_idx):
                    continue
                move_cost = goal_info.box_move_dist[box_row][box_col]
                if move_cost == INF:
                    continue
                new_mask = mask | (1 << box_idx)
                next_dp[new_mask] = min(next_dp[new_mask], cost + move_cost)
        dp = next_dp

    best = INF
    for mask, cost in enumerate(dp):
        if mask.bit_count() == len(goal_infos):
            best = min(best, cost)
    return best


def _fallback_multi_box_lb(
    state: State,
    agent_idx: int,
    dist_to_agent_goal,
    remaining_goals: dict[tuple[int, int], BoxGoalInfo],
) -> int:
    """
    Safe fallback when goal labels are duplicated or cannot be assigned
    one-to-one from the current state.
    """

    boxes_by_label = _boxes_by_label(state, agent_idx)
    by_label: dict[str, list[BoxGoalInfo]] = {}
    for goal_info in remaining_goals.values():
        by_label.setdefault(goal_info.label, []).append(goal_info)

    total = 0
    for label, goal_infos in by_label.items():
        total += _assignment_lb(boxes_by_label.get(label, []), goal_infos)

    if total == INF:
        return INF

    agent_row = state.agent_rows[agent_idx]
    agent_col = state.agent_cols[agent_idx]
    dist_from_agent = bfs(agent_row, agent_col)
    first_move_lb = INF
    for label, goal_infos in by_label.items():
        for goal_info in goal_infos:
            for box_pos in boxes_by_label.get(label, []):
                first_move_lb = min(first_move_lb, _box_move_attach_lb(dist_from_agent, box_pos, goal_info))

    if first_move_lb < INF:
        total += first_move_lb

    if dist_to_agent_goal is not None:
        total = max(total, dist_to_agent_goal[agent_row][agent_col])

    return total



def _single_h(
    state: State,
    agent_idx: int,
    agent_goal_pos,
    dist_to_agent_goal,
    box_goals,
) -> int:
    """
    Admissible heuristic for a single agent considering only its own-colour
    goals.

    For one remaining box, the bound is:
      - travel to a valid first box-move position,
      - reverse box-move distance to the box goal,
      - travel from a valid final agent cell to the agent goal (if any).

    For multiple uniquely-identified boxes, we add a small order-aware DP that
    chooses the cheapest box-delivery order for this agent. This keeps the
    search concurrent across agents; it only sharpens the local lower bound for
    one agent's own subproblem.

    Parameters
    ----------
    state : State
        Current state.
    agent_idx : int
        The agent being evaluated.
    agent_goal_pos : tuple[int,int] | None
        Agent's goal position, or None.
    dist_to_agent_goal : list[list[int]] | None
        BFS distance grid from agent_goal_pos, or None.
    box_goals : dict[tuple[int,int], BoxGoalInfo]
        Static goal metadata for each own-colour box goal.

    Returns
    -------
    int
        Admissible heuristic value.
    """

    agent_row = state.agent_rows[agent_idx]
    agent_col = state.agent_cols[agent_idx]

    remaining_goals = {
        goal_cell: goal_info
        for goal_cell, goal_info in box_goals.items()
        if state.boxes[goal_cell[0]][goal_cell[1]] != goal_info.label
    }

    if not remaining_goals:
        if dist_to_agent_goal is None:
            return 0
        return dist_to_agent_goal[agent_row][agent_col]

    boxes_by_label = _boxes_by_label(state, agent_idx)
    label_counts: dict[str, int] = {}
    for goal_info in remaining_goals.values():
        label_counts[goal_info.label] = label_counts.get(goal_info.label, 0) + 1

    # If a label appears multiple times, or the current state contains multiple
    # boxes with the same label, fall back to a label-wise assignment lower
    # bound. The order-aware DP below assumes one distinct current box per goal.
    if any(label_counts[label] != 1 or len(boxes_by_label.get(label, [])) != 1 for label in label_counts):
        return _fallback_multi_box_lb(state, agent_idx, dist_to_agent_goal, remaining_goals)

    dist_from_agent = bfs(agent_row, agent_col)
    tasks: list[tuple[tuple[int, int], BoxGoalInfo]] = [
        (boxes_by_label[goal_info.label][0], goal_info)
        for goal_info in remaining_goals.values()
    ]
    num_tasks = len(tasks)

    deliver_cost = [goal_info.box_move_dist[box_row][box_col] for (box_row, box_col), goal_info in tasks]
    start_cost = [
        _box_move_attach_lb(dist_from_agent, box_pos, goal_info)
        for box_pos, goal_info in tasks
    ]
    end_cost = []
    for _, goal_info in tasks:
        if dist_to_agent_goal is None:
            end_cost.append(0)
            continue
        best = INF
        for end_row, end_col in goal_info.final_agent_cells:
            best = min(best, dist_to_agent_goal[end_row][end_col])
        end_cost.append(best)

    transition = [[INF] * num_tasks for _ in range(num_tasks)]
    for i, _task_i in enumerate(tasks):
        for end_row, end_col in tasks[i][1].final_agent_cells:
            dist_from_end = bfs(end_row, end_col)
            for j, (box_pos_j, goal_info_j) in enumerate(tasks):
                if i == j:
                    continue
                transition[i][j] = min(
                    transition[i][j],
                    _box_move_attach_lb(dist_from_end, box_pos_j, goal_info_j),
                )

    full_mask = (1 << num_tasks) - 1
    dp = [[INF] * num_tasks for _ in range(1 << num_tasks)]
    for task_idx in range(num_tasks):
        if start_cost[task_idx] == INF or deliver_cost[task_idx] == INF:
            continue
        dp[1 << task_idx][task_idx] = start_cost[task_idx] + deliver_cost[task_idx]

    for mask in range(1 << num_tasks):
        for last in range(num_tasks):
            current = dp[mask][last]
            if current == INF:
                continue
            for nxt in range(num_tasks):
                if mask & (1 << nxt):
                    continue
                if transition[last][nxt] == INF or deliver_cost[nxt] == INF:
                    continue
                next_mask = mask | (1 << nxt)
                dp[next_mask][nxt] = min(
                    dp[next_mask][nxt],
                    current + transition[last][nxt] + deliver_cost[nxt],
                )

    best = INF
    for last in range(num_tasks):
        if dp[full_mask][last] == INF or end_cost[last] == INF:
            continue
        best = min(best, dp[full_mask][last] + end_cost[last])

    return best
