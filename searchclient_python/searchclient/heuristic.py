from abc import ABC, abstractmethod

from searchclient.state import State
from collections import deque


class Heuristic(ABC):
    def __init__(self, initial_state: State) -> None:
        # Pre-processing for agent
        # self.agent_goal_pos = {}
        #
        # for row in range(len(State.goals)):
        #     for col in range(len(State.goals[row])):
        #         g = State.goals[row][col]
        #         if "0" <= g <= "9":
        #             agent = ord(g) - ord("0")
        #             self.agent_goal_pos[agent] = (row, col)
        #
        # self.dist_to_goal = {}
        # for agent, (gr, gc) in self.agent_goal_pos.items():
        #     self.dist_to_goal[agent] = self._precompute_goal_distances(gr, gc)

        #   <------------ Considering one goal state for a specific type of box/object  -------->
        # Preprocessing for BOX goals / Exercise 6 , improved heuristic
        # self.box_goal_pos: dict[str, tuple[int, int]] = {}
        # self.dist_to_box_goal: dict[str, list[list[int]]] = {}
        #
        # # Find goal position for each box letter
        # for row in range(len(State.goals)):
        #     for col in range(len(State.goals[row])):
        #         g = State.goals[row][col]
        #         if "A" <= g <= "Z":
        #             self.box_goal_pos[g] = (row, col)
        #
        # # Precompute BFS distance from each goal letter to all cells
        # for goal_letter, (gr, gc) in self.box_goal_pos.items():
        #     self.dist_to_box_goal[goal_letter] = self._precompute_goal_distances(gr, gc)

      # <------------ Considering multiple goal state for a specific type of box/object  -------->
        self.box_goal_positions: dict[str, list[tuple[int, int]]] = {}
        self.dist_to_box_goal: dict[str, list[list[int]]] = {}

        # Collect all goal state of a letter
        for row in range(len(State.goals)):
            for col in range(len(State.goals[row])):
                g = State.goals[row][col]
                if "A" <= g <= "Z":
                    self.box_goal_positions.setdefault(g, []).append((row, col))

        for letter, goal_cells in self.box_goal_positions.items():
            self.dist_to_box_goal[letter] = self._compute_box_goal_distances(goal_cells)

    def _compute_box_goal_distances(self, sources):
        rows = len(State.walls)
        cols = len(State.walls[0])
        INF = 10**9
        dist = [[INF for _ in range(cols)] for _ in range(rows)]
        q = deque()

        # Initialize all goal states as distance 0
        for (current_row, current_col) in sources:
            dist[current_row][current_col] = 0
            q.append((current_row, current_col))

        directions = [(-1,0),(1,0),(0,-1),(0,1)]

        while q:
            current_row, current_col = q.popleft()
            for delta_row, delta_col in directions:
                new_row, new_col = current_row + delta_row, current_col + delta_col
                if (0 <= new_row < rows and
                    0 <= new_col < cols and
                    not State.walls[new_row][new_col] and
                    dist[new_row][new_col] == INF):
                    dist[new_row][new_col] = dist[current_row][current_col] + 1
                    q.append((new_row, new_col))

        return dist


    def _precompute_goal_distances(self, start_r, start_c):
        rows = len(State.walls)
        cols = len(State.walls[0])
        INF = 10**9
        dist = [[INF for _ in range(cols)] for _ in range(rows)]
        q = deque()
        dist[start_r][start_c] = 0
        q.append((start_r, start_c))
        directions = [(-1,0),(1,0),(0,-1),(0,1)]
        while q:
            current_row, current_col = q.popleft()
            for delta_row, delta_col in directions:
                new_row = current_row + delta_row
                new_col = current_col + delta_col
                if (0 <= new_row < rows and
                        0 <= new_col < cols and
                        not State.walls[new_row][new_col]):
                    if dist[new_row][new_col] == INF:
                        dist[new_row][new_col] = dist[current_row][current_col] + 1
                        q.append((new_row, new_col))
        return dist

    def h(self, state: State) -> int:
        # Goal count heuristic
        # heuristic_value = 0
        # for row in range(len(State.goals)):
        #     for col in range(len(State.goals[row])):
        #         goal = State.goals[row][col]
        #         if "0" <= goal <= "9":
        #             agent = ord(goal) - ord("0")
        #             if not (state.agent_rows[agent] == row and state.agent_cols[agent] == col):
        #                 heuristic_value += 1
        # return heuristic_value

        # Distance Based Heuristic
        # heuristic_value = 0
        # for agent, dist_grid in self.dist_to_goal.items():
        #     r = state.agent_rows[agent]
        #     c = state.agent_cols[agent]
        #     heuristic_value += dist_grid[r][c]
        # return heuristic_value

        # Goal Count Heuristic Agent + Object
        # heuristic_value = 0
        #
        # for row in range(len(State.goals)):
        #     for col in range(len(State.goals[row])):
        #         goal = State.goals[row][col]
        #
        #         # Box goal
        #         if "A" <= goal <= "Z":
        #             if state.boxes[row][col] != goal:
        #                 heuristic_value += 1
        #
        #         # Agent goal
        #         elif "0" <= goal <= "9":
        #             agent = ord(goal) - ord("0")
        #             if not (state.agent_rows[agent] == row and state.agent_cols[agent] == col):
        #                 heuristic_value += 1
        #
        # return heuristic_value

        # Adding reward for reaching goal
        heuristic_value = 0
        bonus_on_goal = 3
        agent_r, agent_c = state.agent_rows[0], state.agent_cols[0]  # Considering only single agent
        LAMBDA = 0.3
        for row in range(len(state.boxes)):
            for col in range(len(state.boxes[row])):
                box = state.boxes[row][col]
                if "A" <= box <= "Z":
                    if State.goals[row][col] == box:
                        heuristic_value -= bonus_on_goal
                        continue
                    dist_grid = self.dist_to_box_goal.get(box)
                    if dist_grid is not None:
                        heuristic_value += dist_grid[row][col]
                    heuristic_value += int(LAMBDA * (abs(agent_r - row) + abs(agent_c - col)))
        return heuristic_value

    @abstractmethod
    def f(self, state: State) -> int: ...

    @abstractmethod
    def __repr__(self) -> str: ...


class HeuristicAStar(Heuristic):
    def __init__(self, initial_state: State) -> None:
        super().__init__(initial_state)

    def f(self, state: State) -> int:
        return state.g + self.h(state)

    def __repr__(self) -> str:
        return "A* evaluation"


class HeuristicWeightedAStar(Heuristic):
    def __init__(self, initial_state: State, w: int) -> None:
        super().__init__(initial_state)
        self.w = w

    def f(self, state: State) -> int:
        return state.g + self.w * self.h(state)

    def __repr__(self) -> str:
        return f"WA*({self.w}) evaluation"


class HeuristicGreedy(Heuristic):
    def __init__(self, initial_state: State) -> None:
        super().__init__(initial_state)

    def f(self, state: State) -> int:
        return self.h(state)

    def __repr__(self) -> str:
        return "greedy evaluation"