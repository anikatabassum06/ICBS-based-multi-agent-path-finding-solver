# frontier.py

import heapq
from abc import ABC, abstractmethod
from collections import deque
from typing import Optional

from searchclient.heuristic import Heuristic
from searchclient.state import State


class Frontier(ABC):
    @abstractmethod
    def add(self, state: State) -> None: ...

    @abstractmethod
    def pop(self) -> State: ...

    @abstractmethod
    def is_empty(self) -> bool: ...

    @abstractmethod
    def size(self) -> int: ...

    @abstractmethod
    def contains(self, state: State) -> bool: ...

    @abstractmethod
    def get_name(self) -> str: ...


class FrontierBFS(Frontier):
    def __init__(self) -> None:
        self.queue: deque[State] = deque()
        self.set: set[State] = set()

    def add(self, state: State) -> None:
        self.queue.append(state)
        self.set.add(state)

    def pop(self) -> State:
        s = self.queue.popleft()
        self.set.remove(s)
        return s

    def is_empty(self) -> bool:
        return len(self.queue) == 0

    def size(self) -> int:
        return len(self.queue)

    def contains(self, state: State) -> bool:
        return state in self.set

    def get_name(self) -> str:
        return "breadth-first search"


class FrontierDFS(Frontier):
    def __init__(self) -> None:
        self.stack: deque[State] = deque()
        self.set: set[State] = set()

    def add(self, state: State) -> None:
        self.stack.append(state)
        self.set.add(state)

    def pop(self) -> State:
        s = self.stack.pop()
        self.set.remove(s)
        return s

    def is_empty(self) -> bool:
        return len(self.stack) == 0

    def size(self) -> int:
        return len(self.stack)

    def contains(self, state: State) -> bool:
        return state in self.set

    def get_name(self) -> str:
        return "depth-first search"


class FrontierBestFirst(Frontier):
    """
    Priority-queue frontier used for A* / Greedy best-first.
    Ordered by heuristic.f(state).
    """
    def __init__(self, heuristic: Heuristic) -> None:
        self.heuristic = heuristic
        self.pq: list[tuple[int, int, State]] = []
        self.set: set[State] = set()
        self._counter = 0

    def add(self, state: State) -> None:
        self._counter += 1
        heapq.heappush(self.pq, (self.heuristic.f(state), self._counter, state))
        self.set.add(state)

    def pop(self) -> State:
        while True:
            _, _, s = heapq.heappop(self.pq)
            if s in self.set:
                self.set.remove(s)
                return s

    def is_empty(self) -> bool:
        return len(self.set) == 0

    def size(self) -> int:
        return len(self.set)

    def contains(self, state: State) -> bool:
        return state in self.set

    def get_name(self) -> str:
        return f"best-first search using {self.heuristic}"
