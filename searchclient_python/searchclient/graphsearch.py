import sys
import time

from searchclient import memory
from searchclient.action import Action
from searchclient.frontier import Frontier
from searchclient.state import State
from searchclient.icbs_entrypoint import icbs

start_time = time.perf_counter()


def search(initial_state: State, frontier: Frontier) -> list[list[Action]] | None:
    if len(initial_state.agent_rows) > 1:
        num_agents = len(initial_state.agent_rows)
        print(
            f"Multi-agent level detected ({num_agents} agents). Running ICBS.",
            file=sys.stderr,
            flush=True,
        )
        return icbs(initial_state)

    print(f"Single-agent level. Using {frontier.get_name()}.", file=sys.stderr, flush=True)
    iterations = 0
    frontier.add(initial_state)
    explored: set[State] = set()

    while True:
        iterations += 1
        if iterations % 1000 == 0:
            print_search_status(explored, frontier)

        if memory.get_usage() > memory.max_usage:
            print_search_status(explored, frontier)
            print("Maximum memory usage exceeded.", file=sys.stderr, flush=True)
            return None

        if frontier.is_empty():
            print_search_status(explored, frontier)
            return None

        state = frontier.pop()
        if state.is_goal_state():
            print_search_status(explored, frontier)
            return state.extract_plan()

        explored.add(state)
        for child in state.get_expanded_states():
            if child not in explored and not frontier.contains(child):
                frontier.add(child)


def print_search_status(explored: set[State], frontier: Frontier) -> None:
    elapsed_time = time.perf_counter() - start_time
    print(f"[Alloc: {memory.get_usage():4.2f} MB, MaxAlloc: {memory.max_usage:4.2f} MB] #Expanded: {len(explored):8,}, #Frontier: {frontier.size():8,}, #Generated: {len(explored) + frontier.size():8,}, Time: {elapsed_time:3.3f} s", file=sys.stderr, flush=True)
