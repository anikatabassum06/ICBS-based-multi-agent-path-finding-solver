"""ICBS entrypoint."""

from searchclient.icbs_search import solve


def icbs(initial_state):
    return solve(initial_state)
