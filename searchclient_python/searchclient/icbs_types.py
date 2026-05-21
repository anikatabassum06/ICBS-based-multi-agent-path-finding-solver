"""Shared ICBS data types."""

from __future__ import annotations

from dataclasses import dataclass, field

from searchclient.state import State
from searchclient.icbs_lowlevel_api import Constraint


@dataclass(slots=True)
class Conflict:
    """
    Represents a conflict between two agents at a specific timestep.

    Attributes
    ----------
    agent_i, agent_j : int
        The two agents involved in the conflict (agent_i < agent_j by convention
        for vertex conflicts; ordering may differ for edge/follow).
    timestep : int
        The time step at which the conflict occurs.
    kind : str
        One of "vertex", "edge", or "follow".
    constraints : list[Constraint]
        The pair of constraints (one per agent) that would resolve this conflict
        if added to a child CT node.
    row, col : int | None
        Cell coordinates for vertex / follow conflicts.
    row_i_from, col_i_from, row_i_to, col_i_to : int | None
        Edge endpoints for agent_i in edge / follow conflicts.
    row_j_from, col_j_from, row_j_to, col_j_to : int | None
        Edge endpoints for agent_j in edge / follow conflicts.
    """

    agent_i: int
    agent_j: int
    timestep: int
    kind: str  # "vertex" | "edge" | "follow"
    constraints: list[Constraint]
    constraint_sets: tuple[tuple[Constraint, ...], ...] | None = None
    row: int | None = None
    col: int | None = None
    row_i_from: int | None = None
    col_i_from: int | None = None
    row_i_to: int | None = None
    col_i_to: int | None = None
    row_j_from: int | None = None
    col_j_from: int | None = None
    row_j_to: int | None = None
    col_j_to: int | None = None

    def __repr__(self) -> str:
        return f"Conflict({self.kind},a{self.agent_i},a{self.agent_j},t={self.timestep})"

    def branches(self) -> tuple[tuple[Constraint, ...], ...]:
        if self.constraint_sets is not None:
            return self.constraint_sets
        return tuple((constraint,) for constraint in self.constraints)



@dataclass(order=True, slots=True)
class CTNode:
    """
    A node in the Constraint Tree (CT) used by CBS / ICBS.

    The node is orderable by (cost, tie) so it can be pushed directly onto
    a Python heapq min-heap.  All other fields are excluded from comparison.

    Attributes
    ----------
    cost : int
        Sum-of-costs of the current solution (lower is better).
    tie : int
        Insertion counter used to break cost ties in FIFO order.
    constraints : frozenset[Constraint]
        All constraints accumulated from the root to this node.
    solution : dict[int, list[State] | None]
        Current per-agent path (list of States).  None means unsolvable.
    groups : tuple[tuple[int, ...], ...]
        Current MA-CBS agent groups.  Each inner tuple is one meta-agent.
    merge_counts : dict[tuple[int, int], int]
        How many times each agent-pair has been split; drives the merge
        threshold for MA-CBS.
    mdd_cache : dict[tuple[int, int], dict[int, set[tuple[int, int]]]]
        Per-node MDD cache keyed by (agent_idx, path_cost).  Inherited from
        the parent node and invalidated for re-planned agents on child
        creation.
    """

    cost: int
    tie: int
    constraints: frozenset[Constraint] = field(compare=False)
    solution: dict[int, list[State] | None] = field(compare=False)
    groups: tuple[tuple[int, ...], ...] = field(compare=False)
    merge_counts: dict[tuple[int, int], int] = field(compare=False)
    mdd_cache: dict[tuple[int, int], dict[int, set[tuple[int, int]]]] = field(compare=False)
