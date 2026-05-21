"""Constraint dataclass for ICBS."""

from __future__ import annotations

import sys
from dataclasses import dataclass



@dataclass(frozen=True, slots=True)
class Constraint:
    """
    A single constraint imposed on one agent by the CT (Constraint Tree).

    Constraints are immutable and hashable so they can be stored in
    frozensets on CT nodes.

    Attributes
    ----------
    agent_idx : int
        The agent this constraint applies to.
    kind : str
        One of:
          "vertex" — agent must not occupy (row, col) at `timestep`.
          "box_vertex" — no box may occupy (row, col) at `timestep`.
          "edge"   — agent must not move from (row, col) to (row2, col2)
                     arriving at `timestep`.
          "clear"  — cell (row, col) must be free of boxes from
                     `timestep` onwards (used for box-pushing conflicts).
    timestep : int
        The time step at which the constraint is active.
        For "clear" constraints this is the earliest forbidden timestep.
    row : int
        Row of the constrained cell.
    col : int
        Column of the constrained cell.
    row2 : int | None
        Destination row for edge constraints; None otherwise.
    col2 : int | None
        Destination column for edge constraints; None otherwise.
    """

    agent_idx: int
    kind: str   # "vertex" | "box_vertex" | "edge" | "clear"
    timestep: int
    row: int
    col: int
    row2: int | None = None
    col2: int | None = None

    def __repr__(self) -> str:
        if self.kind == "vertex":
            return f"V(a{self.agent_idx},({self.row},{self.col}),t={self.timestep})"
        if self.kind == "box_vertex":
            return f"BV(a{self.agent_idx},({self.row},{self.col}),t={self.timestep})"
        if self.kind == "clear":
            return f"CLEAR(a{self.agent_idx},({self.row},{self.col}),t>={self.timestep})"
        return (
            f"E(a{self.agent_idx},"
            f"({self.row},{self.col})->({self.row2},{self.col2}),"
            f"t={self.timestep})"
        )
