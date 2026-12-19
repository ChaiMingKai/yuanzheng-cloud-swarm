"""Avoid listing unrelated movement offers during in-memory generation.

The public route verifiers always construct their own, ordinary engines.
This proxy is for search workers which have already selected a move family.
"""
from __future__ import annotations

from copy import copy

from rules_engine import ActionKind, MovementFamily
from rules_engine.movement import MovementModel


class NamedMoves:
    """Dispatch named moves to the same providers the full engine uses."""

    def __init__(self, engine):
        self.base = engine
        self.by_family = {}
        model = engine.movement_model
        for family in model.families():
            view = copy(engine)
            providers = tuple(p for p in model.providers if p.family == family)
            view.movement_model = MovementModel(providers, label=model.label)
            self.by_family[family] = view

    def __getattr__(self, key):
        return getattr(self.base, key)

    def apply(self, state, action, **kwargs):
        family = action.family
        if action.kind == ActionKind.TELEPORT and family is None:
            family = MovementFamily.FIXED_TELEPORT
        if action.kind == ActionKind.SCROLL_TELEPORT and family is None:
            family = MovementFamily.FLYING_RAIJIN
        return self.by_family.get(family, self.base).apply(state, action, **kwargs)


def use_named_moves(session):
    """Enable on one generated session and its clones, never on the model."""
    if not isinstance(session.eng, NamedMoves):
        session.eng = NamedMoves(session.eng)
    return session
