"""Shared pytest fixtures for Expedition rules engine, simulator, and solver tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rules_engine import CANONICAL_PLAN, RulesEngine, load_data  # noqa: E402


@pytest.fixture(scope="session")
def data():
    return load_data()


@pytest.fixture(scope="session")
def engine(data):
    return RulesEngine(data)


@pytest.fixture(scope="session")
def weekly_plan():
    return CANONICAL_PLAN
