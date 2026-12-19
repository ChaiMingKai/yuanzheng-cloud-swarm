"""Early supply entry point for the paired opening walks."""

from solver.opening.joint_plan_crossings import crossing_openings


def supplied_openings(blank, seed, *, rounds=1, keep=2):
    yield from crossing_openings(blank, seed, rounds=rounds, keep=keep, early_supply=True)
