"""Core solver data models, dual-gap ledger, policies, and result serialization."""
from .ledger import compute_dual_ledger
from .model import MapModel, SimSession, StrictZeroSeedGuard, verify_solver_route
from .result import ReplayStep, ResultError, SolverResult, build_step, encode_action, rules_fingerprint, state_digest
from .scenario_policy import SCENARIO_CONDITIONAL_POSITION_ONLY, fixed_teleport_policy
