"""Small linear model bridge for integral network-flow subproblems."""

from __future__ import annotations

import warnings
from numbers import Integral

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


class LinearSolution:
    """Send a strictly linear CP-SAT model to the mixed integer solver."""

    def __init__(self, seconds, seed, *, auxiliary=()):
        self.seconds = seconds
        self.seed = seed
        self.auxiliary = frozenset(auxiliary)

    def solve(self, model, *, relax=False):
        from ortools.sat.python import cp_model as cp

        p = model.proto
        n = len(p.variables)
        cost = p.floating_point_objective
        if not cost.vars or cost.maximize:
            raise ValueError("Requires floating point linear minimization")
        obj = np.zeros(n)
        for i, c in zip(cost.vars, cost.coeffs):
            obj[i] += float(c)
        lb = np.zeros(n)
        ub = np.zeros(n)
        for i, v in enumerate(p.variables):
            if len(v.domain) != 2:
                raise ValueError("A variable has a disjoint domain")
            lb[i], ub[i] = v.domain
        cols = []
        rows = []
        weights = []
        lower = []
        upper = []
        for c in p.constraints:
            if len(c.enforcement_literal):
                raise ValueError("Linear rows cannot be conditional")
            if c.has_linear():
                e = c.linear
                if len(e.domain) != 2:
                    raise ValueError("A row has a disjoint domain")
                rows.extend([len(lower)] * len(e.vars))
                cols.extend(e.vars)
                weights.extend(e.coeffs)
                l, u = e.domain
                lower.append(l if l > -(1 << 61) else -np.inf)
                upper.append(u if u < (1 << 61) else np.inf)
            elif c.has_bool_or():
                lit = list(c.bool_or.literals)
                if not lit:
                    return cp.INFEASIBLE
                rows.extend([len(lower)] * len(lit))
                cols.extend(j if j >= 0 else -j - 1 for j in lit)
                weights.extend(1.0 if j >= 0 else -1.0 for j in lit)
                lower.append(1 - sum(1 for j in lit if j < 0))
                upper.append(np.inf)
            else:
                raise ValueError(f"Nonlinear input: {str(c)[:58]}")
        mat = coo_matrix(
            (np.array(weights, dtype=float), (rows, cols)), shape=(len(lower), n)
        ).tocsc()
        integral = np.ones(n, np.uint8)
        if self.auxiliary:
            integral[list(self.auxiliary)] = 0
        if relax:
            integral.fill(0)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Unrecognized options detected.*",
                category=RuntimeWarning,
            )
            res = milp(
                obj,
                integrality=integral,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(mat, lower, upper),
                options={
                    "threads": 1,
                    "random_seed": self.seed,
                    "time_limit": self.seconds,
                    "mip_rel_gap": 0.003,
                },
            )
        if res.x is None:
            return cp.INFEASIBLE if res.status == 2 else cp.UNKNOWN
        x = np.where(integral, np.rint(res.x), res.x)
        if np.max(abs(res.x - x)) > 0.0001:
            return cp.UNKNOWN
        value = mat @ x
        eps = 1e-5 if self.auxiliary or relax else 0
        if (
            np.any(value + eps < lower)
            or np.any(value - eps > upper)
            or np.any(x < lb - eps)
            or np.any(x > ub + eps)
        ):
            raise ArithmeticError("Rounded network model violates a constraint")
        self.x = x
        self.relax=relax
        self.objective_value = float(obj @ x) + cost.offset
        return cp.OPTIMAL if res.status == 0 else cp.FEASIBLE

    @staticmethod
    def status_name(answer):
        return answer.name

    def value(self, x):
        if self.relax:
            raise ValueError("Cannot extract a route from the relaxation")
        if isinstance(x, Integral):
            return int(x)
        from ortools.sat.python import cp_model as cp

        if hasattr(x, "index") and isinstance(x.index, Integral):
            if x.index in self.auxiliary:
                raise ValueError("Cannot extract a route from continuous variables")
            return int(self.x[x.index])
        lin = cp.FlatIntExpr(x)
        if any(v.index in self.auxiliary for v in lin.vars):
            raise ValueError("Cannot extract a route from continuous variables")
        return sum(
            int(self.x[v.index]) * int(c) for v, c in zip(lin.vars, lin.coeffs)
        ) + int(lin.offset)
