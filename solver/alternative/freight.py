"""Select cold-crew tours, retaining distinct carrier hand-offs."""
from solver.alternative.run import emit, estimate, finish_sweep, log
from solver.macro.access_tours import tour_portfolio


def optimize(out, fronts, seed):
    states = []
    for i, (value, s, info) in enumerate(fronts[:4]):
        for b, detail in tour_portfolio(s, seed=seed+i, tries=12, keep=2, supply_exits=True):
            states.append((estimate(b), b, dict(split=info, freight=detail)))
            log("tour", i, round(estimate(b)), b.s.day, b.total_otm, b.supply_saved, b.wm_gained,
                b.camp_food_gained)
    if not states:
        raise RuntimeError("No complete tour")
    value, best, meta = max(states, key=lambda x: x[0])
    log("selected", round(value), meta)
    _, r, _ = finish_sweep(best, seed=seed, seconds=4, details={}, price_rounds=1, exchanges=0,
                           suffix=(), region_attempts=8, splice_attempts=8)
    emit(out, "freight", r, meta)
