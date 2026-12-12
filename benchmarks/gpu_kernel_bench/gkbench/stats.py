import math
import statistics

def median(xs):
    if not xs:
        raise ValueError("empty sample")
    return statistics.median(xs)

def mad(xs):
    m = median(xs)
    return median([abs(float(x) - m) for x in xs])

def percentile(xs, p):
    if not xs or not 0 <= p <= 100:
        raise ValueError("invalid percentile input")
    xs = sorted(float(x) for x in xs)
    rank = (len(xs) - 1) * p / 100
    lo, hi = math.floor(rank), math.ceil(rank)
    return xs[lo] if lo == hi else xs[lo] + (xs[hi] - xs[lo]) * (rank - lo)

def summarize(xs):
    return {"count": len(xs), "median": median(xs), "mad": mad(xs),
            "p50": percentile(xs, 50), "p95": percentile(xs, 95),
            "min": min(xs), "max": max(xs)}
