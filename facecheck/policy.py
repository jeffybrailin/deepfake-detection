"""Published decision policy for the active stack.

The score formula is unchanged. Standard uses the published 0.5 operating
point from stack.json. The weak band is pre-specified. It was not fit on the
test split or on any individual photograph. Strict tails are the values stored
in stack.joblib.
"""

STANDARD_THRESHOLD = 0.5
WEAK_LOW = 0.35
WEAK_HIGH = 0.65
MODEL_VERSION = 'stack-v1'
CALIBRATION = 'Platt scaling, fit on the held-out calibration split'
LIMITATION = 'Experimental score. This is not proof of authenticity or manipulation.'


def decide(p, lo, hi):
    p = float(p)
    lo = float(lo)
    hi = float(hi)
    standard = 'LIKELY_FAKE' if p >= STANDARD_THRESHOLD else 'LIKELY_REAL'
    if p <= lo or p >= hi:
        strength = 'strong'
    elif WEAK_LOW < p < WEAK_HIGH:
        strength = 'weak'
    else:
        strength = 'moderate'
    if p <= lo:
        strict, strict_strength = 'LIKELY_REAL', 'strong'
    elif p >= hi:
        strict, strict_strength = 'LIKELY_FAKE', 'strong'
    else:
        strict, strict_strength = 'INCONCLUSIVE', None
    return {
        'standard': {'result': standard, 'strength': strength},
        'strict': {'result': strict, 'strength': strict_strength},
    }
