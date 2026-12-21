"""
Twenty-four foot columns that go with the sixteen of make_features.py.

The sixteen describe the whole body and know the foot only by its ankle. A foot
lands on its heel or its toe, and the ankle can still be well off the ground
when that happens, so these add the ankle, heel and toe of both feet:

    ft_<front|back>_<ankle|heel|toe>_x    ahead of the hips, in torso lengths
    ft_<front|back>_<ankle|heel|toe>_y    below (+) or above (-) the ground line
    ft_..._dx, ft_..._dy                  movement per frame, times ten

Front and back are decided in every frame by which ankle is further forward, as
in make_features.py. One torso length and one ground line are used for the
whole clip: the median torso, and the 95th percentile of the toe heights. The
columns therefore need EVERY frame of the clip, not the subsampled frames.

docs/js/core.js holds the same code for the website; webtest/check_port.mjs
checks that the two agree.
"""
import numpy as np

L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
LEFT, RIGHT = (27, 29, 31), (28, 30, 32)          # ankle, heel, toe
NAMES = [f"ft_{s}_{p}_{c}" for s in ("front", "back")
         for p in ("ankle", "heel", "toe") for c in ("x", "y")]
NAMES += [n[:-1] + "d" + n[-1] for n in NAMES]


def foot_columns(P):
    """P: frames x 33 x 2, aspect-corrected and mirrored to travel left to right.
    Returns frames x 24, in the order of NAMES."""
    P = np.asarray(P, dtype=float)
    hip = (P[:, L_HIP] + P[:, R_HIP]) / 2
    sh = (P[:, L_SH] + P[:, R_SH]) / 2
    T = float(np.median(np.linalg.norm(sh - hip, axis=1)))
    left, right = P[:, LEFT] / T, P[:, RIGHT] / T                  # n x 3 x 2
    lead = (left[:, 0, 0] >= right[:, 0, 0])[:, None, None]
    raw = np.concatenate([np.where(lead, left, right),
                          np.where(lead, right, left)], axis=1)    # n x 6 x 2
    ground = np.percentile(np.concatenate([left[:, 2, 1], right[:, 2, 1]]), 95)
    pos = raw.copy()
    pos[:, :, 0] -= hip[:, [0]] / T
    pos[:, :, 1] -= ground
    n = len(P)
    return np.concatenate([pos.reshape(n, 12),
                           np.gradient(raw, axis=0).reshape(n, 12) * 10], axis=1)
