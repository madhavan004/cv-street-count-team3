"""Temporal split. Frames from the same minute look alike, so a random split overrates the model.

Timeline (fractions of the main clip):  [ train ........ ][gap][ val ][gap][ train ][gap][ test ]
Test is kept for the very end. Val is used for early stopping / tuning. A guard gap of
`gap_s` seconds is left around val and test so no train frame is a neighbour of an evaluation frame.
"""
import numpy as np


def temporal_split(n_frames, fps, n_train=150, n_val=30, n_test=50, gap_s=20, seed=0,
                   val_window=(0.45, 0.58), test_window=(0.75, 1.0)):
    rng = np.random.default_rng(seed)
    dur = n_frames / fps
    val_s = (val_window[0] * dur, val_window[1] * dur)
    test_s = (test_window[0] * dur, test_window[1] * dur)
    t = np.arange(n_frames) / fps

    def inside(w, g=0):
        return (t >= w[0] - g) & (t <= w[1] + g)

    train_mask = ~(inside(val_s, gap_s) | inside(test_s, gap_s))
    pick = lambda mask, n: np.sort(rng.choice(np.flatnonzero(mask), size=min(n, int(mask.sum())), replace=False))
    tr, va, te = pick(train_mask, n_train), pick(inside(val_s), n_val), pick(inside(test_s), n_test)
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    return tr.tolist(), va.tolist(), te.tolist()


def min_gap_seconds(train, other, fps):
    """Smallest distance (s) between a train frame and an evaluation frame. Report it in the README."""
    a, b = np.array(train), np.array(other)
    return float(np.min(np.abs(a[:, None] - b[None, :])) / fps)
