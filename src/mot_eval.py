"""Tracking metrics (IDF1, MOTA) from MOT-format files, and detection/track helpers."""
import numpy as np
if not hasattr(np, "asfarray"):  # NumPy 2 (Colab) workaround required by motmetrics
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)
import motmetrics as mm
import pandas as pd


def load_mot(path):
    """MOT txt: frame,id,x,y,w,h,conf,class,vis  (x,y = top-left, pixels)."""
    df = pd.read_csv(path, header=None, usecols=range(6),
                     names=["frame", "id", "x", "y", "w", "h"])
    return df


def write_mot(rows, path):
    """rows: iterable of (frame, id, x, y, w, h, conf, cls). frame is 1-based in MOT."""
    with open(path, "w") as f:
        for fr, tid, x, y, w, h, conf, cls in rows:
            f.write(f"{fr},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{conf:.3f},{cls},-1\n")


def score_tracking(gt_path, pred_path, iou_thr=0.5, frame_range=None):
    gt, pr = load_mot(gt_path), load_mot(pred_path)
    if frame_range:
        lo, hi = frame_range
        gt = gt[(gt.frame >= lo) & (gt.frame <= hi)]
        pr = pr[(pr.frame >= lo) & (pr.frame <= hi)]
    acc = mm.MOTAccumulator(auto_id=False)
    for fr in sorted(set(gt.frame) | set(pr.frame)):
        g, p = gt[gt.frame == fr], pr[pr.frame == fr]
        d = mm.distances.iou_matrix(g[["x", "y", "w", "h"]].values,
                                    p[["x", "y", "w", "h"]].values, max_iou=1 - iou_thr)
        acc.update(g.id.values, p.id.values, d, frameid=fr)
    mh = mm.metrics.create()
    s = mh.compute(acc, metrics=["idf1", "mota", "motp", "num_switches", "num_misses",
                                 "num_false_positives", "mostly_tracked", "mostly_lost"],
                   name="run")
    return s.iloc[0].to_dict()
