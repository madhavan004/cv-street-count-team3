"""Part 1 - classical baseline: MOG2 background subtraction -> contours -> centroid tracker -> line counter."""
import cv2
import numpy as np
from .counting import LineCounter


def make_mog2(history=500, var_threshold=25, detect_shadows=True):
    return cv2.createBackgroundSubtractorMOG2(
        history=history, varThreshold=var_threshold, detectShadows=detect_shadows)


def foreground_boxes(fg_mask, min_area=400, open_k=3, close_k=9, dilate_it=2):
    """Clean the MOG2 mask and return bounding boxes (x, y, w, h) of blobs."""
    # MOG2 marks shadows with 127: keep only sure foreground (255)
    _, m = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    m = cv2.dilate(m, None, iterations=dilate_it)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= min_area]
    return boxes, m


class CentroidTracker:
    """Greedy nearest-centroid association. Deliberately simple: its failures
    (merged blobs, id switches, objects that stop) are what Part 4 fixes."""

    def __init__(self, max_dist=60, max_missed=10):
        self.next_id, self.objs = 0, {}   # id -> dict(c=(x,y), missed=int)
        self.max_dist, self.max_missed = max_dist, max_missed

    def update(self, centroids):
        assigned, out = set(), {}
        for oid, o in list(self.objs.items()):
            best, best_d = None, self.max_dist
            for j, c in enumerate(centroids):
                if j in assigned:
                    continue
                d = np.hypot(c[0] - o["c"][0], c[1] - o["c"][1])
                if d < best_d:
                    best, best_d = j, d
            if best is None:
                o["missed"] += 1
                if o["missed"] > self.max_missed:
                    del self.objs[oid]
            else:
                assigned.add(best)
                o.update(c=centroids[best], missed=0)
                out[oid] = centroids[best]
        for j, c in enumerate(centroids):
            if j not in assigned:
                self.objs[self.next_id] = dict(c=c, missed=0)
                out[self.next_id] = c
                self.next_id += 1
        return out


def run_baseline(frames, line_a, line_b, mog2_kwargs=None, box_kwargs=None, tracker_kwargs=None,
                 warmup=50):
    """frames: iterable of (idx, bgr). Returns (LineCounter, per-frame list of boxes)."""
    bg = make_mog2(**(mog2_kwargs or {}))
    trk = CentroidTracker(**(tracker_kwargs or {}))
    counter = LineCounter(line_a, line_b)
    log = []
    for n, (idx, frame) in enumerate(frames):
        fg = bg.apply(frame)
        if n < warmup:          # let the background model settle
            continue
        boxes, _ = foreground_boxes(fg, **(box_kwargs or {}))
        cents = [(x + w / 2, y + h / 2) for x, y, w, h in boxes]
        tracks = trk.update(cents)
        for tid, c in tracks.items():
            counter.update(idx, tid, c, "object")   # MOG2 cannot tell bike from scooter
        log.append((idx, boxes))
    return counter, log
