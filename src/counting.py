"""Line-crossing counter shared by the classical baseline and the tracker pipeline.

A crossing is registered when the segment [previous centroid -> current centroid]
intersects the counting line segment A-B. The direction is given by the side
the object comes from, so the two directions are counted separately.
Each track id is counted at most once (a jittering box must not count twice).
"""
from collections import defaultdict


def _side(a, b, p):
    """>0 if p is on the left of the oriented line a->b, <0 on the right."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _segments_intersect(p1, p2, a, b):
    d1, d2 = _side(a, b, p1), _side(a, b, p2)
    d3, d4 = _side(p1, p2, a), _side(p1, p2, b)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


class LineCounter:
    def __init__(self, a, b, labels=("AtoB_left_to_right", "BtoA_right_to_left")):
        self.a, self.b = tuple(a), tuple(b)
        self.labels = labels            # names of the two directions
        self.last = {}                  # track id -> previous centroid
        self.counted = set()            # ids already counted
        self.counts = defaultdict(int)  # (class_name, direction) -> n
        self.events = []                # (frame, track_id, class_name, direction)

    def update(self, frame_idx, track_id, centroid, cls_name="object"):
        prev = self.last.get(track_id)
        self.last[track_id] = centroid
        if prev is None or track_id in self.counted:
            return None
        if _segments_intersect(prev, centroid, self.a, self.b):
            direction = self.labels[0] if _side(self.a, self.b, prev) > 0 else self.labels[1]
            self.counted.add(track_id)
            self.counts[(cls_name, direction)] += 1
            self.events.append((frame_idx, track_id, cls_name, direction))
            return direction
        return None

    def table(self):
        import pandas as pd
        rows = [dict(cls=c, direction=d, count=n) for (c, d), n in sorted(self.counts.items())]
        return pd.DataFrame(rows, columns=["cls", "direction", "count"])


def summarize(events, class_votes, labels):
    """Resolve each counted track id to the MAJORITY class seen over its whole life, then tabulate.
    events: LineCounter.events; class_votes: {track_id: {class_name: n_frames}}."""
    import pandas as pd
    from collections import Counter
    c = Counter()
    for _, tid, _, direction in events:
        votes = class_votes.get(tid, {})
        cls = max(votes, key=votes.get) if votes else "unknown"
        c[(cls, direction)] += 1
    return pd.DataFrame([dict(cls=k[0], direction=k[1], count=v) for k, v in sorted(c.items())],
                        columns=["cls", "direction", "count"])
