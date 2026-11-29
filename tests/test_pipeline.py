"""Sanity tests on synthetic data (no real footage needed). Run: python -m pytest -q  (or python tests/test_pipeline.py)"""
import sys, tempfile, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from src.counting import LineCounter
from src.baseline import run_baseline
from src.mot_eval import write_mot, score_tracking
from src.split import temporal_split


def test_line_counter_directions_and_once():
    lc = LineCounter((0, 50), (100, 50))
    for f, y in enumerate([20, 40, 60, 80]):          # top -> bottom
        lc.update(f, 1, (50, y), "bike")
    for f, y in enumerate([80, 60, 40, 20]):          # bottom -> top
        lc.update(f, 2, (50, y), "scooter")
    for f, y in enumerate([40, 60, 40, 60]):          # jitters across line: counted once
        lc.update(f, 3, (50, y), "bike")
    assert sum(lc.counts.values()) == 3 and lc.counts[("bike", lc.labels[0])] + lc.counts[("bike", lc.labels[1])] == 2


def synth_frames(n=200, w=320, h=240):
    for i in range(n):
        img = np.full((h, w, 3), 90, np.uint8)
        x = 20 + i * 1.4                      # one object moving left -> right across x=160
        cv2.rectangle(img, (int(x), 100), (int(x) + 30, 130), (240, 240, 240), -1)
        yield i, img


def test_baseline_counts_one_object():
    lc, _ = run_baseline(synth_frames(), (160, 0), (160, 240), warmup=20,
                         box_kwargs=dict(min_area=200))
    assert sum(lc.counts.values()) == 1, lc.counts


def test_mot_eval_perfect_and_split():
    d = tempfile.mkdtemp()
    rows = [(f, 1, 10 + f, 20, 30, 30, 1, 0) for f in range(1, 31)]
    write_mot(rows, d + "/gt.txt"); write_mot(rows, d + "/pr.txt")
    s = score_tracking(d + "/gt.txt", d + "/pr.txt")
    assert abs(s["idf1"] - 1) < 1e-9 and abs(s["mota"] - 1) < 1e-9
    from src.split import min_gap_seconds
    tr, va, te = temporal_split(18000, 30)
    assert (len(tr), len(va), len(te)) == (150, 30, 50)
    assert min_gap_seconds(tr, te, 30) >= 20 and min_gap_seconds(tr, va, 30) >= 20


def test_results_and_summarize():
    from src.results import results_table
    from src.counting import summarize
    truth = dict(bike_dir1=10, bike_dir2=8, scooter_dir1=4, scooter_dir2=2)
    t = results_table(truth, {"m": dict(bike_dir1=12, bike_dir2=6, scooter_dir1=4, scooter_dir2=2)})
    assert t.loc["m", "abs_err_total"] == 4 and t.loc["m", "net_total_err"] == 0   # errors cancel in the total
    df = summarize([(5, 1, "x", "A")], {1: {"bike": 3, "scooter": 9}}, ("A", "B"))
    assert df.iloc[0].cls == "scooter"


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("PASS", k)
