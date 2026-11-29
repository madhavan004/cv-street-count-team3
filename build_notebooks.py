"""Regenerates the 4 notebooks. Edit here or directly in Jupyter - both fine."""
import nbformat as nbf
from pathlib import Path

def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return n
md = lambda s: ("md", s.strip("\n"))
code = lambda s: ("code", s.strip("\n"))

CONFIG = '''
import sys, json, time
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))                    # so `import src...` works

# ---------- EDIT THESE after Part 1 (everything else reads from config.json) ----------
CFG_PATH = ROOT / "config.json"
DEFAULT = dict(
    video_main = "videos/main.mp4",              # relative to the repo root. NOT in Git (see .gitignore): share by link
    video_hard = "videos/hard.mp4",
    line_a = [0, 0], line_b = [0, 0],            # counting line, pixel coords on the FULL-res frame (see 01 cell "pick the line")
    dir_names = ["dir1_toward_camera", "dir2_away_from_camera"],
    # Hand count on the main clip: truth you counted yourselves, TWO people independently (report disagreement!)
    truth_main = dict(bike_dir1=0, bike_dir2=0, scooter_dir1=0, scooter_dir2=0),
    truth_hard = dict(bike_dir1=0, bike_dir2=0, scooter_dir1=0, scooter_dir2=0),
    clip_minutes = 10,
)
if not CFG_PATH.exists():
    CFG_PATH.write_text(json.dumps(DEFAULT, indent=2))
CFG = json.loads(CFG_PATH.read_text())
VIDEO_MAIN, VIDEO_HARD = ROOT / CFG["video_main"], ROOT / CFG["video_hard"]
LINE_A, LINE_B = tuple(CFG["line_a"]), tuple(CFG["line_b"])
DIRS = CFG["dir_names"]
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
'''

# ------------------------------------------------------------------ 01
n1 = nb([
md("""
# 01 · Scene, Question and Classical Baseline (Part 1)

**Question.** How many **bicycles** and how many **scooters** cross a line on the street corner in 10 minutes, **in each direction**?
(Four numbers: `bike_dir1, bike_dir2, scooter_dir1, scooter_dir2`.)

**Milestone for this notebook:** scene + question + both clips filmed; classical baseline and its error against a hand count.

Checklist before running: fixed camera, 1080p, main clip ≈ 10 min, hard clip (night / rain / other angle / crowd) kept aside, no faces published, videos **not** in Git.
"""),
code(CONFIG),
code('''
import cv2, numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.video_utils import video_info, iter_frames
from src.baseline import run_baseline, make_mog2, foreground_boxes
from src.results import results_table, CELLS
for name, p in [("main", VIDEO_MAIN), ("hard", VIDEO_HARD)]:
    print(name, p.name, video_info(p))
'''),
md("""
## 1. Pick the counting line
Show a frame, choose two points A and B so that every object going through the lane crosses the segment, then write them in `config.json`.
Put the line **where objects are large, unoccluded and moving at a steady speed** (not at a crossing where they stop).
"""),
code('''
first = next(iter_frames(VIDEO_MAIN, start=300))[1]
fig, ax = plt.subplots(figsize=(10, 6)); ax.imshow(first[..., ::-1]); ax.set_title("pick the line: read pixel coordinates from the axes")
if LINE_A != LINE_B: ax.plot(*zip(LINE_A, LINE_B), "r-", lw=3)
plt.show()
'''),
md("""
## 2. Ground truth: the hand count
Two members watch the clip **independently**, count the four numbers, then reconcile. Write both counts and the final truth in `config.json → truth_main`.
Report the disagreement between counters: it is the **floor** of your measurable error.
"""),
code('''
print("truth_main:", CFG["truth_main"], "| total =", sum(CFG["truth_main"].values()))
assert sum(CFG["truth_main"].values()) > 0, "fill truth_main in config.json (hand count) before evaluating"
'''),
md("""
## 3. Baseline: MOG2 → contours → centroid tracker → line counting
MOG2 cannot tell a bike from a scooter, so the baseline can only count **objects** per direction. The class split is what the detector brings in Part 3. Compare on the **total per direction**.
"""),
code('''
STRIDE, SCALE = 1, 0.5                              # work at half resolution for speed; scale the line accordingly
size = None
info = video_info(VIDEO_MAIN); size = (int(info["width"] * SCALE), int(info["height"] * SCALE))
sa, sb = (LINE_A[0]*SCALE, LINE_A[1]*SCALE), (LINE_B[0]*SCALE, LINE_B[1]*SCALE)

t0 = time.time()
counter, log = run_baseline(iter_frames(VIDEO_MAIN, stride=STRIDE, resize=size), sa, sb,
        mog2_kwargs=dict(history=500, var_threshold=25, detect_shadows=True),
        box_kwargs=dict(min_area=400, close_k=9),   # min blob area in px at the WORKING resolution: tune it (see section 5)
        tracker_kwargs=dict(max_dist=60, max_missed=10))
t_baseline = time.time() - t0
print(counter.table(), f"\\n{t_baseline:.0f} s")
'''),
code('''
d = {f"{c}": 0 for c in ["dir1", "dir2"]}
for (cls, direction), n in counter.counts.items():
    d["dir1" if direction == counter.labels[0] else "dir2"] += n
truth = CFG["truth_main"]
truth_obj = dict(dir1=truth["bike_dir1"] + truth["scooter_dir1"], dir2=truth["bike_dir2"] + truth["scooter_dir2"])
res = pd.DataFrame({"truth": truth_obj, "mog2": d}); res["error"] = res.mog2 - res.truth; res["error_%"] = (100*res.error/res.truth).round(1)
res
'''),
md("""
## 4. Where does it fail? (Write this down: it is the motivation for every later stage)
Save frames that illustrate each failure type. Typical ones: **merged blobs** (two bikes → one box → under-count), **split blobs** (one object → two boxes → over-count),
**shadows / headlights / swaying trees** (false objects), **objects that stop** (absorbed into the background), **camera exposure change**.
"""),
code('''
fail_dir = OUT / "failure_frames_baseline"; fail_dir.mkdir(exist_ok=True)
# Heuristic: frames with the most blobs and frames with 0 blobs while an event of the counter happened
nblobs = np.array([len(b) for _, b in log]); idx = [i for i, _ in log]
cand = list(np.argsort(-nblobs)[:6])
cap = cv2.VideoCapture(str(VIDEO_MAIN))
for k in cand:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx[k]); ok, fr = cap.read()
    for (x, y, w, h) in log[k][1]:
        s = 1/SCALE; cv2.rectangle(fr, (int(x*s), int(y*s)), (int((x+w)*s), int((y+h)*s)), (0, 0, 255), 3)
    cv2.imwrite(str(fail_dir / f"many_blobs_{idx[k]:06d}.jpg"), fr)
cap.release(); print("saved to", fail_dir, "- look at them, classify each failure, keep the best 3 for the defense")
'''),
md("""
## 5. Sensitivity of the baseline (be ready to predict these at the defense)
Sweep `varThreshold` and `min_area`: predict first, then run. Which direction does the count move and why?
"""),
code('''
rows = []
clip = list(iter_frames(VIDEO_MAIN, stride=2, resize=size, end=int(info["fps"]*120)))   # 2-minute excerpt to keep it fast
for vt in (16, 25, 50):
    for ma in (200, 800, 2000):
        c, _ = run_baseline(clip, sa, sb, mog2_kwargs=dict(var_threshold=vt), box_kwargs=dict(min_area=ma), warmup=25)
        rows.append(dict(varThreshold=vt, min_area=ma, total=sum(c.counts.values())))
pd.DataFrame(rows).pivot(index="varThreshold", columns="min_area", values="total")
'''),
code('''
json.dump(dict(dir1=d["dir1"], dir2=d["dir2"], time_s=t_baseline), open(OUT / "baseline_mog2.json", "w"))
'''),
md("""
### Conclusion to write in the README (fill with your numbers)
* Baseline error on the main clip: `__ %` (per direction: `__`, `__`).
* It cannot separate bikes from scooters → question not answerable by this stage alone.
* Dominant failure modes (with frames): `__`.
"""),
])

# ------------------------------------------------------------------ 02
n2 = nb([
md("""
# 02 · Annotation and Temporal Split (Part 2)

**Milestone:** annotated frames, split in time; a first classifier if your pipeline has one.

Classes: `0 = bike`, `1 = scooter` (add `2 = pedestrian` only if pedestrians block the line and cause false counts).

Rules we follow and must be able to justify:
* ~150 train + ~30 val + ~50 test frames; **test frames come from other minutes** than train/val (neighbouring frames look alike → a random split overrates the model).
* A guard gap of ≥ 20 s between any train frame and any val/test frame.
* Pre-labeling with a pretrained YOLO is allowed; we **count the boxes we had to correct**.
"""),
code(CONFIG),
code('''
import shutil, numpy as np, pandas as pd
from src.video_utils import video_info, extract_frames
from src.split import temporal_split, min_gap_seconds
info = video_info(VIDEO_MAIN); fps, n = info["fps"], info["n_frames"]
train, val, test = temporal_split(n, fps, n_train=150, n_val=30, n_test=50, gap_s=20, seed=0)
print(len(train), len(val), len(test), "| smallest train-test gap:", round(min_gap_seconds(train, test, fps), 1), "s",
      "| train-val gap:", round(min_gap_seconds(train, val, fps), 1), "s")
'''),
code('''
DS = ROOT / "data" / "dataset"
for split, idx in [("train", train), ("val", val), ("test", test)]:
    (DS / "images" / split).mkdir(parents=True, exist_ok=True); (DS / "labels" / split).mkdir(parents=True, exist_ok=True)
    extract_frames(VIDEO_MAIN, idx, DS / "images" / split, prefix="main")
json.dump(dict(train=train, val=val, test=test, fps=fps), open(ROOT / "data" / "split.json", "w"))
print("frames written under", DS)
'''),
md("""
## Pre-label with a pretrained YOLO, then correct in CVAT (or Roboflow)
1. The cell below writes **pre-labels** in YOLO format into `labels/…` (COCO `bicycle` → bike, `motorcycle` → scooter: a *rough* mapping, it is wrong for kick-scooters, which is exactly why we fine-tune).
2. Import images + pre-labels into CVAT, fix boxes, export as **YOLO 1.1**, copy back over `labels/…`.
3. Run the **correction count** cell: how many boxes were added / deleted / moved.
"""),
code('''
from ultralytics import YOLO
COCO2OURS = {1: 0, 3: 1}                           # bicycle -> bike, motorcycle -> scooter
pre = YOLO("yolo11n.pt")
PRE = ROOT / "data" / "prelabels"
for split in ("train", "val", "test"):
    (PRE / split).mkdir(parents=True, exist_ok=True)
    for img in sorted((DS / "images" / split).glob("*.jpg")):
        r = pre.predict(img, conf=0.25, classes=list(COCO2OURS), verbose=False)[0]
        with open(PRE / split / (img.stem + ".txt"), "w") as f:
            for c, b in zip(r.boxes.cls.int().tolist(), r.boxes.xywhn.tolist()):
                f.write(f"{COCO2OURS[c]} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}\\n")
print("pre-labels in", PRE)
'''),
code('''
# AFTER correcting in CVAT: how much work did the pre-labels save, and how good are they?
def read(p):
    return [tuple(map(float, l.split())) for l in p.read_text().splitlines()] if p.exists() else []
def iou(a, b):
    ax1, ay1, ax2, ay2 = a[1]-a[3]/2, a[2]-a[4]/2, a[1]+a[3]/2, a[2]+a[4]/2
    bx1, by1, bx2, by2 = b[1]-b[3]/2, b[2]-b[4]/2, b[1]+b[3]/2, b[2]+b[4]/2
    iw, ih = max(0, min(ax2, bx2)-max(ax1, bx1)), max(0, min(ay2, by2)-max(ay1, by1)); i = iw*ih
    return i / (a[3]*a[4] + b[3]*b[4] - i + 1e-9)
kept = relabeled = deleted = added = 0
for split in ("train", "val", "test"):
    for p in (PRE / split).glob("*.txt"):
        pre_b, fin_b = read(p), read(DS / "labels" / split / p.name)
        used = set()
        for a in pre_b:
            m = [(iou(a, b), j) for j, b in enumerate(fin_b) if j not in used and iou(a, b) > 0.5]
            if not m: deleted += 1; continue
            _, j = max(m); used.add(j)
            if fin_b[j][0] == a[0]: kept += 1
            else: relabeled += 1
        added += len(fin_b) - len(used)
tot_final = kept + relabeled + added
print(dict(kept=kept, class_changed=relabeled, deleted=deleted, added=added, final_boxes=tot_final,
           corrected_share=round(100*(relabeled+deleted+added)/max(1, tot_final), 1)))
'''),
md("""
## Dataset statistics (put the table in the README)
Class balance matters: if scooters are 10 % of the boxes, mAP for `scooter` will be noisy, and per-class AP must be reported, not just the mean.
"""),
code('''
rows = []
for split in ("train", "val", "test"):
    labs = [l for p in (DS / "labels" / split).glob("*.txt") for l in read(p)]
    cls = pd.Series([int(l[0]) for l in labs]).value_counts().reindex([0, 1]).fillna(0).astype(int)
    rows.append(dict(split=split, images=len(list((DS/"images"/split).glob("*.jpg"))), bike=cls[0], scooter=cls[1]))
stats = pd.DataFrame(rows); stats
'''),
code('''
(ROOT / "data" / "dataset.yaml").write_text(f"""path: {DS.resolve()}
train: images/train
val: images/val
test: images/test
names:
  0: bike
  1: scooter
""")
print((ROOT / "data" / "dataset.yaml").read_text())
'''),
md("""
## Optional: classifier of detected objects (only if the detector confuses bike/scooter)
Crop each ground-truth box, train a **transfer-learning** classifier (MobileNetV3-small, frozen backbone first, then fine-tune), evaluate on **test-minute** crops only.
Keep it only if it **beats the detector's own class decision** on the test crops; otherwise say so in the README. That is a result too.
"""),
code('''
import torch, torch.nn as nn, torchvision as tv
from torch.utils.data import Dataset, DataLoader
def crops(split):
    out = []
    for p in sorted((DS / "images" / split).glob("*.jpg")):
        im = cv2.imread(str(p)); H, W = im.shape[:2]
        for c, x, y, w, h in read(DS / "labels" / split / (p.stem + ".txt")):
            x1, y1, x2, y2 = int((x-w/2)*W), int((y-h/2)*H), int((x+w/2)*W), int((y+h/2)*H)
            cr = im[max(0,y1):y2, max(0,x1):x2]
            if cr.size: out.append((cv2.resize(cr[..., ::-1], (96, 96)), int(c)))
    return out
class DS_(Dataset):
    def __init__(s, items, aug): s.items, s.aug = items, aug
    def __len__(s): return len(s.items)
    def __getitem__(s, i):
        x, y = s.items[i]; x = torch.tensor(x.copy()).permute(2, 0, 1).float() / 255
        if s.aug and torch.rand(1) < 0.5: x = x.flip(2)
        return (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None], y
tr, va, te = crops("train"), crops("val"), crops("test")
net = tv.models.mobilenet_v3_small(weights=tv.models.MobileNet_V3_Small_Weights.DEFAULT)
for p in net.parameters(): p.requires_grad = False
net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 2)
opt = torch.optim.AdamW(net.classifier.parameters(), lr=1e-3)
def run(items, train):
    net.train(train); dl = DataLoader(DS_(items, train), batch_size=32, shuffle=train); ok = n = 0
    for x, y in dl:
        with torch.set_grad_enabled(train):
            o = net(x); loss = nn.functional.cross_entropy(o, y)
            if train: opt.zero_grad(); loss.backward(); opt.step()
        ok += (o.argmax(1) == y).sum().item(); n += len(y)
    return ok / max(1, n)
for ep in range(15): a = run(tr, True); v = run(va, False)
print("train acc", round(a, 3), "val acc", round(v, 3), "| test acc", round(run(te, False), 3), "(report test ONCE, at the end)")
'''),
])

# ------------------------------------------------------------------ 03
n3 = nb([
md("""
# 03 · Fine-Tuned Detector and Multimodal LLM Baseline (Part 3)

**Milestone:** the fine-tuned detector and its mAP; the multimodal LLM baseline.

Protocol (so the numbers can be trusted): hyper-parameters chosen on **val**, the **test** set is evaluated once per model at the end.
"""),
code(CONFIG),
code('''
from ultralytics import YOLO
import pandas as pd, numpy as np, cv2, shutil
DATA = ROOT / "data" / "dataset.yaml"
'''),
md("""
## 1. Pretrained YOLO11n on our test frames (zero-shot)
The COCO model has no `scooter` class. We evaluate it with a **class remap** (`bicycle`→bike, `motorcycle`→scooter) on a copy of the test labels written with COCO ids.
"""),
code('''
COCO_IDS = {0: 1, 1: 3}    # ours -> COCO (bicycle=1, motorcycle=3)
base = YOLO("yolo11n.pt")
CO = ROOT / "data" / "dataset_coco_ids"
for split in ("val", "test"):
    (CO / "labels" / split).mkdir(parents=True, exist_ok=True)
    if not (CO / "images" / split).exists(): (CO / "images").mkdir(exist_ok=True); (CO / "images" / split).symlink_to((ROOT/"data"/"dataset"/"images"/split).resolve())
    for p in (ROOT / "data" / "dataset" / "labels" / split).glob("*.txt"):
        out = [f"{COCO_IDS[int(l.split()[0])]} " + " ".join(l.split()[1:]) for l in p.read_text().splitlines() if l.strip()]
        (CO / "labels" / split / p.name).write_text("\\n".join(out))
names80 = "\\n".join(f"  {i}: {n}" for i, n in base.names.items())
(ROOT / "data" / "dataset_coco.yaml").write_text(f"path: {CO.resolve()}\\ntrain: images/val\\nval: images/val\\ntest: images/test\\nnames:\\n{names80}\\n")
mp = base.val(data=str(ROOT / "data" / "dataset_coco.yaml"), split="test", imgsz=768, conf=0.001, plots=False, verbose=False)
# only classes 1 and 3 are present in the labels: read their AP from the per-class arrays
ap50_pre = dict(zip(mp.box.ap_class_index.tolist(), mp.box.ap50.tolist())); ap_pre = dict(zip(mp.box.ap_class_index.tolist(), mp.box.ap.tolist()))
print("pretrained AP50 per class:", ap50_pre, "\\nAP50-95:", ap_pre)
'''),
md("""
## 2. Fine-tune YOLO11n on our frames
Choices to **justify at the defense** (write one sentence each in the README): model size `n` (CPU/laptop-friendly, only ~150 images), `imgsz=768` (small objects at distance), `epochs` + `patience` (early stopping on val), augmentations (no vertical flip: bikes are never upside-down; mosaic helps with few images), `seed` fixed.
Run on a **Colab GPU** if no GPU is available locally.
"""),
code('''
model = YOLO("yolo11n.pt")
tr = model.train(data=str(DATA), epochs=60, patience=15, imgsz=768, batch=16, seed=0, flipud=0.0, fliplr=0.5,
                 mosaic=1.0, project=str(OUT / "runs"), name="ft_yolo11n", exist_ok=True)
best = YOLO(OUT / "runs" / "ft_yolo11n" / "weights" / "best.pt")
'''),
code('''
mf = best.val(data=str(DATA), split="test", imgsz=768, conf=0.001, plots=True, verbose=False)
tab = pd.DataFrame({
    "class": ["bike", "scooter", "ALL (mean)"],
    "AP50 pretrained (remapped)":  [ap50_pre.get(1, np.nan), ap50_pre.get(3, np.nan), np.nanmean([ap50_pre.get(1, np.nan), ap50_pre.get(3, np.nan)])],
    "AP50 fine-tuned": list(mf.box.ap50) + [mf.box.map50],
    "AP50-95 pretrained": [ap_pre.get(1, np.nan), ap_pre.get(3, np.nan), np.nanmean([ap_pre.get(1, np.nan), ap_pre.get(3, np.nan)])],
    "AP50-95 fine-tuned": list(mf.box.ap) + [mf.box.map],
}).round(3)
tab.to_csv(OUT / "map_table.csv", index=False); tab
'''),
md("""
### How to read it
* `mAP50` = AP averaged over classes at IoU ≥ 0.5; `mAP50-95` averages over IoU 0.5…0.95 (stricter on box tightness). For *counting*, a loose box is fine, a **missed** or **duplicated** object is not → look at **recall** and at the confusion matrix, not only at mAP.
* With ~50 test images and a few dozen scooters, a per-class AP has a wide confidence interval: say so (bootstrap the test images if you have time).
* Choose the **confidence threshold** for the tracker from the P/R-vs-confidence curves in `runs/ft_yolo11n/` (not the mAP default 0.001).
"""),
code('''
from IPython.display import Image, display
for f in ["confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png"]:
    p = Path(mf.save_dir) / f
    if p.exists(): display(Image(str(p), width=520))
'''),
md("""
## 3. Multimodal LLM baseline
Send frames of the **same clip** to a multimodal LLM and ask the same question. A single request cannot ingest 10 min of video frame by frame, so we **sample** (e.g. 1 frame every 2 s = 300 frames) and split into chunks; counting duplicates *across* chunks is part of what we measure.
Record error, wall-clock time and cost (**use today's prices from the provider's pricing page**).
"""),
code('''
from src.llm_baseline import ask_llm, cost_usd
from src.video_utils import iter_frames, video_info
info = video_info(VIDEO_MAIN)
STEP_S, CHUNK = 2.0, 30                             # one frame / 2 s, 30 frames per request (= 1 min of video)
frames = [f for _, f in iter_frames(VIDEO_MAIN, stride=int(info["fps"]*STEP_S))]
tot = dict(bike_dir1=0, bike_dir2=0, scooter_dir1=0, scooter_dir2=0); T = IN = OUTT = 0
for i in range(0, len(frames), CHUNK):
    ans, dt, it, ot = ask_llm(frames[i:i+CHUNK], STEP_S, CHUNK*STEP_S)
    for k in tot: tot[k] += int(ans.get(k, 0))
    T += dt; IN += it; OUTT += ot
IN_PRICE, OUT_PRICE = 0.0, 0.0                       # <- USD per 1M tokens, from the provider's pricing page
llm_result = dict(pred=tot, time_s=T, in_tokens=IN, out_tokens=OUTT, cost_usd=cost_usd(IN, OUTT, IN_PRICE, OUT_PRICE))
json.dump(llm_result, open(OUT / "llm_main.json", "w")); llm_result
'''),
md("""
Repeat the call 2-3 times on the same chunks: **is the answer stable?** (LLM sampling is stochastic, a single run is anecdotal.)
Typical observations to look for: double-counting the same object in consecutive sampled frames, missing fast objects that cross between two sampled frames, confusing scooter types.
"""),
])

# ------------------------------------------------------------------ 04
n4 = nb([
md("""
# 04 · Tracking, the Measure, the Hard Clip and Error Analysis (Part 4)

**Milestone:** tracking scored with IDF1, the final measure, the hard clip, the error analysis.
"""),
code(CONFIG),
code('''
import numpy as np, pandas as pd, cv2
from collections import defaultdict
from ultralytics import YOLO
from src.counting import LineCounter, summarize
from src.mot_eval import write_mot, score_tracking
from src.results import results_table, CELLS
from src.video_utils import video_info
W = OUT / "runs" / "ft_yolo11n" / "weights" / "best.pt"
CLASS = {0: "bike", 1: "scooter"}
'''),
md("""
## 1. Tracker function (ByteTrack or BoT-SORT, settings from `configs/*.yaml`)
Order of ideas: the **detector** gives boxes per frame; the **tracker** links them over time with a Kalman filter + IoU association (ByteTrack also uses *low-score* boxes in a 2nd pass → fewer lost tracks when an object is partly hidden); the **counter** turns track + line into a number.
"""),
code('''
def run_tracking(video, tracker_yaml, weights=W, conf=0.25, iou=0.6, imgsz=768, line=(LINE_A, LINE_B), mot_path=None, max_frames=None):
    model = YOLO(weights)
    lc = LineCounter(*line, labels=tuple(DIRS))
    votes = defaultdict(lambda: defaultdict(int)); rows = []; t0 = time.time(); n = 0
    for i, r in enumerate(model.track(source=str(video), tracker=str(tracker_yaml), conf=conf, iou=iou, imgsz=imgsz,
                                      persist=True, stream=True, verbose=False)):
        if max_frames and i >= max_frames: break
        n += 1
        if r.boxes.id is None: continue
        for tid, c, cf, b in zip(r.boxes.id.int().tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2          # centre of the box; try the bottom-centre if the camera is oblique
            votes[tid][CLASS[c]] += 1
            lc.update(i, tid, (cx, cy))
            rows.append((i + 1, tid, b[0], b[1], b[2] - b[0], b[3] - b[1], cf, c))   # MOT frames are 1-based
    if mot_path: write_mot(rows, mot_path)
    table = summarize(lc.events, votes, tuple(DIRS))
    el = time.time() - t0
    return dict(table=table, counter=lc, votes=votes, rows=rows, fps_proc=n / el, time_s=el, n_frames=n)

def table_to_cells(table):
    out = dict.fromkeys(CELLS, 0)
    for _, r in table.iterrows():
        d = "dir1" if r.direction == DIRS[0] else "dir2"; out[f"{r.cls}_{d}"] = int(r["count"])
    return out
'''),
md("""
## 2. Tracking metrics on the annotated 30-60 s
Annotate **tracks** (not just boxes) in CVAT on a 30–60 s excerpt that was **not** used for training (use a test minute): key-frames + interpolation, export as **MOT 1.1** → `data/annotations/gt_mot.txt`.
Set `GT_RANGE` to the 1-based frame range of that excerpt.
"""),
code('''
GT = ROOT / "data" / "annotations" / "gt_mot.txt"
GT_RANGE = (1, 1800)                                  # <- the frames you annotated (1-based, inclusive); use the SAME range for pred
# Tune the tracker on this excerpt: change ONE setting at a time and keep the table. Justify the winner.
grid = {"bytetrack_default-like": ROOT / "configs" / "bytetrack_tuned.yaml", "botsort": ROOT / "configs" / "botsort_tuned.yaml"}
rows = []
for name, y in grid.items():
    out = run_tracking(VIDEO_MAIN, y, mot_path=OUT / f"pred_{name}.txt")
    s = score_tracking(GT, OUT / f"pred_{name}.txt", frame_range=GT_RANGE)
    rows.append(dict(tracker=name, IDF1=s["idf1"], MOTA=s["mota"], id_switches=s["num_switches"], misses=s["num_misses"],
                     false_pos=s["num_false_positives"], fps=out["fps_proc"]))
track_tab = pd.DataFrame(rows).round(3); track_tab.to_csv(OUT / "tracking_table.csv", index=False); track_tab
'''),
md("""
### How to read IDF1 vs MOTA
* **MOTA** = 1 − (misses + false positives + ID switches) / #GT boxes. Dominated by detection quality; can be negative.
* **IDF1** = F1 of *identity* matching over the whole track: penalises an object that changes ID mid-way. **For counting, identity is what matters** (a switch can create a second crossing), so IDF1 is the metric to trust for our measure — but neither tells you the count error. That one is measured directly below.
"""),
md("""
## 3. The measure on the full main clip (final pipeline)
"""),
code('''
BEST_TRACKER = ROOT / "configs" / "bytetrack_tuned.yaml"      # <- the winner of the grid above
main = run_tracking(VIDEO_MAIN, BEST_TRACKER, mot_path=OUT / "pred_main_full.txt")
pred_main = table_to_cells(main["table"]); print(main["table"], f"\\n{main['fps_proc']:.1f} fps")
'''),
code('''
mog = json.load(open(OUT / "baseline_mog2.json")); llm = json.load(open(OUT / "llm_main.json"))
# MOG2 only knows "object": spread its total on the 2 classes is meaningless -> compare it on direction totals instead
truth = CFG["truth_main"]
tot_dir = lambda p: dict(dir1=p["bike_dir1"] + p["scooter_dir1"], dir2=p["bike_dir2"] + p["scooter_dir2"])
cmp_tot = pd.DataFrame({"truth": tot_dir(truth), "MOG2 baseline": dict(dir1=mog["dir1"], dir2=mog["dir2"]),
                        "YOLO-ft + tracker": tot_dir(pred_main), "Multimodal LLM": tot_dir(llm["pred"])})
display(cmp_tot)
final = results_table(truth, {"YOLO-ft + tracker": pred_main, "Multimodal LLM": llm["pred"]},
                      extra={"YOLO-ft + tracker": dict(time_s=main["time_s"], cost_usd=0.0),
                             "Multimodal LLM": dict(time_s=llm["time_s"], cost_usd=llm["cost_usd"])})
final.to_csv(OUT / "results_main.csv"); final
'''),
md("""
> **`net_total_err` can be 0 while `abs_err_total` is large**: a missed bike and a double-counted bike cancel. Report both, and say which one answers the question.
"""),
md("""
## 4. Error analysis: which stage causes the error?
For every counted event and every missed event, find the first stage that is wrong:
**(a) detection** (box missing/duplicated/wrong class) → **(b) tracking** (ID switch, track lost before the line, two objects merged) → **(c) measure** (line placement, counting rule, double counting).
Build a small table by hand from the frames below and keep 3 frames for the defense.
"""),
code('''
# Counted events: list them with timestamps, then open the video at those times and check each one against the truth
fps = video_info(VIDEO_MAIN)["fps"]
ev = pd.DataFrame(main["counter"].events, columns=["frame", "track_id", "cls", "direction"]); ev["time_s"] = (ev.frame / fps).round(1)
ev.head(20)
'''),
code('''
# Short tracks are suspicious (fragments -> double counting) ; very long ones may be merges
life = pd.Series({tid: sum(v.values()) for tid, v in main["votes"].items()}); print("track length (frames):\\n", life.describe().round(1))
frag = life[life < 0.5 * fps]; print(len(frag), "tracks shorter than 0.5 s -> inspect them")
# Save frames at counted events to review them quickly
fd = OUT / "event_frames"; fd.mkdir(exist_ok=True); cap = cv2.VideoCapture(str(VIDEO_MAIN))
for _, e in ev.head(30).iterrows():
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(e.frame)); ok, fr = cap.read()
    if ok: cv2.imwrite(str(fd / f"{int(e.frame):06d}_id{int(e.track_id)}_{e.cls}.jpg"), fr)
cap.release()
'''),
md("""
Fill this table by hand (one row per error you find):

| time | truth | pipeline said | failing stage | why (one sentence) | frame saved |
|---|---|---|---|---|---|
| | | | detection / tracking / measure | | |
"""),
md("""
## 5. The hard clip — run everything **unchanged**
No re-tuning on the hard clip. Same weights, same tracker config, same line (if the angle is the same; if the camera moved, only the line may move, and you say so).
"""),
code('''
hard = run_tracking(VIDEO_HARD, BEST_TRACKER, mot_path=OUT / "pred_hard.txt")
pred_hard = table_to_cells(hard["table"]); truth_h = CFG["truth_hard"]
hard_tab = results_table(truth_h, {"YOLO-ft + tracker (hard)": pred_hard}); display(hard_tab)
json.dump(dict(pred=pred_hard, truth=truth_h), open(OUT / "results_hard.json", "w"))
'''),
code('''
# Which stage broke? Compare detection confidence and detections per frame between the two clips.
def det_stats(video, n=300):
    m = YOLO(W); confs, cnt = [], []
    for i, r in enumerate(m.predict(source=str(video), stream=True, conf=0.25, imgsz=768, verbose=False, vid_stride=int(fps))):
        if i >= n: break
        confs += r.boxes.conf.tolist(); cnt.append(len(r.boxes))
    return dict(mean_conf=np.mean(confs) if confs else 0, dets_per_frame=np.mean(cnt))
pd.DataFrame({"main": det_stats(VIDEO_MAIN), "hard": det_stats(VIDEO_HARD)}).round(3)
'''),
md("""
### Explaining the drop (template)
1. Measure the drop: error main → error hard.
2. **Which stage:** lower detection confidence / fewer detections ⇒ *domain shift in the detector* (night: noise, headlights, low contrast; rain: blur, reflections; another angle: scale/aspect change; crowd: occlusion ⇒ ID switches).
3. **Why** it breaks: the detector never saw this condition in its 150 training frames; the tracker's Kalman motion model assumes smooth motion, occlusions break the association; the counting line is only valid for the original viewpoint.
4. **What would fix it** (not done, only stated): annotate ~50 hard frames, include them in training, tune `track_buffer`, image enhancement, etc.
"""),
])

for name, n in [("01_scene_and_classical_baseline", n1), ("02_annotation_and_split", n2), ("03_detector_and_llm_baseline", n3), ("04_tracking_measure_hardclip", n4)]:
    nbf.write(n, Path("notebooks") / f"{name}.ipynb")
print("ok")
