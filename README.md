# Counting bikes and scooters per direction (Computer Vision course project)

Team: Madhavan Sundararaj, Anbuselvan Ponnusamy, Preethi Krishnamoorthi, Joswikkha Dillibabu
Course: Computer Vision, EPITA (A. Palisson)

## 1. Question
How many **bicycles** and how many **scooters** cross a counting line on a street corner, **in each direction**?
Four numbers: `bike_dir1, bike_dir2, scooter_dir1, scooter_dir2`, where `dir1 = left → right` and `dir2 = right → left` in the image.

Definitions used for the hand count and for scoring:
- **scooter** = motor scooter / moped **and** kick e-scooter (standing rider).
- **bike** = pedal bicycle. Fat-tire e-bikes were **left out** of the hand count (ambiguous class); this is a known source of disagreement with the detector (see §6).
- A vehicle counts once when its path crosses the line segment, in either lane (near and far lane both count).
- Cars, pedestrians, buses are ignored.

## 2. Data
| Clip | File | Duration | Resolution / fps | Conditions |
|---|---|---|---|---|
| main | `videos/IMG_1383.MOV` | 3 min 09 s (189 s) | 1920×1080 / 30 | daytime, fixed phone camera, two lanes |
| hard | `videos/hard.mp4` | 1 min 26 s (86 s) | 1024×576 / 30 | **night**, headlights and glare, WhatsApp-compressed, different viewpoint |

The main clip is shorter than the 10 min asked in the brief; we state it as a limit (§6).
Videos are **not** in this repository (`.gitignore`): `[TO FILL: private link shared with the teacher]`. No faces are published.

Counting lines (pixel coordinates on the full-resolution frame, `config.json`):
- main: vertical segment x = 1250, y = 400 → 1000 (extended up to y = 400 so the far lane is included).
- hard: vertical segment x = 512, y = 120 → 450, placed on the traffic band found with a motion heat-map of the night clip.

**Ground truth (hand count, team):**

| Clip | bike d1 | bike d2 | scooter d1 | scooter d2 |
|---|---|---|---|---|
| main | 0 | 0 | 5 | 1 |
| hard | 1 | 0 | 2 | 4 |

**Box annotation (detection).** 230 frames were extracted (`data/dataset/images`) and pre-labelled with pretrained YOLO11n (`data/prelabels`, 14 boxes). The final YOLO-format boxes (`data/dataset/labels`) were **drawn by an AI assistant (Claude) from zoomed crops of each frame, then spot-checked by the team**. Of the 14 pre-label boxes, 9 were kept, 5 deleted (false positives) and 41 added, giving **50 boxes** in total: 92 % of the final labels did not come from the pre-labeller.

| Split | images | bike boxes | scooter boxes |
|---|---|---|---|
| train | 150 | 13 | 10 |
| val | 30 | 7 | 6 |
| test | 50 | 0 | 14 |

The test window contains no pedal bicycle, so **test mAP measures the scooter class only** (stated as a limit). The fat-tire e-bike (≈140–146 s) is left unlabelled, consistent with the hand-count definition.

**Tracking ground truth.** `data/annotations/gt_mot.txt` (MOT format, 1-based frames) covers frames **4561–5470 (152–182 s, inside the test segment)**. It holds 3 scooter tracks (729 boxes): a far-lane scooter going right→left, a near-lane scooter going left→right, and a kick scooter on the far pavement. Keyframe boxes were drawn every 10–40 frames, and frames in between are linearly interpolated. Frames where the vehicle is fully hidden behind a van are left out. The keyframes were drawn by Claude and spot-checked by the team.

**Split in time** (`notebooks/02`, `src/split.py`): train / val / test = **150 / 30 / 50** frames taken from different parts of the clip (val window 45–58 %, test window 75–100 % of the clip), with a 20 s guard gap. Smallest train↔test gap **77.1 s**, train↔val gap **20.3 s**, so no near-duplicate frame is in two splits.

## 3. Pipeline
1. `notebooks/01` classical baseline: MOG2 background subtraction → morphology → contours → centroid tracker → line counter (`src/baseline.py`, `src/counting.py`).
2. `notebooks/02` frame extraction, pre-labelling with pretrained YOLO11n, temporal split, dataset stats.
3. `notebooks/03` YOLO11n fine-tuning vs pretrained (mAP on test) and the **multimodal-LLM baseline** (`src/llm_baseline.py`, Gemini or Claude).
4. `notebooks/04` YOLO + ByteTrack / BoT-SORT (`configs/*.yaml`), line counting, IDF1/MOTA (`src/mot_eval.py`), final table, hard clip, error analysis.

Why these choices:
- **MOG2** is the standard classical reference: no training, fast, but it sees "moving pixels", not classes.
- **YOLO11n**: the smallest current YOLO, runs on our CPU-only laptop (~11 fps at imgsz 768). COCO already has `bicycle` and `motorcycle`; we map `bicycle → bike`, `motorcycle → scooter`.
- **ByteTrack**: keeps low-confidence detections to bridge short occlusions, which matter for two-wheelers hidden by cars; BoT-SORT is the comparison.
- **Direction** comes from which side of the oriented line segment the track centre is on before and after the crossing (`LineCounter._side`), so one crossing = one count.
- **LLM**: same question asked to a vision LLM on frames sampled every 2 s, 30 frames per request; it shows what a "no-pipeline" approach gives.

Shared code in `src/`. Sanity tests on synthetic data: `python tests/test_pipeline.py`.

## 4. Results (main clip, truth = 0 / 0 / 5 / 1)
| Method | bike d1 | bike d2 | scooter d1 | scooter d2 | Σ abs err | net err | time | cost |
|---|---|---|---|---|---|---|---|---|
| Truth (hand) | 0 | 0 | 5 | 1 | – | – | – | – |
| MOG2 (class-agnostic) | – | – | **62** (all objects) | **36** (all objects) | 92 | +92 | 241 s | 0 |
| YOLO11n **fine-tuned** (new head, chosen on val) + ByteTrack | 6 | 7 | 0 | 0 | 19 | +7 | 491 s (11.6 fps, CPU) | 0 |
| YOLO11n **pretrained** (COCO remap) + ByteTrack | 1 | 0 | 1 | 0 | **6** | −4 | 489 s | 0 |
| Gemini 3.8 Flash (multimodal LLM) | 1 | 0 | 0 | 0 | 7 | −5 | 750 s | $0 (free tier); 107 055 input + 172 output tokens |

**Best method: pretrained YOLO11n + ByteTrack.** Its Σ abs error is 6 (100 % of the 6 true crossings), and it misses 4 of 5 left→right scooters.

The fine-tuned detector, chosen by the protocol, is worse:
- It labels every two-wheeler `bike`. The scooter class collapsed during training (§4 Detection).
- It fragments tracks: 554 tracks, median 5 frames, 422 tracks shorter than 0.5 s. The cyclist at 108.8 s is counted 3 times.

MOG2 has no class, so its numbers are "moving objects crossing", compared to the 6 vehicles of interest.
MOG2 sensitivity (count dir1 on the first 60 s, `notebooks/01`):

| varThreshold \ min_area | 200 | 800 | 2000 |
|---|---|---|---|
| 16 | 32 | 15 | 6 |
| 25 | 32 | 15 | 7 |
| 50 | 28 | 12 | 9 |

The count changes by a factor of 5 depending on two thresholds: the classical baseline is not a measure, it is a parameter.

**Detection** (`notebooks/03`, `outputs/map_table.csv`). The detector was chosen on **val** (mean AP50 over bike + scooter), and each model was then scored once on **test**:

| Model | val AP50 bike | val AP50 scooter | val mAP50 | test AP50 scooter | test AP50-95 scooter |
|---|---|---|---|---|---|
| YOLO11n pretrained (COCO remap) | 0.362 | 0.000 | 0.181 | **0.290** | **0.076** |
| fine-tuned, new 2-class head (40 ep, early stop @15) | **0.434** | 0.001 | **0.217** ← chosen | 0.001 | 0.000 |
| fine-tuned, COCO head kept, backbone frozen | 0.161 | 0.001 | 0.081 | 0.138 | 0.045 |

**Finding: fine-tuning on 23 boxes hurts, and the 30-frame val split cannot detect it.**
- The training split has only 23 boxes, against ~130 background frames, so every unlabelled car and pedestrian becomes a negative.
- Both recipes peak in the first epochs and then collapse; the classification loss reaches the hundreds.
- Val holds 6 scooter boxes, all on one kick scooter, which COCO has no class for. Every model scores about 0 on val scooters.
- The val choice is therefore decided by the bike class alone. It picks the new-head model, which is the worst on test scooters.
- The test window contains no pedal bike, so test AP covers only the scooter class.
- With more time, the fix would be: more labelled two-wheelers (not more frames), fewer pure-background frames, and a val split that contains motor scooters.

**Tracking** (`outputs/tracking_table.csv`, `outputs/tracking_pretrained_ref.csv`). Scored against `gt_mot.txt`, frames 4561–5470, 729 GT boxes, IoU 0.5:

| Detector | Tracker | IDF1 | MOTA | ID switches | misses | false pos. |
|---|---|---|---|---|---|---|
| fine-tuned (new head) | ByteTrack | 0.048 | −1.94 | 22 | 589 | 1531 |
| fine-tuned (new head) | BoT-SORT | 0.050 | −2.00 | 18 | 603 | 1566 |
| pretrained (COCO remap) | ByteTrack | **0.148** | **0.067** | **3** | – | – |

- **Tracker choice:** ByteTrack and BoT-SORT are within 0.002 IDF1 of each other. We keep ByteTrack because it is faster: 13.1 vs 10.3 fps.
- **Detection dominates.** The tracking scores are limited by detection: MOTA is negative because there are 2× more false positives than GT boxes.
- With the pretrained detector, identity is mostly kept (3 switches), but most GT boxes on the small far-lane scooter are missed.

**Detector statistics.**
- Fine-tuned: mean confidence **0.378** (main) vs **0.348** (hard); **2.6** vs **1.7** detections per frame (mostly false positives).
- Pretrained, from the earlier run: confidence 0.528 vs 0.511; 0.056 vs 0.111 detections per frame.

**Hard clip** (night, truth 1 / 0 / 2 / 4), same pipeline, unchanged parameters (`outputs/results_hard.csv`):
- **Pretrained:** predicted bike 0 / 0, scooter 2 / 1 → Σ abs err **4** (57 % of 7), net −4.
- **Fine-tuned:** predicted 0 / 0 / 0 / 0 → Σ abs err 7 (100 %).

With the pretrained detector, relative error is *lower* than on the main clip (100 %): the night scooters are on the near lane and large, while the main-clip misses are a kick scooter (no COCO class) and small far-lane scooters. The night clip still loses the bike and 3 of 4 right→left scooters (glare, motion blur).

LLM stability: a single run is reported (the cached `outputs/llm_main.json`). It was **not** repeated because the free tier was overloaded (HTTP 503), so its run-to-run variance is unknown. Its reported time is inflated by server-side overload (HTTP 503 retries on the free tier), which is itself a practical limit.

## 5. Error analysis
| Stage | What goes wrong | Example |
|---|---|---|
| Background (MOG2) | cars, pedestrians, shadows and tree motion all become blobs; one car splits into several blobs → massive over-count | `outputs/failure_frames_baseline/` |
| Detection | COCO has **no kick-scooter class**: the kick e-scooter at ~140.7 s is never detected; far-lane scooters are small (< 30 px) and missed | main clip, pretrained YOLO: fires on only 2 of the 6 crossings (frames 3264, 4693) |
| Class | e-bikes look like motor scooters; a pedal cyclist (~108.5 s) is detected as `bike` but not in our truth (definition choice) | frame ~3264 |
| Training / class | with 23 training boxes the fine-tuned head collapses to one class: every scooter is called `bike` | fine-tuned run: 13 `bike` events, 0 `scooter`; kick scooter at 140.8 s and near scooter at 156.4 s both counted as bike |
| Tracking | fragmented tracks → the same vehicle is counted several times | fine-tuned: cyclist at 108.8 s counted 3× (tracks 1156, 1040, 1048 within 4 frames); 422 of 554 tracks < 0.5 s. Pretrained: 18 tracks, median 7.5 frames |
| Measure / line | a crossing far from the segment end is missed; the line had to be extended to y = 400 for the far lane | config history |
| LLM | sees one frame every 2 s, so a fast scooter can be between two samples; it cannot follow identities across requests | §4 |

## 6. Limits
- One scene, one day, 3 min 09 s main clip (not 10 min); only 6 vehicles of interest → every error is ±17 %.
- Hand count done once by the team, not by two people independently; e-bikes excluded by definition.
- Few two-wheelers in the training window (first ~65 s): only 23 boxes, so fine-tuning hurt instead of helping.
- The val split (30 frames, 13 boxes) is too small to select a model, and the test split has no bike, so test mAP covers scooters only.
- Labels and the MOT ground truth were drawn by an AI assistant and spot-checked by the team; they are not independent human annotation.
- Thresholds (line, MOG2, tracker) tuned on the same clip they are evaluated on.
- LLM answer is stochastic and depends on the sampling rate and the free-tier availability.
- Night clip: different camera, resolution and compression; the result shows the domain shift, not a tuned system.

## 7. How we used AI
- An AI assistant (Claude) did the following:
  - generated the first version of the helper code and notebooks;
  - helped debug them on our machine (Windows paths, symlink error, empty-label guards);
  - added the Gemini backend to `src/llm_baseline.py`;
  - scanned the video for **candidate** crossings with timestamps;
  - placed the night-clip line from a motion heat-map;
  - drafted this README.
- **Annotation was done by the AI assistant, not by hand.**
  - Claude drew the 50 detection boxes and the keyframes of the 3 MOT tracks from zoomed frame crops.
  - The team spot-checked them against the video.
  - mAP and IDF1/MOTA are therefore measured against AI-drawn labels checked by humans. Each label is not an independent human annotation.
- The pre-labels in `data/prelabels` come from pretrained YOLO11n.
- What we did ourselves:
  - choice of scene and filming;
  - the definitions of bike and scooter;
  - the hand count (we checked every candidate in the video and decided which ones count);
  - the spot-check of the labels;
  - running the experiments and the analysis.
  
  Each member can explain every stage.
- Gemini 3.8 Flash is used **as a measured baseline**, not as a tool to produce our results.

## Reproduce
```
pip install -r requirements.txt          # + google-genai for the LLM baseline
# put the videos in videos/ (git-ignored), check config.json (lines, hand-count truth)
set GEMINI_API_KEY=...                   # optional, for the LLM baseline (Windows; export on Linux/macOS)
jupyter notebook                         # run notebooks 01 -> 04 top to bottom
```
