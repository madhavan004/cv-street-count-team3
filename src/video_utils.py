"""Small helpers to read frames and to cut the main clip into time blocks."""
import cv2
from pathlib import Path


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    info = dict(
        fps=cap.get(cv2.CAP_PROP_FPS),
        n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    info["duration_s"] = info["n_frames"] / info["fps"] if info["fps"] else 0
    return info


def iter_frames(path, stride=1, resize=None, start=0, end=None):
    """Yield (frame_index, bgr_frame). `resize` = (w, h) or None."""
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    i = start
    while True:
        ok, frame = cap.read()
        if not ok or (end is not None and i >= end):
            break
        if (i - start) % stride == 0:
            yield i, (cv2.resize(frame, resize) if resize else frame)
        i += 1
    cap.release()


def extract_frames(path, indices, out_dir, prefix="f"):
    """Save the given frame indices as JPEGs. Returns the list of written paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(int(i) for i in indices)
    written = []
    cap = cv2.VideoCapture(str(path))
    i = 0
    last = max(wanted) if wanted else -1
    while i <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            p = out_dir / f"{prefix}_{i:06d}.jpg"
            cv2.imwrite(str(p), frame)
            written.append(p)
        i += 1
    cap.release()
    return written
