"""
FRED label check (2026-11-08): are the boxes the field-test loader reads on the drone, all through a clip?

In the cuas_v1 field test about 22 of 53 FRED clips score ~0.00 (no box of any class and no track on the label) even
by day, while other clips score 0.85-0.90. That pattern fits a loader fault (label time offset or coordinates) better
than a model fault. This draws the label of `field_test.set_fred` on full-resolution crops at six times per clip
(5%, 20%, 40%, 60%, 80%, 95% of the labelled frames), for failing and working clips side by side.

    C:\\cuas_venv\\Scripts\\python experiments/fred_label_check.py [--clips 114 162 ...] [--out DIR]

Writes one sheet per clip to D:\\cuas_data\\field_test\\fred_check\\ (each row: the six crops, label in red).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import field_test as ft  # noqa: E402

FAIL = ["114", "162", "39", "41", "202", "train32"]      # det(any) ~0.00 by field-test score
WORK = ["230", "127", "219"]                             # det(any) 0.85-0.90
HALF = 110                                               # crop half-size, px


def crop(fr, cx, cy, w, h, label):
    H, W = fr.shape[:2]
    x0, y0 = int(np.clip(cx - HALF, 0, W - 2 * HALF)), int(np.clip(cy - HALF, 0, H - 2 * HALF))
    c = fr[y0:y0 + 2 * HALF, x0:x0 + 2 * HALF].copy()
    cv2.rectangle(c, (int(cx - w / 2 - x0), int(cy - h / 2 - y0)), (int(cx + w / 2 - x0), int(cy + h / 2 - y0)),
                  (0, 0, 255), 1)
    cv2.putText(c, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=FAIL + WORK)
    ap.add_argument("--out", default=r"D:\cuas_data\field_test\fred_check")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    want = set(a.clips)
    lines = []
    for c in ft.set_fred():
        if c["clip"] not in want:
            continue
        frames, gt = c["source"], c["gt"]
        keys = sorted(gt)
        if not keys:
            lines.append(f"{c['clip']}: no labelled frame matched (0 of {len(frames)} frames)")
            continue
        tiles = []
        for q in (0.05, 0.2, 0.4, 0.6, 0.8, 0.95):
            n = keys[int(q * (len(keys) - 1))]
            fr = cv2.imread(str(frames[n]))
            for cx, cy, w, h in gt[n][:1]:
                tiles.append(crop(fr, cx, cy, w, h, f"f{n} w{w:.0f}"))
        sheet = np.hstack(tiles)
        cv2.putText(sheet, c["clip"], (4, 2 * HALF - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imwrite(str(out / f"fred_{c['clip']}.jpg"), sheet)
        ws = [v[0][2] for v in gt.values()]
        lines.append(f"{c['clip']}: {len(frames)} frames, {len(keys)} labelled ({len(keys) / len(frames):.2f}), "
                     f"label width median {np.median(ws):.0f} px (min {min(ws):.0f}, max {max(ws):.0f})")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
