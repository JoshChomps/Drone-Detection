"""
E41: the decision layer, second pass (2026-11-08). E40 refitted the track classifier on the training sources and
declared twice as many drone clips (102 against 54 of 179), but with 17 false declarations (4/h) on trees,
buildings and sky. Two faults behind it, and one behind the misses, each tested here:

  1. Thin negatives. The windows were Anti-UAV 38,833 drone / 649 not-drone. New not-drone sources, run through the
     field test as TRAINING sources (results in <train-from>_train): FBD-SV-2024 (483 clips of flying birds) and
     NeRDD (18 sequences of drones in front of trees: tracks off the drone are tree clutter, tracks on it are drones
     on foliage). FRED stays a test set.
  2. Lopsided sources. With class weights over the pooled windows, "looks like Anti-UAV footage" means drone.
     `bal` candidates weight every (source, class) cell equally (each cell sums to 1), for the model and its
     calibrator alike (cuas.classify sample_weight).
  3. Broken tracks. Most undeclared drones never build enough evidence. `ho` candidates hand a ended track's evidence
     to a track born within `handover_s` near where it was heading (cuas.decide). This needs the track positions that
     field_test.py saves from 2026-11-08; clips run before that replay as if hand-over were off (counted and printed).

The evidence threshold of each candidate is chosen on the training sources by cross-fitted replay (out-of-fold p,
folds by video): the lowest threshold with at most --max-false-h false declarations per hour there. No test set
touches a choice. Each candidate is then replayed on the test sets (field-test table per condition).

    C:\\cuas_venv\\Scripts\\python experiments/e41_decision.py [--model cuas_v1] [--train-from cuas_v1]
        [--max-false-h 1.0] [--save cuas_v2 --pick "track bal ho"]

--model names the bundle whose saved TEST tracks are replayed (cuas_v1, or cuas_rf1 for RF-DETR tracks);
--train-from the bundle whose training-source tracks fit the classifiers. Output: <model>/e41_decision.txt.
Checks first: the hand-over replay with hand-over off reproduces E40's replay on every test clip.
"""
import argparse
import json
import pickle
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import e40_decision as e40  # noqa: E402
import field_test as ft  # noqa: E402
from cuas.classify import DETECTOR, TRACK, TrackClassifier  # noqa: E402
from cuas.decide import SequentialDecision  # noqa: E402

NF = e40.NF
HANDOVER_S = 1.5
GRID = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0)


def windows_pos(r):
    """Per track: [(t, age, x, pos or None)], pos = (cx, cy, w, vx, vy) when the result saved it."""
    out = {}
    for tid, k in r["track_status"].items():
        rows = []
        for w in k.get("windows", []):
            x = np.array([np.nan if v is None else v for v in w[4:4 + NF]], float)
            pos = tuple(w[4 + NF:4 + NF + 5]) if len(w) >= 4 + NF + 5 else None
            rows.append((w[0], w[1], x, pos))
        out[tid] = rows
    return out


def has_pos(r):
    return any(rows and rows[0][3] is not None for rows in windows_pos(r).values())


def replay_ho(r, clf, accept, handover_s=0.0):
    """Like e40.replay, with the hand-over: every reading of every track in time order, each track dropped one
    reading interval (5 frames) after its last reading, as the pipeline drops a track after it stops coasting."""
    dec = SequentialDecision(accept=accept, prior=clf.drone_share(), handover_s=handover_s)
    ws = windows_pos(r)
    events, last_t = [], {}
    gap = 5.0 / r["fps"]
    for tid, rows in ws.items():
        if not rows:
            continue
        X = np.array([x for _, _, x, _ in rows])
        p = clf.predict_proba(X)
        ood = clf.out_of_range(X) > clf.max_out_of_range
        for i, (t, age, _, pos) in enumerate(rows):
            events.append((t, 1, tid, float(p[i]), age >= clf.min_duration and not ood[i], age, pos))
        last_t[tid] = rows[-1][0]
        events.append((rows[-1][0] + gap, 0, tid, None, False, None, None))
    events.sort(key=lambda e: (e[0], e[1]))
    declared = {}
    for t, kind, tid, p, usable, age, pos in events:
        if kind == 1:
            if dec.update(tid, t, p, usable, age, pos=pos) == "drone" and tid not in declared:
                declared[tid] = t
            continue
        n = len(dec.handovers)
        dec.drop(tid)
        for _, child, _ in dec.handovers[n:]:          # a child given evidence at this drop may now be a drone
            if child not in declared and dec.label(child) == "drone" and t <= last_t[child]:
                declared[child] = t
    return finish(r, declared), len(dec.handovers)


def finish(r, declared):
    """Rescored copy of clip result r with these declarations (track id -> time), as e40.replay does."""
    r = dict(r)
    ts = {}
    for tid, k in r["track_status"].items():
        k = dict(k)
        k["declared_frame"] = int(round(declared[tid] * r["fps"])) if tid in declared else None
        ts[tid] = k
    old = r.get("_declared", {})
    r["track_status"] = ts
    r["_declared"] = {tid: {"t": round(t, 2), "crop": old.get(tid, {}).get("crop"),
                            "max_w": old.get(tid, {}).get("max_w"), "duration_s": None}
                      for tid, t in declared.items()}
    return ft.rescore(r)


def source_weights(y, g):
    """Each (source set, class) cell sums to 1."""
    src = np.array([s.split("/")[0] for s in g])
    w = np.zeros(len(y))
    for s in set(src):
        for c in (0, 1):
            m = (src == s) & (y == c)
            if m.any():
                w[m] = 1.0 / m.sum()
    return w * len(y) / w.sum()


class Candidate:
    def __init__(self, name, features, balanced, handover_s):
        self.name, self.features, self.balanced, self.handover_s = name, features, balanced, handover_s

    def fit(self, X, y, g):
        return TrackClassifier(self.features).fit(X, y, g, sample_weight=source_weights(y, g) if self.balanced
                                                   else None)


def choose_accept(cand, X, y, g, train, max_false_h):
    """Cross-fitted replay on the training sources over GRID; returns (rows, chosen accept)."""
    from sklearn.model_selection import StratifiedGroupKFold
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g))
    models, clip_fold = [], {}
    for k, (tr, te) in enumerate(folds):
        models.append(cand.fit(X[tr], y[tr], g[tr]))
        for c in set(g[te]):
            clip_fold[c] = k
    rng = np.random.default_rng(0)
    rows = []
    for a in GRID:
        rep = []
        for r in train:
            key = f"{r['set']}/{r['clip']}"
            if key not in clip_fold:                     # no labelled window: any fold model is out-of-fold
                clip_fold[key] = int(rng.integers(len(folds)))
            rep.append(replay_ho(r, models[clip_fold[key]], a, cand.handover_s)[0])
        rows.append((a, *e40.summary(rep)))
    ok = [row for row in rows if row[2] <= max_false_h]
    return rows, (ok[0][0] if ok else rows[-1][0])


def headline(rs):
    """One line: declared and false declarations overall and on the conditions that matter now."""
    tags = json.loads(ft.CONDITIONS.read_text())
    tags = {k: v for k, v in tags.items() if not k.startswith("_")}

    def cell(sel):
        lab = [r for r in sel if r["drone_declared"] is not None]
        f = sum(len(r["declarations"]["off_target"]) for r in sel)
        return f"{sum(r['drone_declared'] for r in lab)}/{len(lab)} ({f})"
    by = defaultdict(list)
    for r in rs:
        for c in ft.conditions_of(r, tags):
            by[c].append(r)
        by[r["set"]].append(r)
    hours = sum(r["minutes"] for r in rs) / 60
    false = sum(len(r["declarations"]["off_target"]) for r in rs)
    return (f"all {cell(rs)} {false / hours:.1f}/h | night {cell(by['night'])} | trees {cell(by['trees'])} | "
            f"DUT {cell(by['dut_tracking'])} | FRED {cell(by['fred'])} | GAREUD {cell(by['gareud'])} | "
            f"Anti-UAV {cell(by['antiuav_test'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cuas_v1", help="bundle whose saved test tracks are replayed")
    ap.add_argument("--train-from", default="cuas_v1", help="bundle whose training-source tracks fit the classifiers")
    ap.add_argument("--max-false-h", type=float, default=1.0, help="false declarations per hour allowed on the "
                                                                    "training sources when choosing the threshold")
    ap.add_argument("--save", help="write a new bundle: --model's bundle with the --pick candidate's decision layer")
    ap.add_argument("--pick", help="candidate name for --save")
    a = ap.parse_args()
    base = ft.load_model(a.model)
    v1clf = TrackClassifier.load(str(base["dir"] / base["clf"]))
    test = [r for r in e40.load(ft.OUT / a.model) if "windows" in next(iter(r["track_status"].values()), {"windows": []})]
    train = e40.load(ft.OUT / f"{a.train_from}_train")
    out = []

    def say(line=""):
        print(line, flush=True)
        out.append(line)

    say(f"E41, test tracks of {a.model} ({len(test)} clips, {sum(map(has_pos, test))} with positions), "
        f"training sources of {a.train_from} ({len(train)} clips, {sum(map(has_pos, train))} with positions)")
    by_set = defaultdict(int)
    for r in train:
        by_set[r["set"]] += 1
    say("training clips by source: " + ", ".join(f"{s} {n}" for s, n in sorted(by_set.items())))

    # Check: hand-over replay with hand-over off = E40's replay.
    mism = sum({t for t, k in replay_ho(r, v1clf, base["evidence"])[0]["track_status"].items()
                if k["declared_frame"] is not None}
               != {t for t, k in e40.replay(r, v1clf, base["evidence"])["track_status"].items()
                   if k["declared_frame"] is not None} for r in test)
    say(f"check: hand-over replay (off) against E40 replay: {mism} of {len(test)} clips differ")

    X, y, g = e40.training_windows(train)
    cells = defaultdict(lambda: [0, 0])
    for yi, gi in zip(y, g):
        cells[gi.split("/")[0]][yi] += 1
    say(f"training windows: {len(y)} ({int(y.sum())} drone); "
        + ", ".join(f"{s}: {d} drone / {n} not" for s, (n, d) in sorted(cells.items())))

    results = {}
    v1_rep = [replay_ho(r, v1clf, base["evidence"])[0] for r in test]
    say("\n=== headline: declared clips (false declarations) ===")
    say(f"{'v1 (replayed)':24s} accept {base['evidence']:4.1f}  {headline(v1_rep)}")
    v1_ho = [replay_ho(r, v1clf, base["evidence"], HANDOVER_S) for r in test]
    say(f"{'v1 + ho':24s} accept {base['evidence']:4.1f}  {headline([r for r, _ in v1_ho])}  "
        f"[{sum(n for _, n in v1_ho)} hand-overs]")
    results["v1 + ho"] = (v1clf, base["evidence"], HANDOVER_S, [r for r, _ in v1_ho])

    cands = [Candidate("track", TRACK, False, 0.0), Candidate("track bal", TRACK, True, 0.0),
             Candidate("track bal ho", TRACK, True, HANDOVER_S),
             Candidate("track+det bal ho", TRACK + DETECTOR, True, HANDOVER_S)]
    detail = []
    for c in cands:
        rows, acc = choose_accept(c, X, y, g, train, a.max_false_h)
        clf = c.fit(X, y, g)
        rep = [replay_ho(r, clf, acc, c.handover_s) for r in test]
        rs = [r for r, _ in rep]
        results[c.name] = (clf, acc, c.handover_s, rs)
        say(f"{c.name:24s} accept {acc:4.1f}  {headline(rs)}  [{sum(n for _, n in rep)} hand-overs]")
        detail.append(f"\n{c.name}: cross-fitted on the training sources (accept, declared share, false/h, false):")
        detail += [f"  {x:5.1f}  {d:.2f}  {fh:6.1f}  {n}" for x, d, fh, n in rows]
        detail.append("\n" + e40.table(rs, f"=== {c.name}, accept {acc} (chosen on training sources) ==="))
    say("\n" + e40.table(v1_rep, "=== v1 (replayed) on the test sets ==="))
    for line in detail:
        say(line)
    (ft.OUT / a.model / "e41_decision.txt").write_text("\n".join(out), encoding="utf-8")

    if a.save:
        clf, acc, ho, _ = results[a.pick]
        d = ft.MODELS / a.save
        d.mkdir(parents=True, exist_ok=True)
        wdir = (d / base["weights"]).parent
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(base["dir"] / base["weights"], d / base["weights"])
        for extra in ("cuas_rfdetr.json",):                 # an RF-DETR bundle keeps its marker
            if (base["dir"] / extra).exists():
                shutil.copy(base["dir"] / extra, d / extra)
        with open(d / "track_clf.pkl", "wb") as f:
            pickle.dump(clf, f)
        m = {k: v for k, v in base.items() if k != "dir"}
        m.update(name=a.save, clf="track_clf.pkl", evidence=acc, handover_s=ho,
                 clf_from=f"e41_decision.py '{a.pick}' on {a.train_from}_train")
        (d / "model.json").write_text(json.dumps(m, indent=2))
        print(f"saved {d}")


if __name__ == "__main__":
    main()
