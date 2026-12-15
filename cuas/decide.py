"""
Sequential track decision (E26): declare a track a drone once enough evidence has ACCUMULATED, instead of on the
first window the classifier calls "drone".

Why. The track classifier is re-read several times a second on overlapping 2-s windows. Declaring on the first
"drone" window gives every track many chances to be called a drone once, which is where E20's 71 false declarations
per hour (track-only classifier) come from. A fixed hold time ("drone for 1 s without a break") helps but throws
away how sure each window was, and one doubtful window restarts the clock.

How. Wald's sequential probability ratio test on the calibrated probability. Each window adds its log-likelihood
ratio for drone against not-drone,

    llr = logit(p) - logit(prior)

where p is the classifier's calibrated p(drone) and `prior` the drone share it was trained on (the calibration
bakes that prior into p, so it is taken out again). The running sum is declared "drone" at `accept` and
"not_drone" at `reject`.

Overlapping windows are not independent: at 30 fps and one reading every 5 frames, twelve readings share most of
one 2-s window. Counting each in full would count the same seconds of flight twelve times. So each reading is
weighted by the share of its window that is new since the last reading used (`dt / window_s`, at most 1): a track
then gains about one window's evidence per window length, however often it is read.

The sum is clamped to [reject, accept + margin]. The floor lets a track that looked like a bird become a drone again
after `accept - reject` of contrary evidence; the ceiling keeps a long-declared track from becoming unshakeable.
Readings the classifier cannot vouch for (track shorter than the classifier's minimum, features outside its
training range) add nothing.

Thresholds are log-odds of evidence. A deployment where drones are rarer than in training needs a higher `accept`
for the same posterior; choose it on footage from the site, by false declarations per hour (E20, E26).

    dec = SequentialDecision(accept=3.0, prior=clf.prior)
    label = dec.update(track_id, t, p, usable=True, age=track_age_s)    # "drone" / "not_drone" / "unknown"
    dec.drop(track_id)                                                  # when the track ends

Hand-over (E41, 2026-11-08; off unless `handover_s` > 0). The field test found most drone tracks never reach
`accept` because the track breaks (occlusion by a branch, a missed detection run, a dark patch) and the new track
starts from zero. With `handover_s` > 0 and positions given (`pos=(cx, cy, w, vx, vy)` in pixels and px/s), a
track born within `handover_s` of an ended track's last reading, within `handover_gate` body widths (at least
`gate_min_px`) of where that track was heading, inherits its evidence once (sum of the two, clamped as usual). The
two cover different seconds of flight, so the sum counts nothing twice. Evidence of either sign carries over: a
track that looked like a bird stays bird-like after a break. A child can be born while its parent is still coasting
(the tracker keeps a lost track ~1 s), so the link is tried both at the child's first reading and at the parent's
drop. Each parent gives to one child and each child takes from one parent: the nearest.
"""
import math


class SequentialDecision:
    def __init__(self, accept: float = 3.0, reject: float = None, prior: float = 0.5, window_s: float = 2.0,
                 p_clip: float = 0.02, margin: float = 2.0, handover_s: float = 0.0, handover_gate: float = 3.0,
                 gate_min_px: float = 24.0):
        self.accept = float(accept)
        self.reject = -self.accept if reject is None else float(reject)
        self.prior_logit = math.log(prior / (1 - prior))
        self.window_s, self.p_clip, self.margin = window_s, p_clip, margin
        self.handover_s, self.handover_gate, self.gate_min_px = handover_s, handover_gate, gate_min_px
        self._llr, self._t = {}, {}
        self._pos = {}          # key -> (t, (cx, cy, w, vx, vy)) of its latest reading with a position
        self._born = {}         # key -> (t, pos) of its first reading, for children not yet linked
        self._ended = {}        # key -> (t_last, pos, llr) of dropped tracks still able to hand over
        self.handovers = []     # (parent, child, llr given), for experiments

    def _near(self, tp, pp, tc, pc) -> float:
        """Distance from where the parent was heading at tc to the child's position, or inf outside the gate."""
        if not 0.0 <= tc - tp <= self.handover_s:
            return math.inf
        dt = tc - tp
        d = math.hypot(pp[0] + pp[3] * dt - pc[0], pp[1] + pp[4] * dt - pc[1])
        return d if d <= max(self.gate_min_px, self.handover_gate * max(pp[2], pc[2])) else math.inf

    def _give(self, parent, child, llr):
        v = self._llr.get(child, 0.0) + llr
        self._llr[child] = min(max(v, self.reject), self.accept + self.margin)
        self._born.pop(child, None)
        self._ended.pop(parent, None)
        self.handovers.append((parent, child, llr))

    def update(self, key, t: float, p, usable: bool = True, age: float = None, pos=None) -> str:
        """Add one reading of the classifier for track `key` at time t; returns the track's label. `pos` only
        matters with hand-over on."""
        if pos is not None and self.handover_s > 0:
            if key not in self._pos:                                  # first reading of this track
                for k in [k for k, (te, _, _) in self._ended.items() if t - te > self.handover_s]:
                    del self._ended[k]
                best = min(((self._near(te, pe, t, pos), k) for k, (te, pe, _) in self._ended.items()),
                           default=(math.inf, None))
                if best[0] < math.inf:
                    self._give(best[1], key, self._ended[best[1]][2])
                else:
                    self._born[key] = (t, pos)
            self._pos[key] = (t, pos)
        if p is None or not usable:
            return self.label(key)
        last = self._t.get(key)
        new_s = (t - last) if last is not None else (self.window_s if age is None else age)
        w = min(1.0, max(new_s, 0.0) / self.window_s)
        q = min(max(float(p), self.p_clip), 1 - self.p_clip)   # an isotonic calibrator outputs exact 0s and 1s
        v = self._llr.get(key, 0.0) + w * (math.log(q / (1 - q)) - self.prior_logit)
        self._llr[key] = min(max(v, self.reject), self.accept + self.margin)
        self._t[key] = t
        return self.label(key)

    def evidence(self, key) -> float:
        return self._llr.get(key, 0.0)

    def label(self, key) -> str:
        v = self.evidence(key)
        return "drone" if v >= self.accept else "not_drone" if v <= self.reject else "unknown"

    def drop(self, key):
        llr = self._llr.pop(key, None)
        self._t.pop(key, None)
        self._born.pop(key, None)
        last = self._pos.pop(key, None)
        if self.handover_s <= 0 or last is None:
            return
        tp, pp = last
        llr = llr or 0.0
        # A child born while this track was still coasting: link now.
        best = min(((self._near(tp, pp, tc, pc), k) for k, (tc, pc) in self._born.items() if k != key),
                   default=(math.inf, None))
        if best[0] < math.inf:
            self._give(key, best[1], llr)
        elif llr != 0.0:
            self._ended[key] = (tp, pp, llr)
