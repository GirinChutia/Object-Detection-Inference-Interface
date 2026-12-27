"""Array-based tracking engine shared by every tracker kind.

Time is counted in frame units of 1/30 s. A track is a row in a set of parallel
arrays, so prediction and correction run once for all tracks. The Kalman filter
treats ``cx, cy, w, h`` independently, each with its own speed, which gives the
same result as the usual 8x8 filter without any matrix inversion.
"""

from __future__ import annotations

import numpy as np

# Noise, as a fraction of the box width (for cx, w) or height (for cy, h).
_MEASURE_STD = 1 / 20
_POS_STD = 1 / 20
_VEL_STD = 1 / 160
_INIT_POS_STD = 1 / 10
_INIT_VEL_STD = 1 / 16

# Lowest similarity accepted by each matching stage.
_MATCH_STRONG = 0.2
_MATCH_WEAK = 0.5
_MATCH_UNCONFIRMED = 0.3

# Slack on the age limit, so rounding in the time sums never drops a track early.
_AGE_EPS = 1e-3


def _hungarian(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Minimum-cost assignment for ``rows <= cols``.

    Pure Python, which is faster than NumPy at the sizes it sees: only groups of
    conflicting boxes get here.
    """
    n, m = len(cost), len(cost[0])
    inf = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    owner = [0] * (m + 1)  # row (1-based) assigned to each column; 0 is free
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        owner[0] = i
        j0 = 0
        min_v = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = owner[j0]
            delta = inf
            j1 = 0
            row = cost[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    reduced = row[j - 1] - u[i0] - v[j]
                    if reduced < min_v[j]:
                        min_v[j] = reduced
                        way[j] = j0
                    if min_v[j] < delta:
                        delta = min_v[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    min_v[j] -= delta
            j0 = j1
            if owner[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            owner[j0] = owner[j1]
            j0 = j1
    return [(owner[j] - 1, j - 1) for j in range(1, m + 1) if owner[j]]


def match(sim: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one pairs maximising the total of ``sim - threshold`` over ``sim > threshold``.

    A pair with no rival is taken as it is. The other candidates are split into
    independent groups and each group is solved on its own.

    Returns:
        Row indices and column indices of the matched pairs.
    """
    r, c = np.nonzero(sim > threshold)
    if len(r) == 0:
        return r, c
    alone = (np.bincount(r)[r] == 1) & (np.bincount(c)[c] == 1)
    if alone.all():
        return r, c

    out_r = r[alone].tolist()
    out_c = c[alone].tolist()
    cols_of: dict[int, list[int]] = {}
    rows_of: dict[int, list[int]] = {}
    for a, b in zip(r[~alone].tolist(), c[~alone].tolist()):
        cols_of.setdefault(a, []).append(b)
        rows_of.setdefault(b, []).append(a)

    seen_rows: set[int] = set()
    for start in cols_of:
        if start in seen_rows:
            continue
        rows = [start]
        seen_rows.add(start)
        cols: list[int] = []
        seen_cols: set[int] = set()
        for row in rows:  # grows while we walk it
            for col in cols_of[row]:
                if col not in seen_cols:
                    seen_cols.add(col)
                    cols.append(col)
                    for other in rows_of[col]:
                        if other not in seen_rows:
                            seen_rows.add(other)
                            rows.append(other)
        gain = np.maximum(sim[np.ix_(rows, cols)] - threshold, 0)
        flip = len(rows) > len(cols)
        for i, j in _hungarian((-(gain.T if flip else gain)).tolist()):
            if flip:
                i, j = j, i
            if gain[i, j] > 0:
                out_r.append(rows[i])
                out_c.append(cols[j])
    return np.array(out_r, int), np.array(out_c, int)


def iou(a: np.ndarray, b: np.ndarray, buffer: float = 0.0) -> np.ndarray:
    """IoU matrix of ``xyxy`` boxes, each enlarged by ``buffer`` of its size on every side."""
    wh_a = a[:, 2:] - a[:, :2]
    wh_b = b[:, 2:] - b[:, :2]
    if buffer:
        a = np.concatenate((a[:, :2] - buffer * wh_a, a[:, 2:] + buffer * wh_a), 1)
        b = np.concatenate((b[:, :2] - buffer * wh_b, b[:, 2:] + buffer * wh_b), 1)
        wh_a = wh_a * (1 + 2 * buffer)
        wh_b = wh_b * (1 + 2 * buffer)
    overlap = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    np.maximum(overlap, 0, out=overlap)
    inter = overlap[..., 0] * overlap[..., 1]
    union = (wh_a[:, 0] * wh_a[:, 1])[:, None] + (wh_b[:, 0] * wh_b[:, 1])[None] - inter
    return inter / np.maximum(union, 1e-9)


class Engine:
    """Track states plus the matching stages that update them.

    Args:
        high: Scores at or above this are strong boxes.
        low: Scores above this and below ``high`` are weak boxes.
        new: Lowest score that starts a track.
        max_age: Frame units a track may go unseen before it is dropped.
        buffers: Box enlargement for each pass over the strong boxes. The first
            value is also used by the later stages.
        fuse: Multiply the overlap of strong boxes by their score.
    """

    def __init__(
        self,
        *,
        high: float,
        low: float,
        new: float,
        max_age: float,
        buffers: tuple[float, ...] = (0.0,),
        fuse: bool = True,
    ):
        self.high = high
        self.low = low
        self.new = new
        self.max_age = max_age
        self.buffers = buffers
        self.fuse = fuse
        self.state = np.zeros((0, 4))  # cx, cy, w, h
        self.velocity = np.zeros((0, 4))  # per frame unit
        # Variance of the value, covariance with its speed, variance of the speed.
        self.cov = np.zeros((3, 0, 4))
        self.ids = np.zeros(0, int)
        self.classes = np.zeros(0, int)
        self.seen = np.zeros(0)  # time of the last matched box
        self.confirmed = np.zeros(0, bool)
        self.next_id = 1
        self.time = 0.0
        self.first = True

    def expires(self, age: float | np.ndarray) -> bool | np.ndarray:
        """Whether a track unseen for ``age`` frame units is past ``max_age``."""
        return age > self.max_age + _AGE_EPS

    def _keep(self, mask: np.ndarray) -> None:
        self.state = self.state[mask]
        self.velocity = self.velocity[mask]
        self.cov = self.cov[:, mask]
        self.ids = self.ids[mask]
        self.classes = self.classes[mask]
        self.seen = self.seen[mask]
        self.confirmed = self.confirmed[mask]

    def _predict(self, dt: float, warp: np.ndarray | None) -> None:
        wh = np.maximum(self.state[:, 2:], 1.0)
        size = np.concatenate((wh, wh), 1)
        p, q, r = self.cov
        self.state += self.velocity * dt
        self.state[:, 2:] = np.maximum(self.state[:, 2:], 1.0)
        self.cov = np.stack(
            (
                p + 2 * dt * q + dt * dt * r + (size * _POS_STD) ** 2 * dt,
                q + dt * r,
                r + (size * _VEL_STD) ** 2 * dt,
            )
        )
        if warp is not None:  # camera motion moves positions and speeds
            a = warp[:, :2]
            self.state[:, :2] = self.state[:, :2] @ a.T + warp[:, 2]
            self.velocity[:, :2] = self.velocity[:, :2] @ a.T
            self.state[:, 2:] *= np.sqrt(abs(np.linalg.det(a)))

    def _correct(self, k: np.ndarray, z: np.ndarray) -> None:
        p, q, r = self.cov[:, k]
        x = self.state[k]
        wh = x[:, 2:] * _MEASURE_STD
        s = p + np.concatenate((wh, wh), 1) ** 2
        gain_x = p / s
        gain_v = q / s
        residual = z - x
        self.state[k] = x + gain_x * residual
        self.velocity[k] += gain_v * residual
        self.cov[:, k] = np.stack((p - gain_x * p, q - gain_x * q, r - gain_v * q))

    def _start(self, z: np.ndarray, classes: np.ndarray, confirmed: bool) -> np.ndarray:
        n = len(z)
        wh = z[:, 2:]
        size = np.concatenate((wh, wh), 1)
        ids = np.arange(self.next_id, self.next_id + n)
        self.next_id += n
        cov = np.stack(((size * _INIT_POS_STD) ** 2, np.zeros((n, 4)), (size * _INIT_VEL_STD) ** 2))
        self.state = np.concatenate((self.state, z))
        self.velocity = np.concatenate((self.velocity, np.zeros((n, 4))))
        self.cov = np.concatenate((self.cov, cov), 1)
        self.ids = np.concatenate((self.ids, ids))
        self.classes = np.concatenate((self.classes, classes))
        self.seen = np.concatenate((self.seen, np.full(n, self.time)))
        self.confirmed = np.concatenate((self.confirmed, np.full(n, confirmed)))
        return ids

    def update(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        classes: np.ndarray,
        dt: float = 1.0,
        warp: np.ndarray | None = None,
    ) -> np.ndarray:
        """Advance by ``dt`` frame units and assign the boxes to tracks.

        Args:
            boxes: ``(N, 4)`` finite ``xyxy`` boxes with positive width and height.
            scores: ``(N,)`` finite scores.
            classes: ``(N,)`` integer class ids.
            dt: Time since the previous call.
            warp: Optional ``(2, 3)`` affine camera motion since the previous call.

        Returns:
            ``(N,)`` track ids; 0 marks a box with no confirmed track.
        """
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        scores = np.asarray(scores, float)
        classes = np.asarray(classes, int)
        out = np.zeros(len(boxes), np.int64)
        previous = self.time
        self.time += dt

        # Expired tracks go before matching, so a long gap cannot revive them.
        alive = ~self.expires(self.time - self.seen)
        if not alive.all():
            self._keep(alive)

        z = np.concatenate(((boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]), 1)
        used = np.zeros(len(self.ids), bool)
        if len(self.ids):
            # A missed track keeps moving but must not keep growing or shrinking.
            self.velocity[self.seen < previous, 2:] = 0.0
            self._predict(dt, warp)
            half = self.state[:, 2:] / 2
            predicted = np.concatenate(
                (self.state[:, :2] - half, self.state[:, :2] + half), 1
            )

        def stage(tracks, dets, threshold, buffer, fuse):
            if len(tracks) == 0 or len(dets) == 0:
                return
            sim = iou(predicted[tracks], boxes[dets], buffer)
            if fuse:
                sim = sim * scores[dets]
            sim = np.where(self.classes[tracks][:, None] == classes[dets], sim, 0.0)
            r, c = match(sim, threshold)
            if len(r):
                k = tracks[r]
                d = dets[c]
                self._correct(k, z[d])
                used[k] = True
                out[d] = self.ids[k]
                self.seen[k] = self.time
                self.confirmed[k] = True

        strong = scores >= self.high
        weak = ~strong & (scores > self.low)
        confirmed = self.confirmed.copy()  # as it was before this update
        # 1. Confirmed tracks, including lost ones, against strong boxes.
        for buffer in self.buffers:
            stage(
                np.nonzero(confirmed & ~used)[0],
                np.nonzero(strong & (out == 0))[0],
                _MATCH_STRONG,
                buffer,
                self.fuse,
            )
        # 2. Tracks seen in the previous update against weak boxes.
        stage(
            np.nonzero(confirmed & ~used & (self.seen == previous))[0],
            np.nonzero(weak)[0],
            _MATCH_WEAK,
            self.buffers[0],
            False,
        )
        # 3. Tracks seen once so far against the remaining strong boxes.
        stage(
            np.nonzero(~confirmed)[0],
            np.nonzero(strong & (out == 0))[0],
            _MATCH_UNCONFIRMED,
            self.buffers[0],
            self.fuse,
        )

        # An unconfirmed track that was missed is dropped at once.
        live = used | confirmed
        if not live.all():
            self._keep(live)
        born = np.nonzero(strong & (out == 0) & (scores >= self.new))[0]
        if len(born):
            ids = self._start(z[born], classes[born], self.first)
            if self.first:
                out[born] = ids
        self.first = False
        return out
