"""Dynamic visual buffering: keyframe selection by perceptual hash + token budget."""
import base64
import io
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image


@dataclass
class Frame:
    ts: float
    jpeg: bytes
    hash: np.ndarray
    w: int
    h: int
    mean_rgb: tuple

    @property
    def tokens(self):                      # Anthropic's rule of thumb: tokens ~ w*h/750
        return int(self.w * self.h / 750)

    def b64(self):
        return base64.b64encode(self.jpeg).decode()


def dhash(img: Image.Image) -> np.ndarray:
    g = np.asarray(img.convert("L").resize((9, 8)), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def hamming(a, b) -> int:
    return int(np.count_nonzero(a != b))


class VisualBuffer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.keys = deque(maxlen=cfg.vis_keep)
        self.latest = None
        self.stats = dict(received=0, keyframes=0, bytes_in=0)

    def push(self, jpeg: bytes, ts=None):
        ts = ts or time.monotonic()
        self.stats["received"] += 1
        self.stats["bytes_in"] += len(jpeg)
        img = Image.open(io.BytesIO(jpeg))
        img.load()
        if max(img.size) > self.cfg.vis_max_side:        # downscale oversized frames
            img.thumbnail((self.cfg.vis_max_side,) * 2)
            buf = io.BytesIO()
            img.convert("RGB").save(buf, "JPEG", quality=70)
            jpeg = buf.getvalue()
        mean = tuple(int(v) for v in np.asarray(img.convert("RGB").resize((4, 4))).reshape(-1, 3).mean(0))
        f = Frame(ts, jpeg, dhash(img), img.width, img.height, mean)
        self.latest = f
        # compare with the last KEYFRAME (not last frame) so slow drift still accumulates
        if (not self.keys
                or hamming(f.hash, self.keys[-1].hash) >= self.cfg.vis_change_thresh
                or ts - self.keys[-1].ts >= self.cfg.vis_heartbeat_s):
            self.keys.append(f)
            self.stats["keyframes"] += 1

    def select(self, now=None):
        """Latest frame + the most *diverse* recent keyframes, under an image-token budget."""
        now = now or time.monotonic()
        if self.latest is None:
            return []
        pool = [k for k in self.keys if now - k.ts <= self.cfg.vis_max_age_s and k is not self.latest]
        chosen = [self.latest]
        while pool and len(chosen) < self.cfg.vis_max_images:           # farthest-point selection
            best = max(pool, key=lambda f: min(hamming(f.hash, c.hash) for c in chosen))
            if min(hamming(best.hash, c.hash) for c in chosen) < self.cfg.vis_min_dist:
                break
            chosen.append(best)
            pool.remove(best)
        chosen.sort(key=lambda f: f.ts)
        while len(chosen) > 1 and sum(f.tokens for f in chosen) > self.cfg.vis_token_budget:
            chosen.pop(0)                                                # drop oldest first
        return chosen
