"""Local energy VAD: 20 ms PCM frames, pre-roll, bounded utterances."""
from array import array
from collections import deque
from math import sqrt
from .audio import BLOCK, RATE, MAX_SECONDS, wav_bytes


def energy(frame):
    if len(frame) != BLOCK * 2:
        raise ValueError("invalid PCM frame")
    samples = array("h", frame)
    return sqrt(sum(x*x for x in samples) / len(samples))


class EnergyVAD:
    def __init__(self, threshold=350, *, start_frames=6, end_frames=30,
                 pre_frames=12, min_voiced=10, max_frames=RATE*MAX_SECONDS//BLOCK):
        if not (0 < threshold < 32768 and 1 <= start_frames <= pre_frames
                and 1 <= end_frames and start_frames <= min_voiced <= max_frames
                and pre_frames < max_frames <= RATE*MAX_SECONDS//BLOCK):
            raise ValueError("invalid VAD config")
        self.threshold, self.start_frames, self.end_frames = threshold, start_frames, end_frames
        self.pre_frames, self.min_voiced, self.max_frames = pre_frames, min_voiced, max_frames
        self.reset()

    def reset(self):
        self.pre = deque(maxlen=self.pre_frames)
        self.frames = []
        self.active = False
        self.hot = self.quiet = self.voiced = 0
        self.cooldown = False

    def feed(self, frame):
        loud = energy(frame) >= self.threshold
        if self.cooldown:
            self.quiet = 0 if loud else self.quiet + 1
            if self.quiet >= self.end_frames:
                self.reset()
            return None, None
        if not self.active:
            self.pre.append(frame)
            self.hot = self.hot + 1 if loud else 0
            if self.hot < self.start_frames:
                return None, None
            self.active = True
            self.frames = list(self.pre)
            self.voiced = sum(energy(f) >= self.threshold for f in self.frames)
            self.quiet = 0
            return "start", None
        self.frames.append(frame)
        self.voiced += int(loud)
        self.quiet = 0 if loud else self.quiet + 1
        forced = len(self.frames) >= self.max_frames
        if self.quiet < self.end_frames and not forced:
            return None, None
        valid = self.voiced >= self.min_voiced
        data = wav_bytes(b"".join(self.frames)) if valid else None
        self.reset()
        self.cooldown = forced
        return ("end" if valid else "discard"), data
