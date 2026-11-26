"""Console progress reporting for a single render."""
import sys
import time
from threading import Event


class InformationWriteOut:
    def __init__(self, totalOutputFrames):
        self.total = totalOutputFrames
        self.frames = 0
        self.started = time.monotonic()
        self.stopped = Event()

    def setFramesRendered(self, frames):
        self.frames = frames

    def stopWriting(self):
        self.stopped.set()

    def writeOutInformation(self):
        while not self.stopped.wait(0.5):
            elapsed = max(time.monotonic() - self.started, 0.001)
            fps = self.frames / elapsed
            remaining = max(0, self.total - self.frames) / fps if fps else 0
            print(f"Frames: {self.frames}/{self.total} FPS: {fps:.1f} ETA: {remaining:.0f}s", file=sys.stderr)
