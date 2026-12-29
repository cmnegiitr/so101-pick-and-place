"""Camera threads and red-block detection."""

import sys
import threading
import time

import cv2
import numpy as np

from .config import setup, state


class Camera:
    """Reads one camera in the background and keeps its latest picture."""

    def __init__(self, number):
        self.cap = cv2.VideoCapture(number, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.img, self.when, self.on, self.fps = None, 0, True, 0.0
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while self.on:
            ok, img = self.cap.read()
            if ok and img is not None:
                now = time.time()
                gap = now - self.when
                self.fps = (
                    self.fps * 0.95 + 0.05 / gap
                    if 0 < gap < 1 and self.fps
                    else (1 / gap if 0 < gap < 1 else 0.0)
                )
                self.img, self.when = img, now
            else:
                time.sleep(0.05)
        self.cap.release()

    def fresh(self):
        """A picture taken after now."""
        t = time.time()
        while self.when <= t:
            if time.time() - t > 3:
                sys.exit("The arm camera stopped sending pictures. Check its cable.")
            time.sleep(0.01)
        return self.img

    def stop(self):
        self.on = False
        self.thread.join(2)


def find_block(img):
    """Box x, y, w, h around the largest red object, or None."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 95, 90), (8, 255, 255)) | cv2.inRange(hsv, (168, 95, 90), (180, 255, 255))
    red = cv2.morphologyEx(
        cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((5, 5))), cv2.MORPH_CLOSE, np.ones((21, 21))
    )
    boxes = [
        cv2.boundingRect(c) for c in cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    ]
    boxes = [b for b in boxes if b[2] * b[3] > 500 and 0.3 < b[2] / b[3] < 3.3]
    return max(boxes, key=lambda b: b[2] * b[3], default=None)


def solid(img, box):
    """True for a bright, solid red object: keeps the label off orange arms and faces (picture only)."""
    x, y, w, h = box
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)[y : y + h, x : x + w]
    red = (
        cv2.inRange(hsv, (0, 95, 90), (8, 255, 255)) | cv2.inRange(hsv, (168, 95, 90), (180, 255, 255))
    ) > 0
    return red.mean() > 0.38 and np.median(hsv[..., 2][red]) > 200


cams = {}


def open_cameras():
    if "wrist" not in setup:
        sys.exit("Run this first: python robot.py cameras")
    for name in ("wrist", "table"):
        if setup.get(name) is not None:
            cams[name] = Camera(setup[name])
    cams["wrist"].fresh()


def block_pixel():
    """Middle of the block, averaged over a few pictures."""
    hits = [b for b in (find_block(cams["wrist"].fresh()) for _ in range(5)) if b]
    state["seen"] = len(hits) >= 3
    return np.median([(x + w / 2, y + h / 2) for x, y, w, h in hits], axis=0) if state["seen"] else None
