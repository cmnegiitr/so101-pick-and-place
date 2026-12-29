"""Records a run and renders the Full HD dashboard video."""

import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .config import state
from .vision import cams, find_block, solid

VIDEOS = Path(__file__).resolve().parents[1] / "videos"


class Film:
    """One small H.264 video file (falls back to a bigger file if PyAV is missing)."""

    def __init__(self, path, fps, size=(640, 480)):
        try:
            import av

            self.av = av
            self.box = av.open(str(path), "w")
            self.v = self.box.add_stream("libx264", rate=fps)
            (self.v.width, self.v.height), self.v.pix_fmt = size, "yuv420p"
            self.v.options = {"crf": "21", "preset": "veryfast"}
        except Exception:
            self.av = None
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, img):
        if not self.av:
            self.cv.write(img)
            return
        for pkt in self.v.encode(self.av.VideoFrame.from_ndarray(img, format="bgr24")):
            self.box.mux(pkt)

    def release(self):
        if not self.av:
            self.cv.release()
            return
        for pkt in self.v.encode():
            self.box.mux(pkt)
        self.box.close()


class Recorder:
    """Saves both cameras and all numbers, in step, while the demo runs."""

    def __init__(self):
        self.folder = VIDEOS / time.strftime("robot_%Y%m%d_%H%M%S")
        self.on = True
        print("   RECORDING to", self.folder)
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            fps = 20
            out = {n: Film(self.folder / f"{n}.mp4", fps) for n in cams}
            start = time.time()
            k = 0
            with open(self.folder / "data.jsonl", "w") as data:
                while self.on:
                    for n, w in out.items():
                        img = cams[n].img
                        w.write(
                            np.zeros((480, 640, 3), np.uint8)
                            if img is None
                            else img if img.shape[:2] == (480, 640) else cv2.resize(img, (640, 480))
                        )
                    data.write(
                        json.dumps(
                            {
                                "n": k,
                                "t": round(time.time() - start, 3),
                                **state,
                                "fps": {n: round(c.fps) for n, c in cams.items()},
                            }
                        )
                        + "\n"
                    )
                    k += 1
                    wait = start + k / fps - time.time()
                    if wait > 0:
                        time.sleep(wait)
            for w in out.values():
                w.release()
        except Exception as e:
            print("   Recording stopped:", e)

    def stop(self):
        self.on = False
        self.thread.join(10)
        print("Cameras saved in", self.folder)


def dashboard(folder=None):
    """Turns a recording into the finished Full HD dashboard video."""
    from PIL import Image, ImageDraw, ImageFont

    if folder is None:
        done = sorted(VIDEOS.glob("robot_*")) if VIDEOS.exists() else []
        if not done:
            sys.exit("No recording yet. Run this first: robot.py play 1")
        folder = done[-1]
    rows = []
    for line in open(folder / "data.jsonl"):
        try:
            rows.append(json.loads(line))
        except ValueError:
            break
    clip = {
        n: cv2.VideoCapture(str(folder / f"{n}.mp4"))
        for n in ("table", "wrist")
        if (folder / f"{n}.mp4").exists()
    }
    if not rows or "wrist" not in clip:
        print("The recording is empty, so there is no video to make.")
        return
    WHITE, GREY, DIM, GREEN, LIME, ORANGE, BACK, PANEL = (
        (250, 247, 245),
        (178, 160, 150),
        (141, 123, 113),
        (0, 169, 118),
        (58, 226, 155),
        (46, 154, 255),
        (21, 15, 12),
        (32, 23, 18),
    )  # blue, green, red
    names = {
        False: ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"],
        True: ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"],
    }
    fonts, words = {}, {}

    def font(size, bold):
        if (size, bold) not in fonts:
            for n in names[bold]:
                try:
                    fonts[size, bold] = ImageFont.truetype(n, size)
                    break
                except OSError:
                    pass
            else:
                fonts[size, bold] = ImageFont.load_default(size)
        return fonts[size, bold]

    def write(img, x, y, text, size, color=WHITE, bold=False, right=False):
        """Returns the width; y is the middle of the line."""
        key = (text, size, bold)
        if key not in words:
            f = font(size, bold)
            w = int(f.getlength(text)) + 4
            m = Image.new("L", (w, int(size * 1.5)))
            ImageDraw.Draw(m).text((1, size * 0.75), text, font=f, fill=255, anchor="lm")
            words[key] = np.asarray(m, np.float32)[..., None] / 255
        m = words[key]
        h, w = m.shape[:2]
        x = int(x - w if right else x)
        y = int(y - h / 2)
        part = img[y : y + h, x : x + w]
        m = m[: part.shape[0], : part.shape[1]]
        part[:] = part * (1 - m) + np.array(color, np.float32) * m
        return w

    def bar(img, x, y, w, h, color):
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color, -1, cv2.LINE_AA)

    steps = ["Find block", "Approach", "Grip", "Lift", "Move to bowl", "Release", "Return"]
    at = {
        "Looking for the block": 0,
        "Lost the block. Trying again": 0,
        "Going down": 1,
        "Gripping": 2,
        "Lifting": 3,
        "Carrying to the bowl": 4,
        "Releasing": 5,
        "Returning": 6,
        "Placed!": 6,
        "Going home": 6,
    }
    base = np.full((1080, 1920, 3), BACK, np.uint8)
    write(base, 30, 128, rows[0]["title"], 44, bold=True)
    write(
        base,
        30,
        172,
        "SO-101 robot arm   |   Laptop   |   No AI Training   |   Two Live Cameras   |   PICK and PLACE",
        24,
        GREY,
    )
    for x, y, t in (
        (1006, 518, "CURRENT STEP"),
        (1414, 209, "LIVE KINEMATICS"),
        (1414, 527, "JOINT ANGLES"),
        (1414, 761, "GRIPPER POSITION AND SPEED"),
    ):
        write(base, x, y, t, 19, GREY, True)
    bar(base, 1407, 226, 483, 274, PANEL)
    for i, t in enumerate(("Base", "Shoulder", "Elbow", "Wrist bend", "Wrist turn", "Gripper")):
        write(base, 1414, 561 + i * 31.2, t, 20, (216, 203, 196))
        bar(base, 1583, 558 + i * 31.2, 201, 6, (55, 42, 35))
    for i, t in enumerate(("X", "Y", "Height", "Control loop", "Detection", "Gripper")):
        x, y = 1407 + i % 3 * 163.5, 778 + i // 3 * 70
        bar(base, x, y, 155, 61, PANEL)
        write(base, x + 9, y + 17, t, 16, GREY)

    def show(img, name, x, y, w, h, fps, label):
        ok, pic = clip[name].read() if name in clip else (False, None)
        if ok:
            b = find_block(pic)
            pic = cv2.resize(pic, (w, h), interpolation=cv2.INTER_CUBIC)
            k = w / 640
            if b and (name == "wrist" or solid(cv2.resize(pic, (640, 480)), b)):
                x0, y0, x1, y1 = (int(v * k) for v in (b[0] - 5, b[1] - 5, b[0] + b[2] + 5, b[1] + b[3] + 5))
                cv2.rectangle(pic, (x0, y0), (x1, y1), LIME, 2, cv2.LINE_AA)
                cv2.putText(
                    pic,
                    "red block",
                    (max(0, x0), max(16, y0 - 7)),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.5 if w < 500 else 0.8,
                    LIME,
                    1,
                    cv2.LINE_AA,
                )
            img[y : y + h, x : x + w] = pic
        else:
            bar(img, x, y, w, h, PANEL)
        t = f"{fps} FPS"
        n = font(18, False).getlength(label)
        bar(img, x, y, n + 34 + font(18, True).getlength(t), 30, BACK)
        write(img, x + 12, y + 14, label, 18)
        write(img, x + 22 + n, y + 14, t, 18, LIME, True)

    def model(img, r, trail):
        if not r.get("bones"):
            return
        z0 = r.get("floor", 0)
        m = 274 / 38
        c, d = np.cos(0.62), np.sin(0.62)
        view = img[227:500, 1408:1890]

        def P(v):
            return (
                int(145 + (v[0] * c + v[1] * d) * m),
                int(192 - (v[2] - z0) * m * 0.92 - (v[1] * c - v[0] * d) * m * 0.42),
            )

        def L(a, b, w, col):
            return cv2.line(view, P(a), P(b), col, w, cv2.LINE_AA)

        for i in range(0, 31, 5):
            L((i, -20, z0), (i, 20, z0), 1, (68, 48, 37))
        for i in range(-20, 21, 5):
            L((0, i, z0), (30, i, z0), 1, (68, 48, 37))
        if r.get("cube"):
            a, b = r["cube"]
            cv2.fillPoly(
                view,
                [
                    np.array(
                        [
                            P((a + i, b + j, z0 + 1))
                            for i, j in ((-1.5, -1.5), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5))
                        ]
                    )
                ],
                (74, 90, 255),
                cv2.LINE_AA,
            )
        for a, b in zip(trail, trail[1:]):
            L(a, b, 2, (40, 150, 105))
        B = r["bones"]
        for i in range(1, len(B)):
            L(B[i - 1], B[i], 4 if i == len(B) - 1 else 7, ORANGE)
        for i, v in enumerate(B):
            cv2.circle(
                view, P(v), 5 if i == len(B) - 1 else 4, LIME if i == len(B) - 1 else WHITE, -1, cv2.LINE_AA
            )

    out = folder / "dashboard.mp4"
    film = Film(out, 20, (1920, 1080))
    trail = []
    print("Making the dashboard video. Please wait...")
    for n, r in enumerate(rows):
        img = base.copy()
        fps = r.get("fps", {})
        show(img, "table", 30, 198, 948, 711, fps.get("table", 0), "Table camera")
        show(img, "wrist", 998, 198, 389, 292, fps.get("wrist", 0), "Wrist camera")
        k = at.get(r["step"], -1)
        for i, t in enumerate(steps):
            y = 561 + i * 51.2
            on = i == k
            if on:
                bar(img, 998, y - 25, 389, 50, GREEN)
            col = (5, 13, 10) if on else (122, 215, 185) if i < k else DIM
            write(img, 1012, y, str(i + 1), 26, col, on)
            write(img, 1060, y, t, 26, col, on)
        if r.get("bones"):
            trail = (trail + [r["bones"][-1]])[-60:]
        model(img, r, trail)
        for i, v in enumerate(r.get("joints", [])):
            y = 558 + i * 31.2
            w = max(0, min(200, v * 2)) if i == 5 else min(100, abs(v))
            bar(img, 1583 if i == 5 else 1683 - w if v < 0 else 1683, y, w, 6, ORANGE)
            write(img, 1882, y + 3, f"{v:.0f} %" if i == 5 else f"{v:.1f}\u00b0", 20, WHITE, True, True)
        tool = r.get("tool", [0, 0, 0])
        hold = r.get("holding")
        for i, t in enumerate(
            [f"{v:.1f} cm" for v in tool]
            + [f"{r['hz']:.0f} Hz", f"{r['ms']:.1f} ms" if r["ms"] else "-", "Holding" if hold else "Empty"]
        ):
            write(
                img, 1416 + i % 3 * 163.5, 818 + i // 3 * 70, t, 24, LIME if i == 5 and hold else WHITE, True
            )
        x = 30
        for v, t in (
            (r["placed"], "placed"),
            (r["missed"], "grips lost"),
            (r["recovered"], "recovered"),
            (f"{r['cycle']:.1f} s" if r["cycle"] else "-", "last pick and place"),
        ):
            x += write(img, x, 950, str(v), 44, WHITE, True) + 10
            x += write(img, x, 957, t, 22) + 38
        write(img, 1890, 957, r["step"], 22, LIME, False, True)
        film.write(img)
        if n % 100 == 0:
            print(f"\r   {100 * n // len(rows)} %", end="", flush=True)
    film.release()
    [c.release() for c in clip.values()]
    print("\r   100 %\nVIDEO SAVED:", out)
    if sys.platform == "win32":
        os.startfile(folder)
