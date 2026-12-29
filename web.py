"""Live dashboard, served at http://localhost:8000."""

import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from .config import state
from .vision import cams, find_block, solid

CHOOSE_PAGE = (Path(__file__).parent / "choose_cameras.html").read_text(encoding="utf-8")

DASHBOARD_PAGE = (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")


class Web(BaseHTTPRequestHandler):
    """Serves the page, the live values and single camera pictures."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        name = self.path.split("?")[0].strip("/")
        try:
            if name in cams:
                cam = cams[name]
                img = np.zeros((480, 640, 3), np.uint8) if cam.img is None else cam.img.copy()
                t0 = time.perf_counter()
                b = find_block(img)
                if name == "wrist":
                    state["ms"] = round(state["ms"] * 0.9 + 0.1 * (time.perf_counter() - t0) * 1000, 1)
                if b and name != "wrist" and not solid(img, b):
                    b = None
                if b:
                    x, y, w, h = b
                    cv2.rectangle(img, (x - 5, y - 5), (x + w + 5, y + h + 5), (60, 230, 120), 2)
                    cv2.putText(
                        img,
                        "red block",
                        (x - 5, max(18, y - 12)),
                        cv2.FONT_HERSHEY_DUPLEX,
                        0.6,
                        (60, 230, 120),
                        1,
                        cv2.LINE_AA,
                    )
                if time.time() - cam.when > 2:
                    cv2.putText(
                        img,
                        "CAMERA STOPPED",
                        (170, 250),
                        cv2.FONT_HERSHEY_DUPLEX,
                        1.1,
                        (60, 60, 255),
                        2,
                        cv2.LINE_AA,
                    )
                jpg = cv2.imencode(".jpg", img)[1].tobytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            else:
                views = "".join(
                    f"<figure><img data-n={n}><figcaption>{n.capitalize()} camera</figcaption></figure>"
                    for n in cams
                )
                body = (
                    json.dumps(
                        {
                            **state,
                            "fps": {
                                n: round(c.fps) if time.time() - c.when < 2 else 0
                                for n, c in list(cams.items())
                            },
                        }
                    )
                    if name == "state"
                    else (
                        DASHBOARD_PAGE
                        if set(cams) == {"wrist", "table"}
                        else CHOOSE_PAGE.replace("VIEWS", views)
                    )
                ).encode()
                self.send_response(200)
                self.send_header(
                    "Content-Type", "application/json" if name == "state" else "text/html; charset=utf-8"
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        except (ConnectionError, OSError):
            pass


def start_page():
    """Start the dashboard in the background and open it in the browser."""
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Web)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("Live view: http://localhost:8000")
    webbrowser.open("http://localhost:8000")
