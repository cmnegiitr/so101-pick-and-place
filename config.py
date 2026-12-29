"""Shared settings, saved setup and live state."""

import json
import os
from pathlib import Path

# What the person taught and the arm learned
FILE = Path.home() / "robot_demo" / "setup.json"

# USB serial number of the follower arm; only needed when several arms are plugged in
SERIAL = os.environ.get("ROBOT_SERIAL", "").upper()

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SPEED = 40  # degrees per second

setup = json.loads(FILE.read_text()) if FILE.exists() else {}

# Live values, shown on the dashboard and written to every recording
state = {
    "title": "The Robot You Can't Trick",
    "step": "Starting",
    "placed": 0,
    "missed": 0,
    "recovered": 0,
    "seen": False,
    "hz": 0,
    "ms": 0,
    "cycle": 0,
    "cube": None,
    "holding": False,
}


def save():
    """Write the setup to disk."""
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(setup, indent=1))


def say(text):
    """Show the current step in the terminal and on the dashboard."""
    state["step"] = text
    print("  ", text, flush=True)
