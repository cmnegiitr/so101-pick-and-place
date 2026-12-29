"""Checks that run without a robot:  python -m pytest"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so101_demo import kinematics, vision

GRIP = np.array([-23.0, -61, 90, 26, 61])


def test_reach_hits_the_goal():
    goal = kinematics.tip(GRIP) + [2, -3, 4]
    assert np.linalg.norm(kinematics.tip(kinematics.reach(GRIP, goal)) - goal) < 0.1


def test_climb_is_vertical():
    start = kinematics.tip(GRIP)
    for q in kinematics.climb(GRIP, start[2] + 12):
        assert np.linalg.norm(kinematics.tip(q)[:2] - start[:2]) < 0.2


def test_far_goal_is_refused():
    with pytest.raises(kinematics.OutOfReach):
        kinematics.reach(GRIP, [90, 0, 5])


def test_red_block_is_found_and_orange_is_ignored():
    img = np.full((480, 640, 3), (48, 60, 75), np.uint8)
    cv2.rectangle(img, (50, 50), (200, 200), (20, 120, 240), -1)  # orange, like the arm
    assert vision.find_block(img) is None
    cv2.rectangle(img, (300, 200), (360, 260), (40, 40, 220), -1)  # red
    x, y, w, h = vision.find_block(img)
    assert abs(x + w / 2 - 330) < 4 and abs(y + h / 2 - 230) < 4
