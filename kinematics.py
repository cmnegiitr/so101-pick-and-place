"""Forward and inverse kinematics of the SO-101 arm. Lengths are in cm, angles in degrees."""

import numpy as np

# Position (m) and rotation (rad) of each joint relative to the one before, from the SO-101 model
CHAIN = [
    ((0.038835, -8.9766e-09, 0.0624), (3.1416, 0, -3.1416)),
    ((-0.030399, -0.018278, -0.0542), (-1.5708, -1.5708, 0)),
    ((-0.11257, -0.028, 0), (0, 0, 1.5708)),
    ((-0.1349, 0.0052, 0), (0, 0, -1.5708)),
    ((0, -0.0611, 0.0181), (1.5708, 0.04868, 3.1416)),
    ((-0.0079, -0.00021812, -0.098127), (0, 3.1416, 0)),
]
BASE = np.array([3.88, 0.0])  # centre of the turning base on the table

# Joint limits
LOW, HIGH = np.array([-100, -91, -96, -96, -170]), np.array([100, 91, 96, 96, 170])


def turn(axis, t):
    """Rotation matrix for an angle t (radians) around one axis."""
    c, s = np.cos(t), np.sin(t)
    return np.array(
        {
            "x": [[1, 0, 0], [0, c, -s], [0, s, c]],
            "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
            "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]],
        }[axis]
    )


def frame(q):
    """Fingertip position in cm, and rotation."""
    R, p = np.eye(3), np.zeros(3)
    for (xyz, rpy), a in zip(CHAIN, list(q) + [0]):
        p = p + R @ np.array(xyz) * 100
        R = R @ turn("z", rpy[2]) @ turn("y", rpy[1]) @ turn("x", rpy[0]) @ turn("z", np.radians(a))
    return p, R


def tip(q):
    """Fingertip position in cm."""
    return frame(q)[0]


def bones(q):
    """Position of every joint, for the live 3D model."""
    R, p, out = np.eye(3), np.zeros(3), [[0.0, 0.0, 0.0]]
    for (xyz, rpy), a in zip(CHAIN, list(q) + [0]):
        p = p + R @ np.array(xyz) * 100
        out.append([round(float(v), 1) for v in p])
        R = R @ turn("z", rpy[2]) @ turn("y", rpy[1]) @ turn("x", rpy[0]) @ turn("z", np.radians(a))
    return out


class OutOfReach(Exception):
    """The arm cannot get to the requested position."""


def reach(q, goal, level=False):
    """Joint angles that put the fingertips at goal, by damped least squares starting from q.

    With level=True, the gripper keeps its tilt.
    """
    start = np.array(q, float)
    q = start.copy()
    goal = np.array(goal, float)
    tilt = np.array([0, 1, 1, 1, 0.0])
    for n in range(300):
        err = goal - tip(q)
        slip = tilt @ (start - q) if level else 0
        if n > 5 and np.linalg.norm(err) < 0.03 and abs(slip) < 0.3:
            return q
        J = np.array([(tip(q + d) - tip(q - d)) / 2 for d in np.eye(5)]).T
        J[:, 4] = 0
        if level:
            J = np.vstack([J, tilt * 0.2])
            err = np.append(err, slip * 0.2)
        Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(len(J)))
        q = np.clip(q + np.clip(Ji @ err + (np.eye(5) - Ji @ J) @ (start - q) * 0.05, -3, 3), LOW, HIGH)
    if np.linalg.norm(goal - tip(q)) < 0.5 and (not level or abs(tilt @ (start - q)) < 3):
        return q
    raise OutOfReach


def climb(q, z):
    """Straight up or down, planned from both ends so no joint drifts into its limit."""
    q = np.array(q, float)
    p = tip(q)
    top = reach(q, [p[0], p[1], z])
    n = max(2, int(abs(z - p[2])))
    middle = [
        reach(q + (top - q) * k, [p[0], p[1], p[2] + (z - p[2]) * k]) for k in np.linspace(0, 1, n + 1)[1:-1]
    ]
    return [q] + middle + [top]


def across(a, b, z):
    """From a to b without going below z."""
    path = [a]
    for k in np.linspace(0, 1, 13)[1:-1]:
        q = a + (b - a) * k
        p = tip(q)
        path.append(reach(q, [p[0], p[1], max(p[2], z)]))
    return path + [b]


def rotate(v, deg):
    """Turn a 2D vector by an angle in degrees."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def bearing(xy):
    """Direction of a table position, seen from the arm's base."""
    d = np.array(xy[:2]) - BASE
    return np.degrees(np.arctan2(d[1], d[0]))


def outward_and_side(xy):
    """Unit vectors pointing away from the base and to its side, at a table position."""
    d = np.array(xy[:2]) - BASE
    d = d / np.linalg.norm(d)
    return d, np.array([-d[1], d[0]])
