"""Connection to the SO-101 follower arm, with smooth motion and grip checks."""

import sys
import time

import numpy as np

from .config import JOINTS, SERIAL, SPEED, setup, state
from .kinematics import bones, tip


def telemetry(q):
    """Measured arm position for the live page."""
    b = bones(q[:5])
    table = tip(setup["grip"][:5])[2] - 1 if "grip" in setup else 0
    state.update(
        joints=[round(float(v), 1) for v in q],
        bones=b,
        floor=round(float(table), 1),
        tool=[b[-1][0], b[-1][1], round(b[-1][2] - float(table), 1)],
    )


class Lost(Exception):
    """The gripper is no longer holding the block."""


def make_bus_patient(bus_class):
    """Repeat a motor message when its reply is corrupted or late, reopening the port to clear the line."""
    if getattr(bus_class, "patient", False):
        return

    def retry(method):
        def call(bus, *args, num_retry=0, **kwargs):
            for attempt in range(4):
                try:
                    return method(bus, *args, num_retry=max(2, num_retry), **kwargs)
                except ConnectionError:
                    if attempt == 3:
                        raise
                    time.sleep(0.15)
                    bus._bus = None
                    time.sleep(0.05)
                    bus._bus = bus._open_bus()

        return call

    for name in ("ping", "read", "write", "sync_read", "disable_torque", "enable_torque"):
        setattr(bus_class, name, retry(getattr(bus_class, name)))
    bus_class.patient = True


class Arm:
    """The follower arm. Opening it leaves the motors off, so it can be moved by hand."""

    def __init__(self):
        from lerobot.motors import SerialMotorsBus as Bus
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        from serial.tools.list_ports import comports

        make_bus_patient(Bus)
        ports = [
            p.device
            for p in comports()
            if (SERIAL in (p.serial_number or "").upper() if SERIAL else p.vid == 0x1A86)
        ]
        if len(ports) > 1:
            sys.exit(
                "Several arms found. Unplug the leader arm, or set ROBOT_SERIAL to the follower's USB serial number."
            )
        if not ports:
            sys.exit("The follower arm was not found. Check its USB cable and its 12 V power.")

        self.bot = SO101Follower(
            SO101FollowerConfig(port=ports[0], id="so101_follower", max_relative_target=20.0)
        )
        self.bus = self.bot.bus
        self.bus.connect(handshake=False)
        self.bus.disable_torque()
        cal = self.bus.read_calibration()  # the calibration is stored in the motors
        if any(c.range_max - c.range_min > 4000 for m, c in cal.items() if m != "wrist_roll"):
            sys.exit("The motors have no saved calibration. Calibrate the arm with LeRobot first.")
        self.bot.calibration = cal
        self.bus.calibration = cal
        self.bot._save_calibration()
        self.sag = np.zeros(6)
        self.powered = False
        self.carrying = False
        self.beat = 0
        self.count = 0

    def pose(self):
        """Measured joint angles and gripper opening."""
        p = self.bus.sync_read("Present_Position")
        q = np.array([p[m] for m in JOINTS + ["gripper"]])
        telemetry(q)
        return q

    def power_on(self):
        """Switch the motors on, holding the current position."""
        self.bus.sync_write("Goal_Position", self.bus.sync_read("Present_Position"))
        self.bus.disconnect(disable_torque=False)
        self.bot.connect(calibrate=False)
        self.powered = True
        self.last = self.pose()

    def send(self, x):
        """Send one target position, corrected for sag."""
        self.bot.send_action({f"{m}.pos": float(v) for m, v in zip(JOINTS + ["gripper"], x + self.sag)})
        time.sleep(0.02)
        now = time.time()
        gap = now - self.beat
        self.beat = now
        self.count += 1
        if gap < 0.5:
            state["hz"] = round(state["hz"] * 0.95 + 0.05 / gap if state["hz"] else 1 / gap, 1)
        if self.count % 5 == 0:
            self.pose()

    def holding(self):
        """True while the gripper is kept open by something between its fingers."""
        return self.pose()[5] > setup["limit"]

    def go(self, path, hand, settle=12):
        """Move smoothly along a path with the gripper at `hand`; raise Lost if a carried block is dropped."""
        pts = np.vstack([self.last] + [np.append(p, hand) for p in path])
        far = np.append(0, np.cumsum(np.abs(np.diff(pts, axis=0)).max(1)))
        n = max(15, int(far[-1] / SPEED * 50))
        for i in range(1, n + 1):
            k = i / n
            s = far[-1] * k * k * (3 - 2 * k)
            self.last = np.array([np.interp(s, far, pts[:, j]) for j in range(6)])
            self.send(self.last)
            if self.carrying and i % 8 == 0 and not self.holding():
                raise Lost
        self.last = pts[-1]
        for _ in range(settle):  # correct the arm sagging under its own weight
            self.sag[:5] = np.clip(self.sag[:5] + 0.25 * (self.last[:5] - self.pose()[:5]), -6, 6)
            for _ in range(3):
                self.send(self.last)
        if self.carrying and not self.holding():
            raise Lost

    def off(self):
        """Switch the motors off and close the port."""
        if self.powered:
            self.bot.disconnect()
        else:
            self.bus.disconnect()
