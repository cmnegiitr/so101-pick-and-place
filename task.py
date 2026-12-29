"""The pick-and-place task: search, line up, pick, place and recover."""

import sys
import time

import numpy as np

from .arm import Arm, Lost
from .config import say, setup, state
from .kinematics import (
    BASE,
    OutOfReach,
    across,
    bearing,
    climb,
    outward_and_side,
    reach,
    rotate,
    tip,
)
from .recorder import Recorder, dashboard
from .vision import block_pixel, cams, open_cameras
from .web import start_page


class Job:
    """Everything worked out from the taught positions."""

    def __init__(self, arm):
        if "at" not in setup:
            sys.exit("Run this first: python robot.py teach")
        self.arm = arm
        self.rec = None
        self.at, self.grip, self.drop = (np.array(setup[k][:5]) for k in ("at", "grip", "drop"))
        self.wide = max(setup["at"][5], setup["grip"][5] + 25)
        self.shut = max(0, setup["grip"][5] - 12)
        self.z = tip(self.grip)[2]
        self.high = setup["high"] if "hover" in setup and "high" in setup else self.z + setup["rim"] + 4
        try:
            self.hover = climb(self.grip, self.high)[-1]
            self.down = climb(self.drop, self.high)[::-1]
        except OutOfReach:
            sys.exit(
                "The arm cannot reach high enough there. Teach again with the block and bowl a little closer to the arm."
            )
        self.hover = np.array(setup["hover"]) if "hover" in setup else self.best_view()
        rest = arm.pose()
        time.sleep(1)
        if np.abs(arm.pose() - rest).max() > 2:
            sys.exit("The arm is still moving. Let it rest by itself, then try again.")
        try:
            self.rise = climb(rest[:5], self.high)
        except OutOfReach:
            self.rise = [rest[:5] + (self.hover - rest[:5]) * k for k in np.linspace(0, 1, 25)]
        if min(tip(q)[2] for q in self.rise) < min(tip(rest[:5])[2], self.high) - 1:
            sys.exit("Fold the arm differently and try again.")

    def start(self, film=False):
        """Wait for the person, then rise to the viewing position."""
        input(
            "\nThe arm will move BY ITSELF. Keep clear, with a hand near its power switch, and press ENTER. "
        )
        if film:
            self.rec = Recorder()
        self.arm.power_on()
        say("Getting ready")
        self.arm.go(self.rise, self.wide)
        self.arm.go(across(self.rise[-1], self.hover, self.high), self.wide)

    def home(self):
        """Go back to the resting position the arm started from."""
        self.arm.carrying = False
        say("Going home")
        up = (
            climb(self.arm.last[:5], self.high)
            if tip(self.arm.last[:5])[2] < self.high - 0.5
            else [self.arm.last[:5]]
        )
        self.arm.go(up, self.arm.last[5])
        self.arm.go(across(up[-1], self.rise[-1], self.high), self.wide)
        self.arm.go(self.rise[::-1], self.wide)

    def best_view(self):
        """Small change of tilt that lets the camera look at the widest area."""
        print("Working out the best viewing angle...")
        here = tip(self.hover)
        out, _ = outward_and_side(here)
        best, score = self.hover, -1
        for t in (0, 6, -6, 12, -12):
            try:
                q = reach(self.hover + [0, 0, 0, t, 0], here, level=True)
            except OutOfReach:
                continue
            n = 0
            for far in (13, 15, 17, 20, 24, 27):
                try:
                    reach(q, [*(BASE + out * far), self.high], level=True)
                    n += 1
                except OutOfReach:
                    pass
            if n > score:
                best, score = q, n
        return best

    def complaint(self, xy):
        """What to tell the person about a block that cannot be reached."""
        return (
            "The block is too "
            + ("close to the arm" if np.linalg.norm(xy - BASE) < 18 else "far away")
            + ". Please move it"
        )

    def above(self, xy):
        """Joint angles that look down on a table position."""
        return reach(
            self.hover + [bearing(xy) - bearing(tip(self.hover)), 0, 0, 0, 0],
            [xy[0], xy[1], self.high],
            level=True,
        )

    def offset(self, px):
        """How far the block is from being lined up, in cm on the table."""
        move = np.linalg.solve(np.array(setup["view"]["per_cm"]), np.array(setup["view"]["target"]) - px)
        out, side = outward_and_side(tip(self.arm.last[:5]))
        return out * move[0] + side * move[1]

    def in_bowl(self, xy):
        """True for a block that is already in the bowl."""
        return np.linalg.norm(xy - tip(self.drop)[:2]) < 8

    def see(self):
        """Table position of the block, or None."""
        px = block_pixel()
        if px is None:
            return None
        xy = tip(self.arm.last[:5])[:2] + self.offset(px)
        if self.in_bowl(xy):
            return None
        state["cube"] = [round(float(v), 1) for v in xy]
        return xy

    def search(self):
        """Look straight ahead, then to both sides."""
        home = tip(self.hover)[:2] - BASE
        for a in (0, 18, -18, 36, -36):
            try:
                q = self.above(BASE + rotate(home, a))
            except OutOfReach:
                continue
            self.arm.go([q], self.wide, 8)
            xy = self.see()
            if xy is not None:
                return xy

    def line_up(self, xy):
        """Move towards the block in small steps, looking again each time."""
        for _ in range(14):
            here = tip(self.arm.last[:5])[:2]
            gap = xy - here
            far = np.linalg.norm(gap)
            if far < 0.35:
                return xy
            step = here + gap * min(1, 5 / far)
            try:
                q = self.above(step)
            except OutOfReach:  # go around: turn first, keeping the distance
                q = self.above(BASE + rotate(here - BASE, np.clip(bearing(step) - bearing(here), -15, 15)))
                if np.abs(q - self.arm.last[:5]).max() < 1:
                    raise
            self.arm.go([q], self.wide, 8)
            xy = self.see()
            if xy is None:
                return None
        return None

    def pick(self, xy):
        """Pick up the block at a table position and drop it in the bowl."""
        spin = bearing(xy) - bearing(tip(self.grip))
        turned = np.array([spin, 0, 0, 0, 0])
        gap = rotate(tip(self.at)[:2] - tip(self.grip)[:2], spin)
        at = reach(self.at + turned, [*(xy + gap), tip(self.at)[2]])
        grip = reach(self.grip + turned, [*xy, self.z])
        say("Going down")
        self.arm.go(climb(at, self.high)[::-1], self.wide)
        say("Gripping")
        self.arm.go([at, grip], self.shut)
        got = self.arm.pose()[5]
        print(f"   gripper at {got:.0f} (the block is there above {setup['limit']:.0f})")
        if got <= setup["limit"]:
            raise Lost
        self.arm.carrying = True
        state["holding"] = True
        state["cube"] = None
        say("Lifting")
        up = climb(grip, self.high)
        self.arm.go(up, self.shut)
        say("Carrying to the bowl")
        self.arm.go(across(up[-1], self.down[0], self.high), self.shut)
        self.arm.go(self.down, self.shut)
        self.arm.carrying = False
        state["holding"] = False
        say("Releasing")
        self.arm.go([self.drop], self.wide, 4)
        say("Returning")
        self.arm.go(self.down[::-1], self.wide, 4)

    def retreat(self):
        """After a lost grip: open, go straight up."""
        self.arm.carrying = False
        state["holding"] = False
        state["cube"] = None
        q = self.arm.last[:5]
        self.arm.go([q], self.wide, 4)
        if tip(q)[2] < self.high - 0.5:
            self.arm.go(climb(q, self.high), self.wide, 4)


def run(work, film=False):
    """Open everything, do the work, and always send the arm home and switch it off."""
    open_cameras()
    start_page()
    arm = Arm()
    job = None
    try:
        job = Job(arm)
        job.start(film)
        work(job)
        job.home()
        print("DONE")
    except OutOfReach:
        print("\nThat spot is out of reach. Teach again with the block about 18 cm from the arm's base.")
        if job:
            job.home()
    except KeyboardInterrupt:
        if job and arm.powered:
            print("\nStopping. The arm goes home first (press Ctrl+C again to cut the motors).")
            job.home()
    finally:
        if job and job.rec:
            job.rec.stop()
        arm.off()
        for camera in cams.values():
            camera.stop()
        if job and job.rec:
            dashboard(job.rec.folder)
