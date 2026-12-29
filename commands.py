"""The steps a person runs: cameras, teach, learn and play."""

import sys
import threading
import time

import numpy as np

from .arm import Arm, Lost
from .config import save, say, setup, state
from .kinematics import BASE, OutOfReach, climb, frame, outward_and_side, reach, tip
from .task import run
from .vision import Camera, block_pixel, cams
from .web import start_page


def cameras():
    """Show every camera and ask which one is on the arm."""
    print("Looking for cameras...")
    for n in range(6):
        c = Camera(n)
        time.sleep(1.2)
        if c.img is None:
            c.stop()
        elif c.img.mean() < 25:
            c.stop()
            print("  camera", n, "is black, so it is hidden")
        else:
            cams[str(n)] = c
            print("  found camera", n)
    if not cams:
        sys.exit("No camera found.")
    state["title"] = "Which camera is which?"
    state["step"] = "Type the numbers in the terminal"
    start_page()
    setup["wrist"] = int(input("Number of the ARM (wrist) camera: "))
    t = input("Number of the TABLE camera (just press ENTER if there is none): ").strip()
    setup["table"] = int(t) if t else None
    save()
    print("SAVED")


def wrong(step, p, table, rim, got):
    """What is wrong with a taught position, or None."""
    here = tip(p[:5])
    up = here[2] - table
    if step == "grip":
        d = np.linalg.norm(here[:2] - BASE)
        if up > 2.5:
            return f"The gripper is {up:.1f} cm above the table. Put the block flat on the table and lower the gripper to about 1 cm."
        if p[5] > 30:
            return "The gripper is not closed enough. Close it firmly on the block."
        if not 14 <= d <= 25:
            return f"The block is {d:.0f} cm from the arm. Put it about 18 cm away."
        return None
    if up < rim:
        return f"Too low. Lift the gripper {rim + 1 - up:.0f} cm more."
    if up > rim + 7:
        return f"Too high. Lower the gripper {up - rim - 3:.0f} cm."
    apart = np.linalg.norm(here[:2] - tip(got["grip"][:5])[:2])
    if apart < 12:
        return f"The bowl is only {apart:.0f} cm from the block. Move the bowl further away."
    try:
        climb(np.array(p[:5]), table + rim + 8)
    except OutOfReach:
        return "The arm cannot reach well there. Move the bowl a little closer to the arm."
    return None


def ask(arm, text, table=None, target=""):
    """Wait for ENTER while showing the live height."""
    print("\n" + text)
    done = threading.Event()

    def show():
        while not done.is_set():
            try:
                print(
                    f"\r   height now {tip(arm.pose()[:5])[2] - table:5.1f} cm   (target {target})   press ENTER when ready ",
                    end="",
                    flush=True,
                )
            except Exception:
                pass
            done.wait(0.3)

    if table is None:
        input("   press ENTER when ready ")
        return arm.pose().tolist()
    t = threading.Thread(target=show, daemon=True)
    t.start()
    try:
        input()
    finally:
        done.set()
        t.join(3)
    return arm.pose().tolist()


def teach():
    """Record the table, the grip and the bowl while a person moves the arm by hand."""
    arm = Arm()
    got = {}
    try:
        while True:
            try:
                rim = float(input("Height of the bowl in cm (measure it): ").strip())
            except ValueError:
                rim = 0
            if 5 <= rim <= 14:
                break
            print("   Type a number from 5 to 14, for example 9")
        print("\nMotors are off, so SUPPORT THE ARM and move it by hand.")
        table = tip(
            ask(
                arm,
                "1/3  TABLE: close the gripper, point it straight down and touch the table with the fingertips, near the block",
            )[:5]
        )[2]
        print("      GOOD")
        for step, text, target in (
            (
                "grip",
                "2/3  GRIP: block flat on the table, gripper straight down and closed firmly on the block",
                "about 1 cm",
            ),
            (
                "drop",
                "3/3  BOWL: lift the arm and hold the gripper above the middle of the bowl",
                f"{rim + 1:.0f} to {rim + 6:.0f} cm",
            ),
        ):
            while True:
                p = ask(arm, text, table, target)
                bad = wrong(step, p, table, rim, got)
                if not bad and step == "grip":  # exact height, and the open position, are worked out here
                    here, R = frame(p[:5])
                    goal = [here[0], here[1], table + 1.0]
                    side = np.array([R[0, 0], R[1, 0]])
                    side = side / np.linalg.norm(side) * 1.2  # keeps the fixed finger clear of the block
                    try:
                        q = reach(p[:5], goal)
                        climb(q, table + rim + 5)
                        at = reach(q, [goal[0] + side[0], goal[1] + side[1], goal[2]])
                        climb(at, table + rim + 5)
                        p = [*map(float, q), p[5]]
                        got["at"] = [*map(float, at), min(95.0, p[5] + 30)]
                    except OutOfReach:
                        bad = "The arm cannot lift high enough from there. Put the block about 18 cm from the arm and point the gripper straight down."
                if not bad:
                    got[step] = p
                    print("      GOOD", [round(v) for v in p])
                    break
                print("      NOT YET:", bad)
    finally:
        arm.off()
    setup.update(got, rim=rim)
    setup.pop("view", None)
    setup.pop("hover", None)
    save()
    print(
        "\nSAVED. Leave the bowl where it is, take the block away, fold the arm to rest, then run: python robot.py learn"
    )


def learn():
    """Do a test grip, then measure how the wrist picture shifts when the arm moves."""
    for k in ("view", "hover", "high"):
        setup.pop(k, None)

    def work(job):
        arm = job.arm
        say("Testing an empty grip")
        arm.go([job.hover], job.shut)
        empty = float(arm.pose()[5])
        arm.go([job.hover], job.wide)
        while True:
            say("Going down slowly")
            arm.go(climb(job.at, job.high)[::-1], job.wide)
            while True:  # the person puts the block between the fingers, and can correct the height
                say("Put the block between the fingers")
                a = (
                    input(
                        "\n   The arm is holding still. Put the block BETWEEN the two fingers (push it with a ruler).\n"
                        "   Fingers too high: type d + ENTER.   Too low: type u + ENTER.\n"
                        "   Block in place and hands away: just press ENTER. The gripper will close.  "
                    )
                    .strip()
                    .lower()
                )
                if a not in ("u", "d"):
                    break
                dz = 0.5 if a == "u" else -0.5
                try:
                    at, grip = (reach(q, tip(q) + [0, 0, dz]) for q in (job.at, job.grip))
                except OutOfReach:
                    print("   The arm cannot go further that way.")
                    continue
                job.at, job.grip = at, grip
                job.z = tip(grip)[2]
                arm.go([job.at], job.wide)
            say("Test grip")
            arm.go([job.at, job.grip], job.shut)
            held = float(arm.pose()[5])
            arm.go([job.grip], job.wide)
            arm.go([job.at], job.wide)
            print(f"   gripper: empty {empty:.0f}, on the block {held:.0f}")
            if held - empty >= 4:
                break
            print("   NOT YET: the gripper closed without the block. Let's do it again.")
            arm.go(climb(job.at, job.high), job.wide)
        arm.go(climb(job.at, job.high), job.wide)
        say("Looking at the block")
        arm.go([job.hover], job.wide)
        target = block_pixel()
        if target is None:
            job.home()
            sys.exit(
                "The arm camera cannot see the red block from above. Check the light and the camera angle."
            )
        here = tip(job.hover)[:2]
        out, side = outward_and_side(here)
        cols = []
        for d, a, b in ((out, 0, 3), (side, -2, 2)):
            say("Learning how the camera moves")
            pix = []
            for s in (a, b):
                arm.go([job.above(here + d * s)], job.wide)
                p = block_pixel()
                if p is None:
                    job.home()
                    sys.exit(
                        "The block left the picture while learning. Check the light and the camera angle."
                    )
                pix.append(p)
            cols.append((pix[1] - pix[0]) / (b - a))
        per_cm = np.array(cols).T
        print(f"   camera: {np.round(per_cm, 1).tolist()} pixels per cm")
        if abs(np.linalg.det(per_cm)) < 20:
            job.home()
            sys.exit("The camera picture did not change enough. Check that the wrist camera is fixed firmly.")
        setup.update(
            at=[*job.at.tolist(), min(95.0, held + 30)],
            grip=[*job.grip.tolist(), held],
            high=float(job.high),
            hover=job.hover.tolist(),
            view={"target": target.tolist(), "per_cm": per_cm.tolist()},
            limit=(held + empty) / 2,
        )
        save()
        print("LEARNED")

    run(work)


def play(count):
    """Pick and place `count` blocks, trying again after every lost grip."""
    if "view" not in setup:
        sys.exit("Run this first: python robot.py learn")

    def work(job):
        tries = 0
        quiet = time.time()
        while state["placed"] < count:
            say("Looking for the block")
            xy = job.search()
            try:
                xy = job.line_up(xy) if xy is not None else None
            except OutOfReach:
                say(job.complaint(xy))
                time.sleep(1.5)
                xy = None
            if xy is None:
                if time.time() - quiet > 90:
                    say("No block for 90 seconds")
                    return
                continue
            quiet = time.time()
            try:
                job.pick(xy)
                state["cycle"] = round(time.time() - quiet, 1)
                state["placed"] += 1
                state["recovered"] += tries > 0
                tries = 0
                say("Placed!")
                quiet = time.time()
            except Lost:
                tries += 1
                state["missed"] += 1
                say("Lost the block. Trying again")
                job.retreat()
            except OutOfReach:
                say(job.complaint(xy))
                time.sleep(1.5)
        print(f"\nPlaced {state['placed']}, grips lost {state['missed']}, recovered {state['recovered']}")

    run(work, film=True)
