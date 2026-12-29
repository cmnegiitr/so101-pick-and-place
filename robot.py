"""Command line for the SO-101 pick-and-place demo.

Run the commands in this order: cameras, teach, learn, play.
"""

import argparse

from so101_demo.commands import cameras, learn, play, teach
from so101_demo.recorder import dashboard
from so101_demo.vision import cams


def main():
    parser = argparse.ArgumentParser(
        description="SO-101 pick and place that notices a lost grip and tries again."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cameras", help="choose the wrist camera and the table camera")
    commands.add_parser("teach", help="show the arm the table, the block and the bowl by hand")
    commands.add_parser("learn", help="measure the camera view and do a test grip (the arm moves)")
    run = commands.add_parser("play", help="pick and place blocks, then save a video (the arm moves)")
    run.add_argument("count", nargs="?", type=int, default=5, help="number of blocks to place (default: 5)")
    commands.add_parser("video", help="render the video of the last recording again")
    args = parser.parse_args()

    try:
        if args.command == "play":
            play(args.count)
        else:
            {"cameras": cameras, "teach": teach, "learn": learn, "video": dashboard}[args.command]()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        for camera in list(cams.values()):
            camera.stop()


if __name__ == "__main__":
    main()
