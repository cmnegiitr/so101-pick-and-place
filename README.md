# The Robot You Can't Trick

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey)
![Robot](https://img.shields.io/badge/robot-SO--101-orange)

An SO-101 robot arm that finds a red block, places it in a bowl, **notices when it has lost its grip, and tries again**. It runs on a laptop with two USB cameras, and no AI model is trained.



https://github.com/user-attachments/assets/97cfe394-3eef-4cbd-a0e9-1f9dbca96b36


![Dashboard with both cameras, the current step and the live arm model](docs/dashboard.jpg)

*The dashboard with real camera pictures. The numbers in this picture are samples.*

## Why

Many small robot demos replay a fixed movement. If the block moves or slips, the robot carries on with an empty gripper. This project closes that loop: the arm looks before it reaches, checks what it is holding, and goes back when something went wrong.

## Features

- **Finds the block** with the wrist camera, wherever it lies within reach
- **Detects a lost grip**, both when gripping and while carrying
- **Recovers by itself:** it lifts, searches and tries again
- **Live dashboard:** both cameras, current step, 3D arm model, joint angles, camera FPS and score
- **Automatic video:** saves every run as a Full HD `dashboard.mp4`

## How it works

```mermaid
flowchart LR
    A[Find block] --> B[Line up] --> C[Go down] --> D[Grip]
    D --> E{Holding it?}
    E -- yes --> F[Lift and carry]
    F --> G{Still holding?}
    G -- yes --> H[Release in bowl] --> A
    E -- no --> R[Lift and retry]
    G -- no --> R --> A
```

| Part | Method |
|---|---|
| Block detection | Colour threshold in HSV with OpenCV |
| Lining up | Small steps, with a new picture after each one. `learn` measures how the picture shifts per cm |
| Motion | Forward and inverse kinematics (damped least squares) from the SO-101 model |
| Paths | Straight up and down, and always above the bowl's edge when moving sideways |
| Grip check | The gripper cannot close fully when something is between its fingers |
| Sag correction | Measured joint angles are compared with the target after each move |

## Hardware

- SO-101 follower arm, assembled and calibrated with [LeRobot](https://github.com/huggingface/lerobot)
- USB camera fixed to the gripper
- Second USB camera showing the table (optional, but needed for the full dashboard)
- Red block, about 3 cm wide
- Bowl, 5 to 14 cm high

## Installation

**Windows**

```powershell
git clone https://github.com/cmnegiitr/so101-pick-and-place.git
cd so101-pick-and-place
py -3.12 -m venv env
.\env\Scripts\activate
pip install -r requirements.txt
```

**Linux**

```bash
git clone https://github.com/cmnegiitr/so101-pick-and-place.git
cd so101-pick-and-place
python3.12 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

## Usage

Run the commands in this order:

| Step | Command | What happens |
|---|---|---|
| 1 | `python robot.py cameras` | You choose the wrist camera and the table camera |
| 2 | `python robot.py teach` | You move the arm by hand to the table, the block and the bowl |
| 3 | `python robot.py learn` | The arm does a test grip and measures its camera view |
| 4 | `python robot.py play 5` | The arm places 5 blocks and saves a video |

`python robot.py video` renders the last recording again. The dashboard opens at `http://localhost:8000`.

Steps 1 to 3 are needed only once. Repeat `teach` if the arm or the bowl moves, and `learn` if the wrist camera moves.

## Safety

> **The arm moves by itself during `learn` and `play`.**

- Keep clear of the arm, with one hand near its power switch.
- Never reach towards the gripper while the arm is moving. Use a stick to move the block.
- Ctrl+C sends the arm home first. Cutting the power makes it drop.

## Configuration

| Setting | Where | Default |
|---|---|---|
| Follower arm, when several arms are plugged in | `ROBOT_SERIAL` environment variable | The only arm found |
| Speed | `SPEED` in `so101_demo/config.py` | 40 degrees per second |
| Block colour | `find_block` in `so101_demo/vision.py` | Red |
| Taught positions | `robot_demo/setup.json` in your home folder | Created by `teach` |

## Project structure

```
robot.py                Command line
so101_demo/
  config.py             Settings, saved setup and live state
  kinematics.py         Forward and inverse kinematics, path planning
  vision.py             Cameras and block detection
  arm.py                Motor connection, smooth motion, grip check
  task.py               Search, line up, pick, place and recover
  commands.py           cameras, teach, learn and play
  web.py                Live dashboard server
  recorder.py           Recording and video rendering
tests/                  Checks that run without a robot
```

## Results

The full cycle, including moved and stolen blocks, works in a simulated test. Measurements on the real arm will follow.

| Test | Result |
|---|---|
| Blocks placed | To be measured on the real arm |
| Lost grips recovered | To be measured on the real arm |

## Limitations

- The block must lie at roughly the angle it was taught, because the gripper does not turn to match it.
- Only one red block is handled at a time.
- Other red objects, or skin close to the wrist camera, can be mistaken for the block.
- Strong changes in light can affect the detection.

## Tests

```
pip install pytest
python -m pytest
```

## Roadmap

- Turn the gripper to match the block's angle
- Sort blocks by colour
- Measure the recovery rate over 100 runs

## Acknowledgements

Built with [LeRobot](https://github.com/huggingface/lerobot) and [OpenCV](https://opencv.org). The arm's dimensions come from the [SO-ARM100 / SO-101](https://github.com/TheRobotStudio/SO-ARM100) project. The code was developed with the help of an AI assistant.
