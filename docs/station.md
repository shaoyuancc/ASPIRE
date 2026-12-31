# Station

A robot station that runs behind a server: a simulation or, behind the same calls, real hardware.
The harness knows neither. It talks to the server through the station's own client, `station_link`,
and reads the parts of the robot, its cameras, the task and its length from it.

This benchmark is not part of the published harness.

## Setup

```bash
uv sync --frozen --python 3.12 --extra station  # with UV_PROJECT_ENVIRONMENT=.venv-station
export PYTHONPATH=<folder of station_link.py>
export STATION_SOCKET=<socket of the station server>
```

The environment has no simulator and no torch: the station draws its own images, outside of this
process, so a run needs no `MUJOCO_*` or EGL variables. The model services are the shared ones
(ports 8114, 8115, 8116, 8118). PyRoki and cuRobo must have been started for the robot of this
station (`STATION_ROBOT_DIR`); SAM3 and Contact-GraspNet serve every robot.

The name of the task, its length in control ticks and its words:

```bash
.venv-station/bin/python -c "
from cap_harness.station.registry import StationTaskRegistry
for task in StationTaskRegistry().enumerate_tasks():
    print(task.task_name, task.horizon, task.language)
"
```

The suite is the name of the task and the task id is always 0:
`{"benchmark": "station", "suite": "<task name>", "task_id": 0}`.

```bash
.venv-station/bin/cap-harness run --benchmark station --suite <task name> --task-id 0 --seed 51 \
  --program program.py
```

The step limit is the length of the task. `--init-mode` is `saved`, and a seed is always the same
scene. `--camera-width` and `--camera-height` have no effect, because the station fixes the size of
its images; `run.json` records the true one.

When a program ends before the time is over, also with an error, `run` ends the episode at once, so
a program that only looks or tests one motion costs no more than that. `run-batch`,
`evosearch_eval.py` and `run_validation.py` compare programs. They let the scene go on to the end of the time while the robot
stands still, as the final scoring does, because what is left undone counts: cups that go by on a
belt are missed, for example. With `STATION_PLAY_OUT=1` in the environment `run` does this too, and
with `STATION_PLAY_OUT=0` `run-batch` does not.

After the last step every motion fails with `run reached max_steps=...`, `timestamp_s` stands still
and the program goes on. A loop that does not look at the result of its motions, or that waits for a
later time than a smaller `--max-steps` allows, never ends. To work until the time is over is normal
on a station: `outcome.json` then says `step_limit` or `environment_truncated` and still
`program_ok: true`, also if the program stopped with an error because its last motion failed.

An episode takes minutes to compute, or hours for a long task, so the `timeout 600` of the skills can
kill it. Measure one episode and allow twice its time. An episode that was killed has no result, and
comparisons count it as failed.

An episode of 600 s writes 1 to 1.5 GB, nearly all of it under `media/`, and longer ones write more
in proportion. A whole campaign is several hundred episodes. Look at the free space (`df -h .`)
before each sweep. When it gets short, delete the `media/` folders of runs that nobody will look at
again. Keep the other files: scores and the scripts that skip finished runs need them.

## Semantics

Everything that depends on the robot is looked up at run time:

| What | Where |
| --- | --- |
| Arms | `get_robot_state().arms`, `station.get_controller_metadata()["arm_names"]` |
| Joints, limits, speeds, home angles | `station.get_controller_metadata()` |
| Cameras, and which arm moves each | `station.get_controller_metadata()["camera_mounts"]`; `None` for a camera that stands still, or the name of another part that carries it |
| Parts that no function moves | `get_task_context().metadata["held_parts"]` (name: kind), if there are any |
| Grippers | `station.get_controller_metadata()`: `controllable_gripper_arms`, `gripper_max_opening_m`, `gripper_max_force_n`, `fingertip_beyond_hand_frame_m` |
| Control rate | `control_frequency_hz`, `control_period_s` |
| Words for the objects | `get_task_context().metadata["objects"]` |

- **Parts.** The functions move arms and the parallel jaws on them. Any other part, such as a mobile
  base, a lift, a head or a hand with fingers, stays as it was when the episode began. The task
  context names these parts. On an arm without parallel jaws the gripper functions answer with the
  error `unsupported`; the arm itself moves as usual.
- **Arms.** Any number of arms. `primary` and `secondary`, the defaults of the
  shared tools, are the first and the second arm. `step()`, `set_grippers()` and synchronized
  motions need the arms' own names, and so do the mappings of the robot state: where a skill reads
  `end_effector_poses["primary"]`, write the name of the arm.
- **Frames.** Every pose is in the frame `station`, which is `get_robot_state().base_frame`. The
  end-effector frame has its origin between the finger pads, +z towards the fingertips and x along
  the direction in which the jaws open. For a hand with fingers it is the hand's own grasp frame,
  +z away from the wrist. An arm that carries neither has no end-effector pose and moves by joints
  only. The bases of the arms are measured, and planners always get the newest measurement.
- **Hand-built commands** need the robot's name:
  `ArmCommand("joint_position", joints, embodiment=get_robot_state().embodiment)`, and the same for
  `Trajectory` and `SynchronizedTrajectory`.
- **Gripper.** 0 to 1 is the opening as a share of the largest one, and the jaws hold any opening.
  Exactly 0 closes with the largest force the gripper has.
- **`max_steps` of a motion** is the longest that it may take, in control ticks. A tick lasts
  `control_period_s`. The default of `move_to_pose()` and `move_to_joints()` is 120 ticks, and the
  skills pass 200 to 300. That was chosen for 20 ticks per second, where 120 are 6 s. With 50 ticks
  per second they are 2.4 s, and many motions need more: `move_to_pose()` then returns `ok=False`,
  "planned trajectory exceeds max_steps", and the arm has not moved, while `move_to_joints()` stops
  on the way with "did not converge". So pass the time that you allow,
  `max_steps=round(6.0 / control_period_s)`, as programs for BEHAVIOR-1K do too.
  The station keeps the arms within their speed and acceleration limits.
- **Speed of cuRobo plans.** They keep the timing that cuRobo gives them within the limits of the
  robot. The other benchmarks stretch them to 40% of that speed.
  `MotionStrategy(time_dilation_factor=...)`, above 0 and up to 1, slows down a single motion.
- **Time.** With the setting `clock: paused` the scene waits while a program computes; with
  `clock: running` it does not.
- **Arms that move independently at once.** `move_synchronized()` moves arms in step. For two
  motions of different length or start, plan each with `plan_motion(..., arm=...)` and send both
  trajectories tick by tick with `step(RobotAction({...}))`, each arm at its own waypoint. An arm
  that an action does not name keeps its last command. Nothing checks the two plans against each
  other: a plan takes the other arm as standing where it was when the plan was made.

**Perception.** With camera images only, segmentation is SAM3, as for every benchmark. If the
settings of the run let policies see the true state, `segment_text()` and `segment_points()` return
exact masks from the station instead: same types, score 1, largest first, not limited to five, and
labelled with the name of the object. Two more functions then give the state itself, and a run may have
no images at all: [Station with the exact state](station-state.md). `run.json` says `"segmentation": "exact"`, overlays are named
`exact-*.png`, and port 8114 is not needed. Depth, geometry, grasps and motion stay the same.

**What counts.** A task has many parts. An episode has a success, the share of them that succeeded
(`cumulative_reward` in `outcome.json`), a throughput and a number of damaged objects;
`evaluation/station.json` has all counts, and each rate if the throughput is the mean of several.

- **A task is never solved.** There is no success rate or throughput that is good enough, so the
  thresholds for pass rates in the skills do not apply. Every task counts as below them: it is
  a task for the evolutionary search and for the rerun sweep, and the search runs all its rounds.
- `task_success` is true if every part that was tried succeeded. It says nothing about speed, so
  do not choose programs by it.
- **The better of two programs.** Below 99% success it is the one with the higher success rate, over
  the parts of all episodes together and in whole percent rounded down. If that is the same, or if
  both reach 99%, it is the one with the higher throughput. Damaged objects have failed already, so
  damage has no rule of its own; it is only reported. `evosearch_eval.py` ranks like this, and
  `.venv-station/bin/python -m cap_harness.station.score <sweep> <sweep> ...` does it for any
  folders with runs.

If the station keeps the result to itself, as when a finished program is scored, `task_success` is
`null`.

Limits: at least one arm, and a camera with colour and depth or the exact state, no functions for bases, lifts or
hands with fingers, one position command for each joint of an arm, and all arms of a station in one
planner model. Points further than 1.6 m from every arm base are not sent to the planners.

## Validation

```bash
pytest tests/test_station.py                                  # with fake robots
STATION_SOCKET=<socket> pytest tests/test_station.py -k real  # with a running station
```

`cap-harness doctor` and `cap-harness validate` do not cover this benchmark.

## Recorded run

A run has the files of every other benchmark ([Recorded CaP runs](run-artifacts.md)), with these
differences:

- `station/`: what the station itself recorded, as far as the settings of the run show it.
- `evaluation/station.json`: the result of the episode as the station reports it.
- `media/videos/`: 25 frames a second, at every control rate of 25 Hz or more.
- `media/keyframes/`: a program that calls `step()` in a loop gets one pair of keyframes for each
  second of the episode instead of one for each call. All other calls have theirs. Every `step()` is
  still a call in `trace/`, so prefer a trajectory or a motion function where one will do.
- `episode/reset.json` contains the description of the task from the server.

If a program ends with an error, the station records the error. Whether the scene then goes on is the
same as for a program that ends without one, see "Setup" above.
