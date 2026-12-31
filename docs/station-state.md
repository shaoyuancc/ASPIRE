# Station with the exact state

A [station](station.md) decides for each run what its programs may see. Usually that is what the
robot and its cameras measure. If `station.get_task_metadata()["observe"]` contains `state`, programs
may also see the exact state of the objects, and this page holds. Everything on it is allowed in such
a run, and it goes before every other text of this harness that says something else: the prompts and
skills are written for camera images. Without `state` nothing here applies, and the two functions
below do not exist.

`run.json` of every run says it too: `providers.exact_state`.

## What a program sees

| Call | Result |
| --- | --- |
| `station.get_state()` | A mapping: `time`, and the arrays of the station by name, such as `<kind>_position` (n x 3), `<kind>_quaternion` (n x 4: w, x, y, z), `<kind>_velocity` and `<kind>_in_use`. Which there are, the description of the task says. Single values are plain numbers. Everything is in the frame `station`, in m, rad and s |
| `station.get_object_points(name)` | A `PointCloud` on the whole surface of one object, also where no camera could see it, with points at most about 6 mm apart. It fits wherever a tool takes a point cloud: `estimate_geometry()`, `crop_point_cloud()`, `target_point_cloud` |
| `station.get_object_points()` | The same for all objects, by name. A name is the kind and the number of the object, and the number is that of its row in the arrays of the state |

- Rows that are not `in_use` hold nothing. Look at `<kind>_in_use` first.
- The state is that of the moment of the call. Read it again after every motion.
- A program has no NumPy, but arrays have their own operators and methods: `row.tolist()`,
  `points.min(axis=0)`, `a - b`, `rotation @ vector`. `Pose(position, quaternion, "station").as_matrix()`
  gives the axes of an object.

```python
state = station.get_state()
for i in range(len(state["block_position"])):
    if state["block_in_use"][i]:
        pose = Pose(state["block_position"][i], state["block_quaternion"][i], "station")
        cloud = station.get_object_points("block" + str(i))
        low, high = cloud.points.min(axis=0), cloud.points.max(axis=0)
```

## Runs without images

If `observe` contains `state` and neither `color` nor `depth`, there are no images at all:

- `get_observation().cameras` is empty, `camera_names` is `()` and `default_camera` is `None`.
- `segment_text()`, `segment_points()`, `mask_to_point_cloud()`, `localize_object()` and
  `generate_grasps()` cannot work: they raise an error or return one. In their place are the two
  functions above. Skip the steps of the skills that choose a camera or try prompts.
- **Grasps** come from the pose and the shape of the object: choose where the jaws close, and build the
  target pose from the axes of the object and the end-effector frame (+z towards the fingertips, x
  along the opening, see [Station](station.md)). `solve_ik()` tells without moving whether an arm can
  reach it.
- The services 8114 (SAM3) and 8115 (Contact-GraspNet) are not needed and may not run. In every check of
  the services, use 8116 and 8118.
- `media/` of a run stays empty. See "Finding out what went wrong".

With `state` and images, both ways work, segmentation returns exact masks, and planners use the depth
images as usual.

## Motion planning

Without images, cuRobo keeps away from the surfaces of all objects, as `station.get_object_points()`
gives them. The table and what is mounted on it are in its model already.

- **An object that the hand is to touch or holds is an obstacle too.** Pass
  `target_point_cloud=station.get_object_points(name)` to take one out. This removes every point in
  the box around that object, so also a neighbour that reaches into the box.
- For the last centimetres of a grasp or an insertion, a motion without a planner of collisions, such as
  `solve_ik()` and `move_to_joints()`, is often the only way.

## What a program may use

The rules of the prompts about where numbers come from hold with these changes:

- `station.get_state()` and `station.get_object_points()` count as public perception. A pose that is
  derived from them at run time passes the audit.
- Numbers that are the same in every scene may be constants: sizes and shapes of objects, distances
  between their features, the task's own places and limits, as the description of the task or, where
  you have it, the code of the simulation gives them.
- Numbers of one scene may not: where an object lies for a certain seed, or a branch for a seed.
- A program still reaches the station only through the public tools. The client `station_link`, its
  socket, the records and the results of episodes stay outside of it.

`Non-privileged API audit: PASS` then means that the program keeps to these rules.

## Finding out what went wrong

This is for you, the agent, and not for the program. The station records every episode, whatever the
program saw, in `station/` of the run:

| File | What |
| --- | --- |
| `station/cameras.jpg` | Six moments of the episode, from all cameras. Look at this first |
| `station/cameras/<camera>.mp4` | The whole episode from each camera. The cameras are drawn afterwards, also if the program had no images |
| `station/record.npz` | What the robot measured at every step |
| `station/events.jsonl` | With `access: records` or `simulator`: what happened, with times: parts lifted, joined, dropped, damaged |

`trace/calls/*-station-get-state/output.json` has the state that the program saw. If it reads the state
more than once a second, the full arrays are kept once a second, and the other calls name the last one
that has them (`last_kept`).

`station.get_task_metadata()["access"]` says what else you have:

- `records`, `simulator`: `station/record.npz` also has the true positions of everything at every step,
  and you can look at any moment from any side:

  ```python
  from station_link import Station
  from PIL import Image
  picture = Station().look("<run dir>/station", at=[12.0, 12.5, 13.0], view=["overview", "top"])
  Image.fromarray(picture).save("<your folder>/look.png")
  ```

  A wrong name for a view is answered with the names that exist. Look at several moments around a
  failure, from two sides, before you decide on its cause.
- `simulator`: you may also read and run the simulation itself while you develop: read its code to learn
  the exact shapes, forces and rules, start scenes in a state that you choose, and try one part of the
  task alone many times. The brief of the run says where it is. Such trials only teach you something:
  programs are compared by `cap-harness` runs on the station, as everywhere else. A program that relies
  on a fault of the simulation is not a result.

The rule of the verifier not to read the solution of another agent holds here too. The code of the
simulation and the records of its own runs are not covered by it.
