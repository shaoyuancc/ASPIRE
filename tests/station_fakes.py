"""A small stand-in for the client of a station server.

It follows the station's published conventions (frames, units, half-pixel camera
matrix, 25 images a second) with made-up robots: the joints follow their target
at limited speed, and a hand moves on a line as its first joint moves.
"""

from __future__ import annotations

import numpy as np

WIDTH, HEIGHT, FOCAL = 64, 36, 40.0
DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
OBJECTS = {"block1": np.array([0.10, 0.20, 0.0]), "block2": np.array([-0.15, 0.30, 0.0])}
SIZE = 0.05

HEAD_ROTATION = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
HEAD_POSITION = np.array([0.0, 0.25, 1.0])

GRIPPER = {"max_opening": 0.11, "max_force": 80.0, "fingertip": 0.064}


def joint(name, home=0.0, *, unit="rad", low=-3.0, high=3.0, speed=1.0):
    limits = {"low": low, "high": high, "speed": speed, "acceleration": 10.0, "home": home}
    return {"name": name, "unit": unit, **limits}


class Robot:
    """What differs between robots: its parts, cameras by name, control period."""

    def __init__(self, name, arms, *, dt=0.02, cameras=None):
        self.name, self.dt = name, dt
        self.parts, self.bases = {}, {}
        for i, (arm, (count, jaws)) in enumerate(arms.items()):
            homes, speeds = np.linspace(-0.9, 0.9, count), np.linspace(1.5, 2.3, count)
            joints = [
                joint(f"{arm}_joint{j + 1}", float(homes[j]), speed=float(speeds[j]))
                for j in range(count)
            ]
            self.parts[arm] = {"kind": "arm", "on": None, "joints": joints}
            self.bases[arm] = base(0.9 * i - 0.45 * (len(arms) - 1))
            if jaws:
                opening = joint("opening", 0.06, unit="m", low=0.0, high=jaws["max_opening"])
                self.parts[f"{arm}_jaws"] = {"kind": "jaws", "on": arm, "joints": [opening], **jaws}
        self.cameras = cameras or {"head": None, **{f"{arm}_hand_camera": arm for arm in arms}}
        self.action = [
            {"part": part, "name": item["name"], "unit": item["unit"], "mode": "position"}
            | {"low": -0.08 if about["kind"] == "jaws" else item["low"], "high": item["high"]}
            for part, about in self.parts.items()
            for item in about["joints"]
        ]

    @property
    def arms(self):
        return [name for name, part in self.parts.items() if part["kind"] == "arm"]

    def joints(self, part, key):
        return np.array([item[key] for item in self.parts[part]["joints"]])

    def jaws(self, arm):
        return next(
            (n for n, part in self.parts.items() if part["kind"] == "jaws" and part["on"] == arm),
            None,
        )


def base(x):
    """An arm at (x, 0.65) that faces -y."""
    result = np.eye(4)
    result[:3, :3] = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    result[:3, 3] = (x, 0.65, 0.0)
    return result


TWO_ARMS = Robot("two_sevens", {"left": (7, GRIPPER), "right": (7, GRIPPER)})
#: Other joint counts, another control rate, a hand that cannot squeeze, no gripper at all.
SIX_JOINTS = Robot(
    "two_sixes", {"left": (6, {**GRIPPER, "max_opening": 0.07}), "right": (6, GRIPPER)}, dt=0.01
)
ONE_ARM = Robot("one_five", {"arm": (5, GRIPPER)}, cameras={"wrist": "arm", "front": None})
NO_GRIPPER = Robot("bare", {"arm": (6, None)})
MIXED = Robot("mixed", {"big": (7, None), "small": (6, GRIPPER)}, dt=0.05)


def _mobile():
    """A base that takes speeds, a lift on it, an arm on the lift, a hand with coupled fingers."""
    robot = Robot("mobile", {"arm": (6, None)}, cameras={"palm": "hand", "mast": "lift"})
    wheels = [
        joint(name, unit=unit, low=None, high=None)
        for name, unit in (("x", "m"), ("y", "m"), ("heading", "rad"))
    ]
    fingers = [joint(f"finger{i + 1}", 0.2 * i, low=0.0) for i in range(4)]
    robot.parts = {
        "base": {"kind": "base", "on": None, "joints": wheels},
        "lift": {"kind": "lift", "on": "base", "joints": [joint("height", 0.4, unit="m")]},
        "arm": {**robot.parts["arm"], "on": "lift"},
        "hand": {"kind": "hand", "on": "arm", "joints": fingers},
    }

    def entry(part, name, unit, mode="position", bound=3.0):
        return {"part": part, "name": name, "unit": unit, "mode": mode, "low": -bound} | {
            "high": bound
        }

    robot.action = [
        *(entry("base", name, f"{unit}/s", "velocity", 0.5) for name, unit in zip("xy", "mm")),
        entry("base", "heading", "rad/s", "velocity", 0.5),
        entry("lift", "height", "m"),
        *robot.action,
        entry("hand", "finger2", "rad"),
        entry("hand", "finger4", "rad"),
    ]
    return robot


MOBILE = _mobile()


class FakeEpisode:
    def __init__(
        self, task, *, robot, seconds, observe=("color", "depth"), success=True, stuck=False
    ):
        self.robot = robot
        self.about = {
            "robot": robot.name,
            "task": task,
            "words": "Lift the block.",
            "seconds": seconds,
            "control_dt": robot.dt,
            "observe": list(observe),
            "access": "robot",
            "clock": "paused",
            "objects": ["block"],
            "action": robot.action,
            "cameras": {
                name: {"size": [WIDTH, HEIGHT], "on": part} for name, part in robot.cameras.items()
            },
            "parts": robot.parts,
        }
        self.success, self.stuck, self.result, self.done = success, stuck, None, False
        self.ticks, self.end = 0, round(seconds / robot.dt)
        self.q = {part: robot.joints(part, "home") for part in robot.parts}
        self.bases = {arm: base.copy() for arm, base in robot.bases.items()}
        self.actions, self.image_ticks, self.errors = [], [], []

    @property
    def time(self):
        return self.ticks * self.robot.dt

    def hand(self, arm):
        return np.array([self.bases[arm][0, 3] + 0.1 * self.q[arm][0], 0.2, 0.3])

    def sees(self, camera):
        """Only a camera that no arm moves looks at the table."""
        return self.robot.cameras[camera] in {None, "lift"}

    def pixels(self):
        """The station's own convention: the middle of the first pixel is (0.5, 0.5)."""
        u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
        return (u - WIDTH / 2) / FOCAL, (v - HEIGHT / 2) / FOCAL

    def head_view(self):
        """Depth of the table and of square tiles 0.1 m above it, and which tile is seen."""
        x, y = self.pixels()
        depth, which = np.ones((HEIGHT, WIDTH)), np.full((HEIGHT, WIDTH), -1)
        for i, place in enumerate(OBJECTS.values()):
            points = HEAD_POSITION + 0.9 * np.stack([x, y, np.ones_like(x)], -1) @ HEAD_ROTATION.T
            inside = np.all(np.abs(points[..., :2] - place[:2]) <= SIZE, axis=-1)
            depth[inside], which[inside] = 0.9, i
        return depth, which

    def obs(self, images):
        out = {"time": np.array(self.time), "parts": {}}
        for part, about in self.robot.parts.items():
            place = np.eye(4)
            if about["kind"] == "arm":
                place = self.bases[part]
            elif about["on"] in self.robot.arms:
                place[:3, :3], place[:3, 3] = DOWN, self.hand(about["on"])
            out["parts"][part] = {
                "joints": self.q[part].copy(),
                "speeds": np.zeros_like(self.q[part]),
                "position": place[:3, 3].copy(),
                "rotation": place[:3, :3].copy(),
            }
        if "state" in self.about["observe"]:
            out["state"] = {
                "block_position": np.array(list(OBJECTS.values())),
                "block_in_use": np.array([True, True]),
                "blocks_done": np.array(0),
            }
        if images and "color" in self.about["observe"]:
            self.image_ticks.append(self.ticks)
            matrix = [[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]]
            out["cameras"] = {
                name: {
                    "time": np.array(self.time),
                    "color": np.full((HEIGHT, WIDTH, 3), self.ticks % 256, np.uint8),
                    "depth": (
                        self.head_view()[0] if self.sees(name) else np.zeros((HEIGHT, WIDTH))
                    ).astype(np.float32),
                    "matrix": np.array(matrix, np.float32),
                    "position": HEAD_POSITION.astype(np.float32),
                    "rotation": HEAD_ROTATION.astype(np.float32),
                }
                for name in self.robot.cameras
            }
        return out

    def observe(self, images=True):
        return self.obs(images)

    def step(self, action, images=True):
        assert not self.done, "the episode is over"
        action = np.asarray(action, float)
        assert action.shape == (len(self.about["action"]),)
        self.actions.append({part: [] for part in self.robot.parts})
        for value, entry in zip(action, self.about["action"], strict=True):
            sent = self.actions[-1][entry["part"]]
            sent.append(value)
            if self.stuck:
                continue
            names = [item["name"] for item in self.robot.parts[entry["part"]]["joints"]]
            index, q = names.index(entry["name"]), self.q[entry["part"]]
            reach = self.robot.joints(entry["part"], "speed")[index] * self.robot.dt
            if entry["mode"] == "velocity":
                q[index] += value * self.robot.dt
            elif self.robot.parts[entry["part"]]["kind"] == "jaws":
                q[index] += np.clip(max(value, 0.0) - q[index], -reach, reach)
            else:
                q[index] += np.clip(value - q[index], -reach, reach)
        self.ticks += 1
        self.done = self.ticks >= self.end
        return self.obs(images), self.done

    def segment(self, camera, words):
        if "state" not in self.about["observe"]:
            raise RuntimeError("this experiment does not show the exact state")
        words = [words] if isinstance(words, str) else list(words)
        if not self.sees(camera) or not any("block" in word for word in words):
            return []
        found = []
        for i, name in enumerate(OBJECTS):
            mask = self.head_view()[1] == i
            rows, columns = np.nonzero(mask)
            box = [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1]
            found.append(
                {"name": name, "words": ["block"], "mask": mask, "box": list(map(int, box))}
            )
        return found

    def surfaces(self):
        if "state" not in self.about["observe"]:
            raise RuntimeError("this experiment does not show the exact state")
        self.surface_calls = getattr(self, "surface_calls", 0) + 1
        x, y = (a.ravel() for a in np.meshgrid(*[np.linspace(-SIZE, SIZE, 21)] * 2))
        tile = np.concatenate([np.stack([x, y, np.full(len(x), z)], 1) for z in (0.0, 0.1)])
        return [{"name": n, "words": ["block"], "points": tile + p} for n, p in OBJECTS.items()]

    def finish(self, error=None, play_out=False):
        if self.result is None:
            self.played_out = play_out
            self.errors.append(error)
            self.result, self.done = {"success": self.success, "numbers": {"blocks": 1}}, True
        return self.result


class FakeStation:
    """``Station`` of station_link, with settings that all its episodes share."""

    robot = TWO_ARMS
    settings: dict = {}
    episodes: list = []
    starts: list = []

    def tasks(self):
        return [
            {"name": name, "words": words, "seconds": seconds}
            | {"counts": False, "control_dt": self.robot.dt}
            for name, words, seconds in (
                ("lift_block", "Lift a block.", 20.0),
                ("nudge", "Do a little.", 0.2),
            )
        ]

    def start(self, task=None, seed=0, out=None, seconds=None, vary=False, code=None):
        stated = {item["name"]: item["seconds"] for item in self.tasks()}[task]
        self.starts.append({"task": task, "seed": seed, "out": out, "seconds": seconds})
        self.episodes.append(
            FakeEpisode(task, robot=self.robot, seconds=seconds or stated, **self.settings)
        )
        return self.episodes[-1]
