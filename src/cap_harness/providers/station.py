"""Model of a fixed station with one or more arms, shared by the provider services.

The planning model ``station`` is whatever robot the folder ``$STATION_ROBOT_DIR`` describes; no
robot is named here. Its subfolder ``services`` holds

* ``robot.json``: ``{"name", "arms": {<arm>: {"joints", "base_link", "hand_link"}}}``
* ``robot.urdf``: all arms at their bases. Its root is the frame of every pose, ``station``
* ``curobo.yml``: cuRobo's settings for that URDF, with collision spheres
* ``segmentation_spheres.yml``: a second set of spheres, for removing the robot from depth images
* ``scene.yml``: boxes that always stand around the arms, such as the table

Limits: the bases do not move, and the fingers of a gripper are part of a rigid hand.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import functools
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

MODEL = "station"
ROBOT_DIR_VARIABLE = "STATION_ROBOT_DIR"

_BASE_TOLERANCE_M = 1e-3
_BASE_TOLERANCE_RAD = 1e-3


def is_configured() -> bool:
    """Whether this service was started for a robot of a station. Without one it serves ASPIRE's."""
    return bool(os.environ.get(ROBOT_DIR_VARIABLE))


def _file(name: str) -> Path:
    folder = os.environ.get(ROBOT_DIR_VARIABLE)
    if not folder:
        raise FileNotFoundError(
            f"the model {MODEL!r} needs {ROBOT_DIR_VARIABLE}, the folder of the robot"
        )
    return Path(folder).expanduser().resolve() / "services" / name


def _yaml(name: str) -> dict:
    import yaml

    return yaml.safe_load(_file(name).read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def arms() -> dict[str, dict]:
    return json.loads(_file("robot.json").read_text(encoding="utf-8"))["arms"]


def _origin(joint: ET.Element) -> np.ndarray:
    transform = np.eye(4)
    origin = joint.find("origin")
    if origin is None:
        return transform
    roll, pitch, yaw = np.array(origin.get("rpy", "0 0 0").split(), dtype=np.float64)
    (sr, sp, sy), (cr, cp, cy) = np.sin([roll, pitch, yaw]), np.cos([roll, pitch, yaw])
    transform[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    transform[:3, 3] = np.array(origin.get("xyz", "0 0 0").split(), dtype=np.float64)
    return transform


@functools.lru_cache(maxsize=1)
def base_transforms() -> dict[str, np.ndarray]:
    """Where the model has the base of each arm. A base hangs on the root by fixed joints."""
    joints = {
        joint.find("child").get("link"): joint
        for joint in ET.parse(_file("robot.urdf")).getroot().iter("joint")
    }
    result = {}
    for arm, spec in arms().items():
        transform, link = np.eye(4), spec["base_link"]
        while link in joints:
            transform = _origin(joints[link]) @ transform
            link = joints[link].find("parent").get("link")
        result[arm] = transform
    return result


def base_mismatch(transforms: Mapping[str, object]) -> str | None:
    """Say which arm does not stand where the model has it, or None.

    The planner's model contains all arms and the table, so a request from a station that was
    calibrated differently would get plans that miss their goals and collide. It must fail
    instead of being ignored.
    """
    if set(transforms) != set(arms()):
        return f"the robot has the arms {sorted(arms())}, not {sorted(transforms)}"
    for arm, expected in base_transforms().items():
        actual = np.asarray(transforms[arm], dtype=np.float64)
        offset = float(np.linalg.norm(actual[:3, 3] - expected[:3, 3]))
        cosine = (np.trace(actual[:3, :3].T @ expected[:3, :3]) - 1.0) / 2.0
        angle = float(np.arccos(np.clip(cosine, -1.0, 1.0)))
        if not offset <= _BASE_TOLERANCE_M or not angle <= _BASE_TOLERANCE_RAD:
            return (
                f"base of arm {arm!r} is {offset:.4f} m and {angle:.4f} rad from the model; "
                "send the pose of the base in the station frame, or generate the model again"
            )
    return None


def single_arm_urdf(arm: str) -> ET.Element:
    """One arm alone, with its base as the root."""
    root = ET.parse(_file("robot.urdf")).getroot()
    children: dict[str, list[ET.Element]] = {}
    for joint in root.iter("joint"):
        children.setdefault(joint.find("parent").get("link"), []).append(joint)
    joints, links = set(), {arms()[arm]["base_link"]}
    waiting = list(links)
    while waiting:
        for joint in children.get(waiting.pop(), []):
            joints.add(joint.get("name"))
            links.add(joint.find("child").get("link"))
            waiting.append(joint.find("child").get("link"))
    for element in list(root):
        kept = {"link": links, "joint": joints}.get(element.tag, ())
        if element.get("name") not in kept:
            root.remove(element)
    return root


@functools.lru_cache(maxsize=1)
def _planning_config() -> dict[str, object]:
    config = _yaml("curobo.yml")
    config["robot_cfg"]["kinematics"]["urdf_path"] = str(_file("robot.urdf"))
    return config


def planning_config(locked: Mapping[str, float] | None = None) -> dict[str, object]:
    """CuRobo's robot configuration, with the ``locked`` joints held at the given angles.

    With the joints of the other arms locked, the planner moves one arm only, and still checks
    it against the others where they really are. Without this, a plan for one arm may also move
    the elbow of another one that has a joint to spare; nobody would execute that part, and the
    collision check would have been made for a different scene.
    """
    config = copy.deepcopy(_planning_config())
    if locked:
        kinematics = config["robot_cfg"]["kinematics"]
        kinematics["lock_joints"] = {name: float(value) for name, value in locked.items()}
        kinematics["tool_frames"] = [
            spec["hand_link"] for spec in arms().values() if not set(spec["joints"]) & set(locked)
        ]
    return config


def segmentation_config() -> dict[str, object]:
    """The same robot with spheres for removing it from depth images. It never plans."""
    spheres = _yaml("segmentation_spheres.yml")["collision_spheres"]
    config = planning_config()
    kinematics = config["robot_cfg"]["kinematics"]
    kinematics["collision_spheres"] = spheres
    kinematics["self_collision_ignore"] = {}
    kinematics["self_collision_buffer"] = dict.fromkeys(spheres, 0.0)
    return config


@functools.lru_cache(maxsize=1)
def fixtures() -> dict[str, dict[str, list[float]]]:
    """Boxes that always stand around the arms: name -> ``dims`` and ``pose`` (xyz, wxyz)."""
    return _yaml("scene.yml").get("cuboid") or {}


def drop_fixture_points(points: np.ndarray, *, margin_m: float = 0.005) -> np.ndarray:
    """Remove depth points on the fixtures, which the scene already has as exact boxes.

    Voxels around the points of the table would stand out above it by up to their own size, and
    keep the fingers from things that lie on it.
    """
    keep = np.ones(len(points), dtype=bool)
    for box in fixtures().values():
        half = np.asarray(box["dims"]) / 2.0 + margin_m
        keep &= np.any(np.abs(points - np.asarray(box["pose"][:3])) > half, axis=1)
    return points[keep]


__all__ = [
    "MODEL",
    "ROBOT_DIR_VARIABLE",
    "arms",
    "base_mismatch",
    "base_transforms",
    "drop_fixture_points",
    "fixtures",
    "is_configured",
    "planning_config",
    "segmentation_config",
    "single_arm_urdf",
]
