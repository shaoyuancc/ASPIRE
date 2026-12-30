"""Exact conversion between the station's messages and the typed contracts.

Parts. The station describes its robot as a list of parts: arms, the jaws or the
hand on an arm, and perhaps a base, a lift or a head. The public API has functions
for arms and parallel jaws. Every other part is held still.

Frames. The station and the public API agree, so poses pass through unchanged:
the hand frame has its origin between the finger pads, +z towards the fingertips
and x along the direction in which the jaws open, as Robosuite's public
end-effector frame; cameras look along +z with x right and y down.

Pixels. The station's camera matrix counts from the corner of the image, so the
middle of the first pixel is at 0.5. ``geometry.mask_to_point_cloud`` uses whole
pixel indices, so the principal point moves by half a pixel.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from cap_harness.contracts import CameraObservation, Pose, RobotState
from cap_harness.geometry import matrix_to_pose


def to_pose(rotation: object, position: object, frame: str) -> Pose:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float64)
    transform[:3, 3] = np.asarray(position, dtype=np.float64)
    return matrix_to_pose(transform, frame=frame)


class PartLayout:
    """Which parts of a robot the public API moves, and which it holds still."""

    def __init__(self, about: Mapping[str, Any]) -> None:
        self.parts: Mapping[str, Mapping[str, Any]] = about["parts"]
        self.action: Sequence[Mapping[str, Any]] = about["action"]
        self.arms = tuple(name for name, part in self.parts.items() if part["kind"] == "arm")
        if not self.arms:
            raise RuntimeError("this harness needs a robot with at least one arm")
        #: The parallel jaws on each arm, or None.
        self.jaws = {arm: self._on(arm, "jaws") for arm in self.arms}
        #: The part whose frame is the end-effector frame of each arm, or None.
        self.hands = {arm: self.jaws[arm] or self._on(arm, "hand") for arm in self.arms}
        moved = {*self.arms, *filter(None, self.jaws.values())}
        self.held = {name: part["kind"] for name, part in self.parts.items() if name not in moved}
        for name in moved:
            entries = [entry for entry in self.action if entry["part"] == name]
            if len(entries) != len(self.parts[name]["joints"]) or any(
                entry["mode"] != "position" for entry in entries
            ):
                raise RuntimeError(f"part {name!r} does not take one position for each joint")

    def _on(self, arm: str, kind: str) -> str | None:
        return next(
            (
                name
                for name, part in self.parts.items()
                if part["kind"] == kind and part["on"] == arm
            ),
            None,
        )

    def carrier(self, name: str | None) -> str | None:
        """The arm that moves this part, else the part itself. None is what stands still."""
        part = name
        while part is not None:
            if part in self.arms:
                return part
            part = self.parts[part]["on"]
        return name

    def holding_commands(self, raw: Mapping[str, Any]) -> dict[int, float]:
        """What keeps the other parts as they are at the start, by place in the action."""
        commands: dict[int, float] = {}
        for index, entry in enumerate(self.action):
            name = entry["part"]
            if name not in self.held:
                continue
            joints = [joint["name"] for joint in self.parts[name]["joints"]]
            if entry["mode"] == "velocity":
                commands[index] = 0.0
            elif "start" in entry:
                commands[index] = float(entry["start"])
            elif entry["name"] in joints:
                commands[index] = float(raw["parts"][name]["joints"][joints.index(entry["name"])])
            else:
                raise RuntimeError(
                    f"the station does not say which command {entry['name']!r} keeps the part "
                    f"{name!r} still"
                )
        return commands


def normalized_from_opening(opening: object, jaws: Mapping[str, Any]) -> float:
    """Map metres to 0..1."""
    return float(np.clip(float(opening) / float(jaws["max_opening"]), 0.0, 1.0))


def encode_action(
    layout: PartLayout,
    joint_targets: Mapping[str, np.ndarray],
    gripper_targets: Mapping[str, float],
    held: Mapping[int, float],
) -> np.ndarray:
    """One row of numbers, in the order in which the station lists them.

    A normalized gripper position of exactly 0 asks for the lowest opening the station
    takes. That is below zero where a gripper can squeeze, so a grasp closes with full
    force, as a closed Robosuite gripper does.
    """
    joints = {arm: iter(target) for arm, target in joint_targets.items()}
    openings = {jaws: gripper_targets[arm] for arm, jaws in layout.jaws.items() if jaws}
    row = []
    for index, entry in enumerate(layout.action):
        part = entry["part"]
        if index in held:
            row.append(held[index])
        elif part in joints:
            row.append(next(joints[part]))
        elif openings[part] <= 0.0:
            row.append(entry["low"])
        else:
            row.append(openings[part] * layout.parts[part]["max_opening"])
    return np.asarray(row, dtype=np.float64)


def decode_robot_state(
    raw: Mapping[str, Any], *, layout: PartLayout, frame: str, embodiment: str
) -> RobotState:
    """The arms. One without jaws reads as closed, one without any hand has no pose."""
    measured, arms = raw["parts"], layout.arms
    return RobotState(
        joint_positions={arm: measured[arm]["joints"] for arm in arms},
        joint_velocities={arm: measured[arm]["speeds"] for arm in arms},
        end_effector_poses={
            arm: to_pose(measured[hand]["rotation"], measured[hand]["position"], frame)
            for arm, hand in layout.hands.items()
            if hand
        },
        gripper_positions={
            arm: normalized_from_opening(measured[jaws]["joints"][0], layout.parts[jaws])
            if jaws
            else 0.0
            for arm, jaws in layout.jaws.items()
        },
        base_frame=frame,
        joint_names={
            arm: tuple(joint["name"] for joint in layout.parts[arm]["joints"]) for arm in arms
        },
        timestamp_s=float(raw["time"]),
        embodiment=embodiment,
    )


def decode_cameras(raw: Mapping[str, Any], *, frame: str) -> dict[str, CameraObservation]:
    cameras: dict[str, CameraObservation] = {}
    for name, image in raw["cameras"].items():
        intrinsics = np.array(image["matrix"], dtype=np.float64)
        intrinsics[:2, 2] -= 0.5
        cameras[name] = CameraObservation(
            rgb=image["color"],
            depth_m=image["depth"],
            intrinsics=intrinsics,
            frame=f"camera/{name}",
            camera_pose=to_pose(image["rotation"], image["position"], frame),
            timestamp_s=float(image["time"]),
        )
    return cameras


__all__ = [
    "PartLayout",
    "decode_cameras",
    "decode_robot_state",
    "encode_action",
    "normalized_from_opening",
    "to_pose",
]
