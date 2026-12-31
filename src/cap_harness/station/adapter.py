"""Adapter for a robot station that runs behind a socket.

Trajectory execution, settling, stale-plan checks and gripper motions are
Robosuite's, inherited unchanged. Only what touches the simulator is replaced:
each control tick is one message to the station server, which may be a simulation
or the real hardware. The server holds the arms to their speed and acceleration
limits, and nothing beyond what it measures is available here.

The robot is not named here: its parts, joints, limits and cameras come from the
server when an episode starts. It needs at least one arm, and a camera with colour and
depth or the exact state of the objects. The public API moves arms and the parallel jaws on them. Other parts, such
as a mobile base, a lift or a hand with fingers, keep their last command, and the
task context names them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import os
from types import MappingProxyType
from typing import Any

import numpy as np

from cap_harness.contracts import (
    ArmCommand,
    CameraObservation,
    ExecutionResult,
    Observation,
    PointCloud,
    Pose,
    RobotAction,
    RobotPlanningContext,
    RobotState,
    StepResult,
    TaskContext,
    register_embodiment,
)
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.robosuite.adapter import RobosuiteAdapter
from cap_harness.station.codec import (
    PartLayout,
    decode_cameras,
    decode_robot_state,
    encode_action,
    to_pose,
)
from cap_harness.station.registry import (
    StationTaskMetadata,
    StationTaskRegistry,
)

SETTLE_S, GRIPPER_S = 6.0, 1.5
"""How long an arm may settle and a jaw motion takes: Robosuite's 120 and 30 ticks at 20 Hz."""
REACH_M = 1.6
"""Points further than this from every base, along any axis, are not sent to the planners. More
than a table-top arm with its gripper reaches; a larger robot would need a larger value."""


def _load_array_methods() -> None:
    """NumPy imports the code of these methods when they are first called.

    A program may not import, so the first call would fail if it came from a program.
    """
    array = np.ones((2, 2))
    for name in ("min", "max", "sum", "mean", "any", "all", "prod", "std", "var"):
        getattr(array, name)()
    array.clip(0, 1)
    repr(array)


class _Connection:
    """The running episode in the place of a native environment."""

    def __init__(self, episode: Any, layout: PartLayout) -> None:
        self.episode = episode
        #: What Robosuite's code asks about an arm here is only whether it has jaws.
        self.robots = tuple(layout.jaws.values())

    def close(self) -> None:
        # Without a result the program never got to its end.
        if self.episode.result is None:
            self.episode.finish("the harness closed the episode before the program ended")


class StationAdapter(RobosuiteAdapter):
    """Normalize the station's messages without exposing the server to generated code."""

    #: The jaws follow an asked width and hold it.
    gripper_holds_intermediate = True

    #: Contact-GraspNet expects clouds in the frame of their camera. Published environments
    #: send them in the base frame; here the client converts them and the grasps back.
    grasps_need_camera_pose = True

    BASE_FRAME = "station"
    extension_namespace = "station"

    def __init__(
        self,
        *,
        registry: StationTaskRegistry | None = None,
        run_observer: Any | None = None,
        horizon: int | None = None,
        camera_width: int | None = None,
        camera_height: int | None = None,
    ) -> None:
        # The station fixes the size of its images. Requested sizes are accepted so
        # that every benchmark is started alike, and the true ones are recorded.
        del camera_width, camera_height
        super().__init__(
            registry=registry or StationTaskRegistry(),  # type: ignore[arg-type]
            horizon=horizon or 1,
            run_observer=run_observer,
        )
        self._stated_horizon = horizon
        self.controller = "station"
        self.about: Mapping[str, Any] = {}
        self._layout: PartLayout | None = None
        #: Commands that keep the other parts still, by place in the action.
        self._held: Mapping[int, float] = {}
        self.result: Mapping[str, Any] | None = None
        #: Why the program gave up, for the station's own record of the episode.
        self.program_error: str | None = None
        self._cameras: dict[str, CameraObservation] = {}
        self._things: Mapping[str, PointCloud] = {}
        self._things_time = -1.0
        self._image_stride = 1
        self._live = False

    @property
    def embodiment(self) -> str:
        """The robot's own name, which every command and trajectory carries."""
        return str(self.about.get("robot", "station"))

    @property
    def arms(self) -> tuple[str, ...]:
        return self._parts().arms

    def _parts(self) -> PartLayout:
        if self._layout is None:
            raise RuntimeError("reset() must be called before reading the station")
        return self._layout

    @property
    def camera_names(self) -> tuple[str, ...]:
        """Those that a program gets images of. Without images the station names its cameras too."""
        shown = {"color", "depth"} <= set(self.about["observe"])
        return tuple(self.about["cameras"]) if shown else ()

    @property
    def default_camera(self) -> str | None:
        """The first camera that stands still, else one that no arm moves, else the first.

        None in a run without images.
        """
        mounts = self._camera_mounts()
        still = [name for name, mount in mounts.items() if mount is None]
        free = [name for name, mount in mounts.items() if mount not in self.arms]
        return next(iter(still + free + list(mounts)), None)

    def _camera_mounts(self) -> dict[str, str | None]:
        carrier = self._parts().carrier
        return {name: carrier(self.about["cameras"][name]["on"]) for name in self.camera_names}

    @property
    def gripper(self) -> Mapping[str, Any] | None:
        """What a grasp planner must know of the hand: the first jaws on an arm."""
        layout = self._parts()
        return next((layout.parts[jaws] for jaws in layout.jaws.values() if jaws), None)

    @property
    def current_time_s(self) -> float:
        return float(self._raw()["time"])

    @property
    def episode(self) -> Any:
        """Runtime-only connection; never registered with generated programs."""
        return self._require_env().episode

    @property
    def exact_perception(self) -> bool:
        """Whether this run's settings let a policy see the true state of the objects."""
        return "state" in self.about.get("observe", ())

    def _raw(self) -> Mapping[str, Any]:
        if self._raw_observation is None:
            raise RuntimeError("reset() must be called before reading the station")
        return self._raw_observation

    def resolve_arm(self, arm: str) -> str:
        """The shared API's default names, as this station calls its arms."""
        return dict(zip(("primary", "secondary"), self.arms, strict=False)).get(arm, arm)

    @staticmethod
    def _arm_has_gripper(robot: Any) -> bool:
        return robot is not None

    def reset(
        self,
        task_ref: str | tuple[str, int] | StationTaskMetadata,
        seed: int,
    ) -> Observation:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        metadata = self.registry.resolve(task_ref)
        self._close_environment()
        self.horizon = self._stated_horizon or metadata.horizon
        self._set_control_period(metadata)
        root = getattr(self._run_observer, "root", None)
        episode = self.registry.station.start(  # type: ignore[attr-defined]
            metadata.task_name,
            seed,
            out=None if root is None else str(root / "station"),
            code=None if root is None else str(root / "source/program.py"),
            seconds=(
                None if self.horizon == metadata.horizon else self.horizon * self.control_period_s
            ),
        )
        self._layout = PartLayout(episode.about)
        self._env = _Connection(episode, self._layout)
        self._closed = False
        self._seed = seed
        self._metadata = metadata  # type: ignore[assignment]
        self._read_about(episode.about)
        if self.exact_perception:
            _load_array_methods()
        self.result = self.program_error = None
        self._elapsed_steps = 0
        self._last_reward = None
        self._last_terminated = self._last_truncated = False
        self._task_context = TaskContext(
            suite=metadata.suite_name,
            task_id=metadata.task_id,
            task_name=metadata.task_name,
            language=str(self.about.get("words") or metadata.language),
            family=metadata.family,
            metadata={
                "task_ref": metadata.task_ref,
                "objects": self.about.get("objects", ()),
                **self._held_parts(),
            },
        )
        self._cameras = {}
        self._things, self._things_time = {}, -1.0
        self._receive(episode.observe(images=True))
        self._held = self._layout.holding_commands(self._raw())
        state = self.get_robot_state()
        self._joint_targets = {
            arm: np.array(joints, copy=True) for arm, joints in state.joint_positions.items()
        }
        self._gripper_targets = dict(state.gripper_positions)
        observation = self.get_observation()
        if self._run_observer is not None:
            self._run_observer.on_reset(observation, dict(self.get_task_metadata()))
        return observation

    def _set_control_period(self, metadata: StationTaskMetadata) -> None:
        self.control_period_s = metadata.control_dt
        self.control_frequency = 1.0 / metadata.control_dt
        self.trajectory_settle_steps = round(SETTLE_S * self.control_frequency)
        self.gripper_steps = round(GRIPPER_S * self.control_frequency)
        self._image_stride = metadata.image_stride

    def _read_about(self, about: Mapping[str, Any]) -> None:
        self.about = about
        if not np.isclose(float(about["control_dt"]), self.control_period_s, rtol=0.0, atol=1e-9):
            raise RuntimeError(
                f"the station steps every {about['control_dt']} s, but its list of tasks says "
                f"{self.control_period_s}"
            )
        layout = self._parts()
        register_embodiment(
            self.embodiment, [len(layout.parts[arm]["joints"]) for arm in layout.arms]
        )
        # With a running clock the scene moves on while a program thinks.
        self._live = about.get("clock") == "running"

    def _held_parts(self) -> dict[str, object]:
        """The parts without a function, so that no program waits for them to move."""
        held = self._parts().held
        if not held:
            return {}
        return {
            "held_parts": dict(held),
            "held_parts_note": (
                "No function of this harness moves these parts of the robot (name: kind). "
                "They stay as they were when the episode began."
            ),
        }

    def _receive(self, raw: Mapping[str, Any]) -> None:
        """Keep the newest measurements. Images come less often than joint angles."""
        self._raw_observation = raw
        images = raw.get("cameras") or {}
        if not all("color" in image and "depth" in image for image in images.values()):
            images = {}
        if not images:
            if not self._cameras and not self.exact_perception:
                raise RuntimeError(
                    "this harness needs the station's colour and depth images or the exact "
                    "state: start the server with `color` and `depth`, or with `state`, among "
                    "the observations"
                )
            return
        if any(
            name not in self._cameras or self._cameras[name].timestamp_s != float(image["time"])
            for name, image in images.items()
        ):
            self._cameras = decode_cameras(raw, frame=self.BASE_FRAME)

    def get_robot_state(self) -> RobotState:
        if self._live and self.result is None:
            self._receive(self.episode.observe(images=False))
        return self._robot_state()

    def _robot_state(self) -> RobotState:
        return decode_robot_state(
            self._raw(),
            layout=self._parts(),
            frame=self.BASE_FRAME,
            embodiment=self.embodiment,
        )

    def _observation(self) -> Observation:
        return Observation(
            cameras=self._cameras,
            robot_state=self._robot_state(),
            task_context=self.get_task_context(),
            timestamp_s=self.current_time_s,
        )

    def get_observation(self) -> Observation:
        """Measurements of this moment; images that are older are taken again."""
        self._raw()
        old = any(image.timestamp_s != self.current_time_s for image in self._cameras.values())
        if self.result is None and (self._live or old):
            self._receive(self.episode.observe(images=True))
        return self._observation()

    @property
    def get_state(self) -> Callable[[], Mapping[str, object]] | None:
        """The function `station.get_state()`, only if the settings of the run show the state."""
        return self._read_state if self.exact_perception else None

    @property
    def get_object_points(self) -> Callable[..., PointCloud | Mapping[str, PointCloud]] | None:
        """The function `station.get_object_points()`, under the same condition."""
        return self._read_object_points if self.exact_perception else None

    def _refresh(self) -> None:
        """With a running clock, the scene has gone on since the last message."""
        if self._live and self.result is None:
            self._receive(self.episode.observe(images=False))

    def _read_state(self) -> Mapping[str, object]:
        """The exact state of the objects now: the station's own arrays, by name, and the time."""
        self._refresh()
        state: dict[str, object] = {"time": self.current_time_s}
        for name, value in self._raw().get("state", {}).items():
            array = np.array(value, copy=True)
            array.setflags(write=False)
            state[name] = array if array.ndim else array.item()
        return MappingProxyType(state)

    def _read_object_points(self, name: str | None = None) -> PointCloud | Mapping[str, PointCloud]:
        """Points on the whole surface of one object, or of all of them by name."""
        self._refresh()
        if self._live or self._things_time != self.current_time_s:
            self._things = MappingProxyType(
                {
                    thing["name"]: PointCloud(points=thing["points"], frame=self.BASE_FRAME)
                    for thing in self.episode.surfaces()
                }
            )
            self._things_time = self.current_time_s
        if name is None:
            return self._things
        if name not in self._things:
            raise ValueError(f"no object {name!r}. There are: {', '.join(self._things)}")
        return self._things[name]

    def planning_points(self) -> np.ndarray | None:
        """What planners keep away from in a run without images; None where depth shows it."""
        if self.camera_names:
            return None
        things = self._read_object_points()
        return np.concatenate([cloud.points for cloud in things.values()])  # type: ignore[union-attr]

    def native_step(self, action: RobotAction) -> StepResult:
        self._require_env()
        if action.embodiment != self.embodiment:
            raise ValueError(
                f"action embodiment {action.embodiment!r} does not match {self.embodiment!r}"
            )
        unknown_arms = set(action.arms) - set(self.arms)
        if unknown_arms:
            return StepResult(
                ok=False,
                error=ApiError(ErrorCode.NOT_FOUND, f"unknown arms: {sorted(unknown_arms)}"),
            )
        for arm, command in action.arms.items():
            expected = len(self._joints(arm))
            if len(command.target) != expected:
                return StepResult(
                    ok=False,
                    error=ApiError(
                        ErrorCode.INVALID_REQUEST,
                        f"arm {arm!r} has {expected} joints, got {len(command.target)} targets",
                    ),
                )
            # The API puts a gripper position into every plan: 0, as measured, without jaws.
            if command.gripper_position and self._parts().jaws[arm] is None:
                return StepResult(
                    ok=False,
                    error=ApiError(
                        ErrorCode.UNSUPPORTED, f"arm {arm!r} has no controllable gripper"
                    ),
                )
        if self._run_observer is not None:
            self._run_observer.before_step(action)
        # An arm that is not named keeps its last command.
        for arm, command in action.arms.items():
            self._joint_targets[arm] = np.array(command.target, copy=True)
            if command.gripper_position is not None:
                self._gripper_targets[arm] = command.gripper_position
        try:
            if self._last_terminated or self._last_truncated or self.result is not None:
                raise RuntimeError("the episode has ended")
            raw, done = self.episode.step(
                encode_action(
                    self._parts(), self._joint_targets, self._gripper_targets, self._held
                ),
                images=(self._elapsed_steps + 1) % self._image_stride == 0,
            )
            self._elapsed_steps += 1
            self._receive(raw)
            self._last_truncated = bool(done) and self._elapsed_steps >= self.horizon
            self._last_terminated = bool(done) and not self._last_truncated
            result = StepResult(
                ok=True,
                observation=self._observation(),
                terminated=self._last_terminated,
                truncated=self._last_truncated,
            )
        # Convert server and connection failures into the public typed error result.
        except Exception as exc:
            result = StepResult(
                ok=False,
                error=ApiError(
                    ErrorCode.ADAPTER_FAILED,
                    f"station step failed: {exc}",
                    details={"exception_type": type(exc).__name__},
                ),
            )
        if self._run_observer is not None:
            self._run_observer.after_step(action, result)
        return result

    def go_home(self, *, arm: str = "primary") -> ExecutionResult:
        """Move one arm to the station's own home angles, and wait until it is there."""
        arm = self.resolve_arm(arm)
        if arm not in self.arms:
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(ErrorCode.NOT_FOUND, f"unknown arm {arm!r}"),
            )
        home = np.array([joint["home"] for joint in self._joints(arm)], dtype=np.float64)
        action = RobotAction({arm: ArmCommand("joint_position", home, embodiment=self.embodiment)})
        final: Observation | None = None
        error_rad = float("inf")
        for step_index in range(2 * self.trajectory_settle_steps):
            result = self.step(action)
            if not result.ok or result.observation is None:
                return ExecutionResult(
                    ok=False,
                    steps_executed=step_index,
                    final_observation=final,
                    error=result.error,
                )
            final = result.observation
            error_rad = float(np.max(np.abs(final.robot_state.joint_positions[arm] - home)))
            terminal = result.terminated or result.truncated
            if terminal or error_rad <= 0.01:
                return ExecutionResult(
                    ok=not terminal,
                    steps_executed=step_index + 1,
                    final_observation=final,
                    terminated=result.terminated,
                    truncated=result.truncated,
                    error=(
                        self._terminal_error(result.terminated, result.truncated)
                        if terminal
                        else None
                    ),
                    final_errors={arm: error_rad},
                )
        return ExecutionResult(
            ok=False,
            steps_executed=2 * self.trajectory_settle_steps,
            final_observation=final,
            error=ApiError(ErrorCode.TIMEOUT, "the arm did not reach its home angles"),
            final_errors={arm: error_rad},
        )

    def _joints(self, arm: str) -> Any:
        return self._parts().parts[arm]["joints"]

    def _arm_bases(self) -> dict[str, np.ndarray]:
        """Where the bases of the arms are now. Something that moves may carry them."""
        if self._live and self.result is None:
            self._receive(self.episode.observe(images=False))
        measured = self._raw()["parts"]
        return {
            arm: to_pose(
                measured[arm]["rotation"], measured[arm]["position"], self.BASE_FRAME
            ).as_matrix()
            for arm in self.arms
        }

    def get_planning_context(self) -> RobotPlanningContext:
        """All arms where they stand. Planners get every pose in the station frame.

        The planners' own model of the robot belongs to the station too: it is chosen when
        their service starts, and names the hand link itself.
        """
        return RobotPlanningContext(
            embodiment=self.embodiment,
            model="station",
            joint_names={
                arm: tuple(joint["name"] for joint in self._joints(arm)) for arm in self.arms
            },
            base_transforms=self._arm_bases(),
            end_effector_links={arm: arm for arm in self.arms},
        )

    def ik_request(self, target_pose: Pose, state: RobotState, arm: str) -> tuple[Pose, RobotState]:
        """Check the frame; the planners' model is in the station frame already."""
        if arm not in state.joint_positions:
            raise ValueError(f"unknown arm {arm!r}")
        if self._parts().hands[arm] is None:
            raise ValueError(f"arm {arm!r} carries no hand, so it has no end-effector frame")
        if target_pose.frame != self.BASE_FRAME:
            raise ValueError(
                f"target pose is in frame {target_pose.frame!r}, expected {self.BASE_FRAME!r}"
            )
        return target_pose, state

    def planning_workspace(self) -> tuple[np.ndarray, np.ndarray]:
        """A box around everything the arms can reach, so that planners skip the rest of the room."""
        bases = np.array([base[:3, 3] for base in self._arm_bases().values()])
        return bases.min(axis=0) - REACH_M, bases.max(axis=0) + REACH_M

    def check_success(self) -> bool | None:
        """End the episode and return whether every part of the task that was tried succeeded.

        None if the server keeps the result to itself, as when a finished program is scored.

        The server says what succeeded, as a share of the task's parts or a yes or no. The share
        itself becomes the reward of the run. Programs are compared by ``station.score`` and not
        by this verdict, which says nothing about speed.
        """
        if self.result is None:
            play_out = os.environ.get("STATION_PLAY_OUT", "0") != "0"
            result = self.episode.finish(self.program_error, play_out=play_out)
            self.result = MappingProxyType(dict(result or {}))
            save = getattr(self._run_observer, "save_station_result", None)
            if callable(save):
                save(self.result)
        success = self.result.get("success")
        return None if success is None else float(success) >= 1.0

    def get_task_metadata(self) -> Mapping[str, object]:
        """The task as the station describes it."""
        return MappingProxyType(
            {
                **self.metadata.to_manifest_record(),
                "arms": self.arms,
                "camera_names": self.camera_names,
                "default_camera": self.default_camera,
                "objects": self.about.get("objects", ()),
                "observe": tuple(self.about.get("observe", ())),
                # What the agents get besides, during development. Programs never get it.
                "access": self.about.get("access"),
                **self._held_parts(),
            }
        )

    def get_controller_metadata(self) -> Mapping[str, object]:
        """Limits, frames and conventions of the arms, grippers and cameras."""
        layout = self._parts()
        action = layout.action
        grippers = {arm: layout.parts[jaws] for arm, jaws in layout.jaws.items() if jaws}

        def limits(key: str) -> dict[str, tuple[float, ...]]:
            return {
                arm: tuple(float(joint[key]) for joint in self._joints(arm)) for arm in self.arms
            }

        return MappingProxyType(
            {
                "action_dimension": len(action),
                # None where there is no bound, as for the position of a mobile base.
                "action_lower_bounds": tuple(entry["low"] for entry in action),
                "action_upper_bounds": tuple(entry["high"] for entry in action),
                "arm_base_poses": {
                    arm: tuple(map(tuple, base.tolist())) for arm, base in self._arm_bases().items()
                },
                "arm_names": self.arms,
                "base_frame": self.BASE_FRAME,
                # The arm that moves each camera, or another part that carries it; None for one
                # that stands still.
                "camera_mounts": self._camera_mounts(),
                "camera_names": self.camera_names,
                "control_frequency_hz": self.control_frequency,
                "control_period_s": self.control_period_s,
                "controllable_gripper_arms": tuple(grippers),
                "controller": self.controller,
                "embodiment": self.embodiment,
                "fingertip_beyond_hand_frame_m": {
                    name: gripper["fingertip"] for name, gripper in grippers.items()
                },
                "gripper_max_force_n": {
                    name: gripper["max_force"] for name, gripper in grippers.items()
                },
                "gripper_max_opening_m": {
                    name: gripper["max_opening"] for name, gripper in grippers.items()
                },
                "gripper_semantics": {
                    "normalized": "0=closed, 1=open",
                    "native": "opening in m; a normalized 0 closes with the largest force",
                },
                "home_joint_positions": limits("home"),
                "joint_acceleration_limits_rad_s2": limits("acceleration"),
                "joint_limits_rad": {
                    arm: tuple((joint["low"], joint["high"]) for joint in self._joints(arm))
                    for arm in self.arms
                },
                "joint_speed_limits_rad_s": limits("speed"),
                "supported_action_modes": ("joint_position",),
            }
        )


__all__ = ["StationAdapter"]
