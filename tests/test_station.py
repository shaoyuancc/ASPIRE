from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType

import numpy as np
import pytest

from cap_harness import run as run_module
from cap_harness.api import CapApi
from cap_harness.contracts import (
    ArmCommand,
    GraspSet,
    IKResult,
    Pose,
    RobotAction,
    SynchronizedTrajectory,
    Trajectory,
)
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.providers.curobo import CuRoboProvider
from cap_harness.registry import (
    STATION_PUBLIC_TOOL_NAMES,
    STATION_STATE_TOOL_NAMES,
    ToolRegistry,
)
from cap_harness.run import run_program
from cap_harness.runtime import ProgramExecutor
from cap_harness.station import ExactSegmentationProvider, StationAdapter
from cap_harness.station.registry import (
    StationRegistryError,
    StationTaskRegistry,
)
from tests.station_fakes import (
    HEIGHT,
    MIXED,
    MOBILE,
    NO_GRIPPER,
    OBJECTS,
    ONE_ARM,
    SIX_JOINTS,
    SIZE,
    TWO_ARMS,
    WIDTH,
    FakeStation,
    Robot,
)

SNAPSHOT = (
    Path(__file__).resolve().parents[1]
    / ".claude/skills/iterative-debugging/scripts/scene_snapshot.py"
)
DT = TWO_ARMS.dt
HOME = TWO_ARMS.joints("left", "home")
SPEED = TWO_ARMS.joints("left", "speed")


@pytest.fixture
def station(monkeypatch):
    """The fake client, in the place where the harness imports the real one."""
    monkeypatch.setattr(FakeStation, "robot", TWO_ARMS)
    monkeypatch.setattr(FakeStation, "settings", {})
    monkeypatch.setattr(FakeStation, "episodes", [])
    monkeypatch.setattr(FakeStation, "starts", [])
    module = ModuleType("station_link")
    module.Station = FakeStation
    monkeypatch.setitem(sys.modules, "station_link", module)
    return FakeStation


def _adapter(station, task="lift_block", robot=TWO_ARMS, **settings):
    station.robot, station.settings = robot, settings
    adapter = StationAdapter()
    adapter.reset(task, 51)
    return adapter


def _command(target, gripper=None, robot=TWO_ARMS):
    return ArmCommand("joint_position", target, gripper, embodiment=robot.name)


def test_tasks_and_horizons_are_read_from_the_server(station):
    registry = StationTaskRegistry()

    assert registry.available_tasks == ("lift_block", "nudge")
    assert registry.resolve("lift_block", 0).horizon == 1000
    assert registry.resolve("nudge:0").horizon == 10
    with pytest.raises(StationRegistryError, match="unknown station task"):
        registry.resolve("cube_lifting")
    with pytest.raises(StationRegistryError, match="task_id 0"):
        registry.resolve("lift_block", 1)


def test_missing_client_is_named(monkeypatch):
    monkeypatch.setitem(sys.modules, "station_link", None)
    with pytest.raises(StationRegistryError, match="PYTHONPATH"):
        StationTaskRegistry()


def test_state_and_frames_are_those_of_the_station(station):
    adapter = _adapter(station)
    state = adapter.get_robot_state()

    assert state.arms == ("left", "right")
    assert state.base_frame == "station"
    np.testing.assert_allclose(state.joint_positions["left"], HOME)
    assert state.gripper_positions["left"] == pytest.approx(0.06 / 0.11)
    pose = state.end_effector_poses["right"].as_matrix()
    np.testing.assert_allclose(pose[:3, 3], station.episodes[0].hand("right"))
    # +z to the fingertips, +x along the jaws, exactly as the server reports them.
    np.testing.assert_allclose(pose[:3, :3], [[0, 1, 0], [1, 0, 0], [0, 0, -1]], atol=1e-12)


def test_back_projection_finds_a_known_object(station):
    """The half pixel between the two conventions would be a constant offset here."""
    adapter = _adapter(station, observe=("state", "color", "depth"))
    api = CapApi(
        adapter,
        segmentation_provider=ExactSegmentationProvider(adapter.episode),
        default_camera="head",
    )

    found = api.segment_text("head", "block").segmentations[0]
    cloud = api.mask_to_point_cloud(found, "head", target_frame="station")

    assert found.label in OBJECTS
    camera = api.get_observation().cameras["head"]
    pixel = 0.9 / camera.intrinsics[0, 0]
    centre = np.mean(cloud.points, axis=0)
    np.testing.assert_allclose(centre[2], 0.1, atol=1e-6)
    # Each point is the exact middle of its pixel, on a grid that starts at the optical axis.
    offsets = (cloud.points[:, :2] - [0.0, 0.25]) / pixel
    np.testing.assert_allclose(offsets - np.floor(offsets), 0.5, atol=1e-4)
    assert np.all(np.abs(centre[:2] - OBJECTS[found.label][:2]) < pixel / 2 + 1e-9)


def test_actions_reach_the_server_in_its_units(station):
    adapter = _adapter(station)
    target = HOME + 0.01

    result = adapter.step(RobotAction({"right": _command(target, 0.5)}))

    assert result.ok
    sent = station.episodes[0].actions[-1]
    np.testing.assert_allclose(sent["right"], target)
    assert sent["right_jaws"] == [pytest.approx(0.055)]
    # The arm that was not named keeps what it was told before.
    np.testing.assert_allclose(sent["left"], HOME)
    assert sent["left_jaws"] == [pytest.approx(0.06)]

    adapter.step(RobotAction({"right": _command(target, 0.0)}))
    assert station.episodes[0].actions[-1]["right_jaws"][0] == pytest.approx(-0.08)
    # Once closed, the grasp is kept by later motions.
    adapter.step(RobotAction({"right": _command(target)}))
    assert station.episodes[0].actions[-1]["right_jaws"][0] == pytest.approx(-0.08)


def test_images_come_at_25_hz_and_are_fresh_when_asked_for(station):
    adapter = _adapter(station)
    episode = station.episodes[0]
    first = adapter.step(RobotAction({"left": _command(HOME)})).observation
    second = adapter.step(RobotAction({"left": _command(HOME)})).observation
    third = adapter.step(RobotAction({"left": _command(HOME)})).observation

    assert first.cameras["head"].timestamp_s == 0.0
    assert second.cameras["head"].timestamp_s == pytest.approx(2 * DT)
    assert third.cameras["head"].timestamp_s == pytest.approx(2 * DT)
    assert third.robot_state.timestamp_s == pytest.approx(3 * DT)
    assert adapter.get_observation().cameras["head"].timestamp_s == pytest.approx(3 * DT)
    assert episode.image_ticks == [0, 2, 3]
    assert episode.ticks == 3


def test_images_or_the_exact_state_are_required(station):
    with pytest.raises(RuntimeError, match="colour and depth"):
        _adapter(station, observe=())
    assert _adapter(station, observe=("state",)).get_observation().cameras == {}


def test_interpolated_plan_respects_the_speed_limits_and_settles(station):
    adapter = _adapter(station)
    api = CapApi(adapter, segmentation_provider=None, default_camera="head")
    goal = HOME + np.array([0.6, 0.2, -0.3, 0.4, 0.5, -0.3, 1.0])

    plan = api.plan_motion(goal, arm="primary")
    assert plan.ok
    assert plan.trajectory.arm == "left"
    assert plan.trajectory.dt_s == pytest.approx(DT)
    steps = np.abs(np.diff(plan.trajectory.joint_positions, axis=0))
    assert np.all(steps <= SPEED * DT + 1e-9)

    execution = api.execute_trajectory(plan.trajectory)
    assert execution.ok
    np.testing.assert_allclose(
        execution.final_observation.robot_state.joint_positions["left"], goal, atol=0.01
    )


def test_a_blocked_arm_is_given_as_much_time_as_on_robosuite(station):
    adapter = _adapter(station, stuck=True)
    state = adapter.get_robot_state()
    trajectory = Trajectory(
        joint_positions=[HOME + 0.02],
        dt_s=DT,
        joint_names=state.joint_names["left"],
        planner="test",
        collision_aware=False,
        expected_start=state,
        arm="left",
        embodiment=TWO_ARMS.name,
    )

    result = adapter.execute_trajectory(trajectory)

    assert result.error.code is ErrorCode.TIMEOUT
    assert result.steps_executed * DT == pytest.approx(120 / 20.0)


def test_synchronized_and_independent_two_arm_motion(station):
    adapter = _adapter(station)
    api = CapApi(adapter, segmentation_provider=None, default_camera="head")
    state = api.get_robot_state()
    path = {"left": HOME + np.linspace(0, 0.2, 20)[:, None], "right": np.tile(HOME, (20, 1))}
    result = api.execute_trajectory(
        SynchronizedTrajectory(
            joint_positions=path,
            dt_s=DT,
            joint_names=state.joint_names,
            planner="test",
            collision_aware=False,
            expected_start=state,
            embodiment=TWO_ARMS.name,
        )
    )
    assert result.ok

    # The published `step` moves both arms at once along plans of different length and start.
    left = api.plan_motion(HOME, arm="left").trajectory
    right = api.plan_motion(HOME - 0.8, arm="right").trajectory
    assert len(left.joint_positions) != len(right.joint_positions)
    before = station.episodes[0].ticks
    count = max(len(left.joint_positions), len(right.joint_positions))
    for tick in range(count):
        assert api.step(
            RobotAction(
                {
                    plan.arm: _command(
                        plan.joint_positions[min(tick, len(plan.joint_positions) - 1)]
                    )
                    for plan in (left, right)
                }
            )
        ).ok
    final = api.get_robot_state().joint_positions
    np.testing.assert_allclose(final["left"], HOME, atol=0.01)
    np.testing.assert_allclose(final["right"], HOME - 0.8, atol=0.01)
    assert station.episodes[0].ticks - before == count


def test_grippers_and_home(station):
    adapter = _adapter(station)
    api = CapApi(adapter, segmentation_provider=None, default_camera="head")

    assert api.close_gripper(arm="secondary").ok
    assert api.get_robot_state().gripper_positions["right"] == 0.0
    assert station.episodes[0].ticks * DT == pytest.approx(1.5)
    assert api.set_gripper(0.4, arm="left").ok
    assert api.get_robot_state().gripper_positions["left"] == pytest.approx(0.4)
    assert api.set_grippers({"left": 1.0, "right": 0.5}).ok
    assert api.move_to_joints(HOME + 0.3, arm="left").ok
    assert api.go_home().ok
    np.testing.assert_allclose(api.get_robot_state().joint_positions["left"], HOME, atol=0.01)


def test_planners_get_station_poses_and_the_real_bases(station):
    adapter = _adapter(station)
    seen = {}

    class Ik:
        def solve_ik_with_context(self, target_pose, state, *, arm, context):
            seen.update(pose=target_pose, state=state, context=context)
            return IKResult(ok=True, joint_positions=HOME, arm=arm, embodiment=state.embodiment)

    api = CapApi(
        adapter, segmentation_provider=None, ik_providers={"pyroki": Ik()}, default_camera="head"
    )
    target = Pose((0.4, 0.2, 0.1), (0, 1, 0, 0), "station")

    assert api.solve_ik(target, arm="secondary").ok
    assert seen["pose"] == target
    assert seen["context"].model == "station"
    assert dict(seen["context"].end_effector_links) == {
        "left": "left",
        "right": "right",
    }
    np.testing.assert_allclose(seen["context"].base_transforms["right"][:3, 3], (0.45, 0.65, 0))
    wrong = api.solve_ik(Pose((0, 0, 0), (1, 0, 0, 0), "camera/head"))
    assert wrong.error.code is ErrorCode.INVALID_REQUEST


@pytest.mark.parametrize("asked", [True, False])
def test_the_grasp_network_gets_the_camera_only_where_an_adapter_asks(station, monkeypatch, asked):
    monkeypatch.setattr(StationAdapter, "grasps_need_camera_pose", asked)
    adapter = _adapter(station, observe=("state", "color", "depth"))
    calls = []

    class Grasps:
        def generate_grasps(self, point_cloud, **options):
            calls.append((point_cloud, options))
            return GraspSet(ok=False, error=ApiError(ErrorCode.NO_GRASP, "none"))

    api = CapApi(
        adapter,
        segmentation_provider=ExactSegmentationProvider(adapter.episode),
        grasp_providers={"contact-graspnet": Grasps()},
        default_camera="head",
    )
    api.generate_grasps("head", api.segment_text("head", "block").segmentations[0])

    cloud, options = calls[0]
    assert cloud.frame == "station"
    assert ("camera_pose" in options) is asked
    if asked:
        assert options["camera_pose"] == api.get_observation().cameras["head"].camera_pose


def test_the_end_of_the_time_truncates(station):
    adapter = _adapter(station, task="nudge")
    for _ in range(9):
        assert not adapter.step(RobotAction({"left": _command(HOME)})).truncated
    last = adapter.step(RobotAction({"left": _command(HOME)}))

    assert last.ok
    assert last.truncated
    assert not last.terminated
    assert not adapter.step(RobotAction({"left": _command(HOME)})).ok
    assert station.episodes[0].ticks == 10


def test_exact_masks_only_with_the_exact_state(station):
    hidden = _adapter(station)
    assert not hidden.exact_perception
    camera = hidden.get_observation().cameras["head"]
    refused = ExactSegmentationProvider(hidden.episode).segment_text(camera, "block")
    assert refused.error.code is ErrorCode.PERCEPTION_FAILED

    shown = _adapter(station, observe=("state", "color", "depth"))
    assert shown.exact_perception
    provider = ExactSegmentationProvider(shown.episode)
    found = provider.segment_text(camera, "block")
    assert {item.label for item in found.segmentations} == {"block1", "block2"}
    assert found.diagnostics["provider"] == "exact"
    rows, columns = np.nonzero(found.segmentations[1].mask)
    pointed = provider.segment_points(camera, np.array([[columns[0], rows[0]]]))
    assert [item.label for item in pointed.segmentations] == [found.segmentations[1].label]
    assert provider.segment_text(camera, "teapot").error.code is ErrorCode.NO_SEGMENTATION


def test_programs_reach_only_the_public_tools(station):
    adapter = _adapter(station)
    api = CapApi(adapter, segmentation_provider=None, default_camera="head")
    tools = api.register_tools(ToolRegistry(public_extension_allowlist=STATION_PUBLIC_TOOL_NAMES))

    assert {name for name in tools.public_tools() if "." in name} == STATION_PUBLIC_TOOL_NAMES
    executor = ProgramExecutor(tools)
    ok = executor.execute_program(
        "limits = station.get_controller_metadata()\n"
        "result = (limits['control_period_s'], get_task_context().metadata['objects'])"
    )
    assert ok.ok
    assert (ok.result[0], list(ok.result[1])) == (DT, ["block"])
    for source in (
        "result = station.episode",
        "import station_link",
        "result = station.check_success()",
    ):
        assert not executor.execute_program(source).ok


ALL_TOOLS = STATION_PUBLIC_TOOL_NAMES | STATION_STATE_TOOL_NAMES


def test_the_state_is_there_only_if_the_run_shows_it(station):
    for observe in (("color", "depth"), ("state", "color", "depth"), ("state",)):
        adapter = _adapter(station, observe=observe)
        api = CapApi(adapter, segmentation_provider=None, default_camera=adapter.default_camera)
        tools = api.register_tools(ToolRegistry(public_extension_allowlist=ALL_TOOLS))
        extensions = {name for name in tools.public_tools() if "." in name}
        assert extensions == (ALL_TOOLS if "state" in observe else STATION_PUBLIC_TOOL_NAMES)
        asked = ProgramExecutor(tools).execute_program(
            "state = station.get_state()\n"
            "cloud = station.get_object_points('block2')\n"
            "result = (state['time'], state['blocks_done'], float(state['block_position'][1][0]),"
            " cloud.frame, estimate_geometry(cloud).pose.position[0],"
            " len(station.get_object_points()))"
        )
        assert asked.ok is ("state" in observe), asked.error
        if asked.ok:
            assert asked.result[:4] == (0.0, 0, OBJECTS["block2"][0], "station")
            assert asked.result[4] == pytest.approx(OBJECTS["block2"][0], abs=1e-6)
            assert asked.result[5] == len(OBJECTS)


def test_arrays_can_be_used_in_a_fresh_process():
    """NumPy loads some methods at their first call, which a program is not allowed to do."""
    code = """
import sys
from types import ModuleType
from tests.station_fakes import FakeStation
sys.modules["station_link"] = ModuleType("station_link")
sys.modules["station_link"].Station = FakeStation
from cap_harness.api import CapApi
from cap_harness.registry import STATION_STATE_TOOL_NAMES, STATION_PUBLIC_TOOL_NAMES, ToolRegistry
from cap_harness.runtime import ProgramExecutor
from cap_harness.station import StationAdapter
FakeStation.settings = {"observe": ("state",)}
adapter = StationAdapter()
adapter.reset("lift_block", 51)
api = CapApi(adapter, segmentation_provider=None, default_camera=None)
allowed = STATION_STATE_TOOL_NAMES | STATION_PUBLIC_TOOL_NAMES
tools = api.register_tools(ToolRegistry(public_extension_allowlist=allowed))
done = ProgramExecutor(tools).execute_program(
    "points = station.get_object_points('block1').points\\n"
    "result = (points.min(axis=0).tolist(), points.mean(axis=0).tolist(), str(points[0]))"
)
assert done.ok, done.error
"""
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_without_images_the_state_takes_their_place(station):
    adapter = _adapter(station, observe=("state",))
    api = CapApi(adapter, segmentation_provider=None, default_camera=adapter.default_camera)
    episode = station.episodes[0]

    assert adapter.camera_names == ()
    assert adapter.default_camera is None
    assert adapter.get_controller_metadata()["camera_mounts"] == {}
    assert episode.image_ticks == []
    with pytest.raises(ValueError, match="no camera images"):
        api.segment_text("head", "block")
    assert not api.generate_grasps("head", np.ones((HEIGHT, WIDTH), bool)).ok
    assert api.localize_object("block").error.code is ErrorCode.UNSUPPORTED

    # Planners keep away from the surfaces, except those of the thing that is to be grasped.
    points = api._planning_scene().point_cloud.points
    near = {
        name: np.sum(np.all(np.abs(points[:, :2] - place[:2]) <= SIZE + 1e-9, axis=1))
        for name, place in OBJECTS.items()
    }
    assert sum(near.values()) == len(points)
    assert min(near.values()) >= 100
    target = adapter.get_object_points("block1")
    left = api._planning_scene(target_point_cloud=target).point_cloud.points
    assert len(left) == near["block2"]
    assert episode.surface_calls == 1  # Nothing has moved
    adapter.step(RobotAction({"left": _command(HOME)}))
    adapter.get_object_points()
    assert episode.surface_calls == 2
    with pytest.raises(ValueError, match="block1, block2"):
        adapter.get_object_points("teapot")


def test_planners_use_the_depth_images_if_there_are_any(station):
    adapter = _adapter(station, observe=("state", "color", "depth"))
    api = CapApi(adapter, segmentation_provider=None, default_camera="head")

    assert adapter.planning_points() is None
    assert np.min(api._planning_scene().point_cloud.points[:, 2]) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("robot", [TWO_ARMS, SIX_JOINTS, ONE_ARM, MIXED], ids=lambda r: r.name)
def test_every_robot_is_driven_through_the_same_calls(station, robot):
    adapter = _adapter(station, robot=robot)
    api = CapApi(adapter, segmentation_provider=None, default_camera=adapter.default_camera)
    first, *others = robot.arms
    limits = adapter.get_controller_metadata()

    assert adapter.default_camera in {"head", "front"}
    assert limits["arm_names"] == tuple(robot.arms)
    assert limits["control_period_s"] == robot.dt
    assert limits["action_dimension"] == len(robot.action)
    assert limits["camera_mounts"] == robot.cameras
    assert {arm: len(names) for arm, names in api.get_robot_state().joint_names.items()} == {
        arm: len(robot.parts[arm]["joints"]) for arm in robot.arms
    }
    # Times, not ticks, stay those of Robosuite.
    assert adapter.trajectory_settle_steps * robot.dt == pytest.approx(6.0)
    assert adapter.gripper_steps * robot.dt == pytest.approx(1.5)

    for name, arm in zip(("primary", "secondary"), robot.arms, strict=False):
        goal = robot.joints(arm, "home") + 0.2
        plan = api.plan_motion(goal, arm=name)
        assert plan.ok, plan.error
        assert api.execute_trajectory(plan.trajectory).ok
        np.testing.assert_allclose(api.get_robot_state().joint_positions[arm], goal, atol=0.01)
        closed = api.close_gripper(arm=arm)
        if robot.jaws(arm):
            assert closed.ok
            assert api.get_robot_state().gripper_positions[arm] == 0.0
        else:
            assert closed.error.code is ErrorCode.UNSUPPORTED
        assert api.go_home(arm=arm).ok
    if not others:
        assert api.close_gripper(arm="secondary").error.code is ErrorCode.NOT_FOUND
    if robot is MIXED:
        # No common joint count to check a command against, so the adapter does it.
        wrong = _command(np.zeros(len(robot.parts[first]["joints"]) + 1), robot=robot)
        assert adapter.step(RobotAction({first: wrong})).error.code is ErrorCode.INVALID_REQUEST
    context = adapter.get_planning_context()
    assert (context.embodiment, context.model) == (robot.name, "station")
    assert set(context.arms) == set(robot.arms)


@pytest.mark.parametrize("observe", [("state", "color", "depth"), ("state",)], ids=len)
@pytest.mark.parametrize(
    "robot", [SIX_JOINTS, ONE_ARM, MIXED, NO_GRIPPER, MOBILE], ids=lambda r: r.name
)
def test_the_scene_snapshot_runs_on_every_robot(station, robot, observe):
    adapter = _adapter(station, robot=robot, observe=observe)
    api = CapApi(
        adapter,
        segmentation_provider=ExactSegmentationProvider(adapter.episode),
        default_camera=adapter.default_camera,
    )
    tools = api.register_tools(ToolRegistry(public_extension_allowlist=ALL_TOOLS))
    source = SNAPSHOT.read_text().replace("PROBE_PROMPTS = []", 'PROBE_PROMPTS = ["block"]')

    report = ProgramExecutor(tools).execute_program(source)

    assert report.ok, report.error
    assert report.result["probe_camera"] == adapter.default_camera
    assert set(report.result["object_points"]) == set(OBJECTS)
    assert len(report.result["state"]["block_position"]) == len(OBJECTS)
    if len(observe) > 1:
        assert report.result["prompt_probes"][0]["num_masks"] == 2
    else:
        assert not report.result["prompt_probes"]
    assert station.episodes[0].ticks > 0


def test_other_parts_are_named_and_kept_still(station):
    adapter = _adapter(station, robot=MOBILE)
    api = CapApi(adapter, segmentation_provider=None, default_camera=adapter.default_camera)
    episode = station.episodes[0]
    start = {part: episode.q[part].copy() for part in ("base", "lift", "hand")}
    home = MOBILE.joints("arm", "home")

    assert adapter.arms == ("arm",)
    # The mast moves with the lift, but no arm moves it.
    assert adapter.default_camera == "mast"
    mounts = adapter.get_controller_metadata()["camera_mounts"]
    assert mounts == {"palm": "arm", "mast": "lift"}
    context = api.get_task_context().metadata
    assert dict(context["held_parts"]) == {"base": "base", "lift": "lift", "hand": "hand"}
    assert "No function" in context["held_parts_note"]

    # A hand with fingers has a pose, but the published gripper functions are for jaws.
    pose = api.get_robot_state().end_effector_poses["arm"]
    np.testing.assert_allclose(pose.position, episode.hand("arm"))
    for refused in (
        api.close_gripper(arm="arm"),
        api.set_gripper(0.5, arm="arm"),
        api.set_grippers({"arm": 0.5}),
        api.step(RobotAction({"arm": _command(home, 0.5, robot=MOBILE)})),
    ):
        assert refused.error.code is ErrorCode.UNSUPPORTED
    assert episode.ticks == 0

    assert api.move_to_joints(home + 0.2, arm="arm", max_steps=300).ok
    np.testing.assert_allclose(episode.q["arm"], home + 0.2, atol=0.01)
    for part, joints in start.items():
        np.testing.assert_allclose(episode.q[part], joints)
    assert episode.actions[-1]["base"] == [0.0, 0.0, 0.0]


def test_held_parts_without_a_known_command_are_refused(station):
    robot = copy.deepcopy(MOBILE)
    robot.action[-1]["name"] = "synergy"
    with pytest.raises(RuntimeError, match="'synergy' keeps the part 'hand' still"):
        _adapter(station, robot=robot)
    robot.action[-1]["start"] = 0.3
    adapter = _adapter(station, robot=robot)
    assert adapter._held[len(robot.action) - 1] == 0.3


def test_planners_get_the_base_of_an_arm_as_measured_last(station):
    adapter = _adapter(station, robot=MOBILE)
    before = adapter.get_planning_context().base_transforms["arm"]
    station.episodes[0].bases["arm"][:3, 3] += (0.5, -0.2, 0.1)
    home = MOBILE.joints("arm", "home")
    assert adapter.step(RobotAction({"arm": _command(home, robot=MOBILE)})).ok

    after = adapter.get_planning_context().base_transforms["arm"]
    np.testing.assert_allclose(after[:3, 3] - before[:3, 3], (0.5, -0.2, 0.1))
    np.testing.assert_allclose(np.mean(adapter.planning_workspace(), axis=0), after[:3, 3])
    np.testing.assert_allclose(adapter.get_controller_metadata()["arm_base_poses"]["arm"], after)


def test_an_arm_without_a_hand_moves_but_has_no_pose(station):
    adapter = _adapter(station, robot=NO_GRIPPER)
    api = CapApi(
        adapter,
        segmentation_provider=None,
        ik_providers={"pyroki": object()},
        default_camera="head",
    )
    assert dict(api.get_robot_state().end_effector_poses) == {}
    assert api.close_gripper(arm="arm").error.code is ErrorCode.UNSUPPORTED
    goal = NO_GRIPPER.joints("arm", "home") + 0.2
    assert api.move_to_joints(goal, arm="arm", max_steps=300).ok
    refused = api.solve_ik(Pose((0, 0, 0), (1, 0, 0, 0), "station"), arm="arm")
    assert refused.error.code is ErrorCode.INVALID_REQUEST
    assert "carries no hand" in refused.error.message


def test_a_robot_cannot_take_a_published_name(station):
    robot = Robot("libero", {"arm": (6, None)})
    with pytest.raises(ValueError, match="already known with 7 joints"):
        _adapter(station, robot=robot)


def test_a_task_is_solved_only_if_every_try_succeeded(station):
    for share, solved in ((0.0, False), (0.97, False), (1.0, True), (True, True)):
        assert _adapter(station, success=share).check_success() is solved


PROGRAM = """
found = segment_text("head", "block")
move_to_joints([q + 0.1 for q in get_robot_state().joint_positions["left"]], arm="left")
close_gripper(arm="left")
result = {"found": found.ok, "count": len(found.segmentations)}
"""


def test_a_recorded_run_has_the_published_files(station, tmp_path):
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    station.settings = {"observe": ("state", "color", "depth")}
    program = tmp_path / "program.py"
    program.write_text(PROGRAM)

    outcome = run_program(
        benchmark="station",
        suite="lift_block",
        task_id=0,
        seed=51,
        program_path=program,
        output_root=tmp_path / "runs",
    )

    root = outcome.run_dir
    assert outcome.program_ok
    assert outcome.task_success is True
    assert root.relative_to(tmp_path / "runs").parts[:4] == (
        "station",
        "lift_block",
        "00-lift-block",
        "0051",
    )
    run = json.loads((root / "run.json").read_text())
    assert run["capture"]["max_steps"] == 1000
    assert (run["capture"]["camera_width"], run["capture"]["camera_height"]) == (64, 36)
    assert run["providers"]["segmentation"] == "exact"
    assert json.loads((root / "outcome.json").read_text())["cumulative_reward"] == 1.0
    for name in (
        "source/program.py",
        "source/program-result.json",
        "episode/reset.json",
        "episode/steps.jsonl",
        "trace/events.jsonl",
        "media/videos/head.mp4",
        "media/videos/left_hand_camera.mp4",
        "media/video-index.json",
        "logs/program.stdout",
        "manifest.json",
        "outcome.json",
    ):
        assert (root / name).is_file(), name
    assert json.loads((root / "media/video-index.json").read_text())["fps"] == 25.0
    video = next(imageio_ffmpeg.read_frames(str(root / "media/videos/head.mp4")))
    assert video["fps"] == 25.0
    assert list((root / "media/overlays").glob("exact-*.png"))
    labels = [path.name[7:] for path in sorted((root / "media/keyframes").iterdir())]
    assert labels == [
        "before-move-to-joints",
        "after-move-to-joints",
        "before-close-gripper",
        "after-close-gripper",
    ]
    result = json.loads((root / "evaluation/station.json").read_text())
    assert result == {"success": True, "numbers": {"blocks": 1}}
    assert station.starts[-1]["out"] == str(root / "station")
    assert station.starts[-1]["seconds"] is None


def test_a_recorded_run_without_images(station, tmp_path):
    station.settings = {"observe": ("state",)}
    program = tmp_path / "program.py"
    program.write_text(
        "for tick in range(120):\n"
        "    state = station.get_state()\n"
        "    q = get_robot_state()\n"
        "    step(RobotAction({'left': ArmCommand('joint_position', q.joint_positions['left'],"
        " embodiment=q.embodiment)}))\n"
        "close_gripper(arm='left')\n"
        "result = state['block_position'][0][0]\n"
    )

    outcome = run_program(
        benchmark="station",
        suite="lift_block",
        task_id=0,
        seed=51,
        program_path=program,
        output_root=tmp_path / "runs",
    )

    assert outcome.program_ok
    run = json.loads((outcome.run_dir / "run.json").read_text())
    assert run["providers"]["segmentation"] == "none"
    assert run["providers"]["exact_state"] is True
    assert run["capture"]["camera_width"] is None
    assert not list((outcome.run_dir / "media/videos").iterdir())
    assert not list((outcome.run_dir / "media/keyframes").iterdir())
    # The state is kept once a second, and the other calls name the one that has it.
    kept = [
        json.loads((call / "output.json").read_text())
        for call in sorted((outcome.run_dir / "trace/calls").glob("*station-get-state"))
    ]
    assert len(kept) == 120
    full = [i for i, output in enumerate(kept) if "block_position" in output]
    assert full == [0, 50, 100]
    assert kept[60]["last_kept"].endswith("station-get-state")


def test_curobo_plans_keep_their_full_speed_on_a_station(station, tmp_path, monkeypatch):
    pytest.importorskip("imageio_ffmpeg")
    built = []

    def provider(**kwargs):
        built.append(CuRoboProvider(**kwargs))
        return built[-1]

    monkeypatch.setattr(run_module, "CuRoboProvider", provider)
    program = tmp_path / "program.py"
    program.write_text("result = 1")
    run_program(
        benchmark="station",
        suite="lift_block",
        task_id=0,
        seed=51,
        program_path=program,
        output_root=tmp_path / "runs",
    )
    (curobo,) = built
    assert curobo._time_dilation(None) == 1.0
    assert curobo._time_dilation(0.5) == 0.5
    # The published benchmarks keep the published default
    assert CuRoboProvider()._time_dilation(None) == 0.4


def test_a_failing_program_is_reported_to_the_station(station, tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    station.settings = {"success": False}
    program = tmp_path / "program.py"
    program.write_text('raise ValueError("no block seen")')

    outcome = run_program(
        benchmark="station",
        suite="nudge",
        task_id=0,
        seed=1,
        program_path=program,
        output_root=tmp_path,
    )

    assert not outcome.program_ok
    assert outcome.termination_reason == "program_error"
    assert "no block seen" in station.episodes[-1].errors[0]


def test_working_until_the_time_is_over_is_no_failure(station, tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    station.settings = {"success": False}
    move = "move_to_joints(get_robot_state().joint_positions['left'] + 0.2, arm='left')"
    for name, source in {
        "goes_on": f"for tick in range(3):\n    {move}\n",
        "stops": f"for tick in range(3):\n    if not {move}.ok:\n        raise ValueError('late')\n",
    }.items():
        program = tmp_path / f"{name}.py"
        program.write_text(source)
        outcome = run_program(
            benchmark="station",
            suite="nudge",
            task_id=0,
            seed=1,
            program_path=program,
            output_root=tmp_path / name,
            max_steps=5,
        )
        assert outcome.program_ok
        assert outcome.termination_reason in {"step_limit", "environment_truncated"}
        assert json.loads((outcome.run_dir / "outcome.json").read_text())["error"] is None
        assert not any(station.episodes[-1].errors)


def test_stepping_keeps_one_pair_of_keyframes_a_second(station, tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    program = tmp_path / "program.py"
    program.write_text(
        "state = get_robot_state()\n"
        "for tick in range(120):\n"
        "    step(RobotAction({'left': ArmCommand('joint_position',\n"
        "        state.joint_positions['left'], embodiment=state.embodiment)}))\n"
        "close_gripper(arm='left')\n"
    )
    outcome = run_program(
        benchmark="station",
        suite="lift_block",
        task_id=0,
        seed=1,
        program_path=program,
        output_root=tmp_path / "runs",
        capture_videos=False,
    )

    assert outcome.program_ok
    kept = [
        (path.name[7:], json.loads((path / "metadata.json").read_text())["step_index"])
        for path in sorted((outcome.run_dir / "media/keyframes").iterdir())
    ]
    steps = [("before-step", 0), ("after-step", 1), ("before-step", 50), ("after-step", 51)]
    steps += [("before-step", 100), ("after-step", 101)]
    assert kept == [*steps, ("before-close-gripper", 120), ("after-close-gripper", 195)]


def test_a_result_that_the_station_keeps_to_itself_is_unknown(station, tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    station.settings = {"success": None}
    program = tmp_path / "program.py"
    program.write_text("result = get_task_context().task_name")

    outcome = run_program(
        benchmark="station",
        suite="nudge",
        task_id=0,
        seed=1,
        program_path=program,
        output_root=tmp_path,
    )

    assert outcome.program_ok
    assert outcome.task_success is None
    assert outcome.termination_reason == "program_completed"


@pytest.mark.skipif("STATION_SOCKET" not in os.environ, reason="needs a running station server")
def test_real_server_reaches_a_joint_target_and_keeps_its_frames():
    pytest.importorskip("station_link")
    adapter = StationAdapter()
    task = min(adapter.registry.enumerate_tasks(), key=lambda item: item.seconds)
    adapter.reset(task, 51)
    try:
        api = CapApi(adapter, segmentation_provider=None, default_camera=adapter.default_camera)
        before = api.get_robot_state().joint_positions
        limits = adapter.get_controller_metadata()
        for arm in adapter.arms:
            low, high = np.array(limits["joint_limits_rad"][arm]).T
            # A little towards the middle of the range, which no robot leaves.
            goal = before[arm] + np.clip((low + high) / 2 - before[arm], -0.15, 0.15)
            moved = api.move_to_joints(goal, arm=arm, max_steps=300)
            assert moved.ok, moved.error
            after = moved.final_observation.robot_state.joint_positions
            np.testing.assert_allclose(after[arm], goal, atol=0.01)
        assert set(api.get_observation().cameras) == set(adapter.camera_names)
    finally:
        adapter.close()


def test_only_sweeps_play_an_episode_to_the_end_of_its_time(station, monkeypatch):
    from cap_harness import cli

    monkeypatch.setenv("STATION_PLAY_OUT", "0")
    adapter = _adapter(station)
    adapter.check_success()
    assert adapter.episode.played_out is False
    monkeypatch.delenv("STATION_PLAY_OUT")
    monkeypatch.setattr("cap_harness.batch.parse_seed_arguments", lambda seeds: 1 / 0)
    args = cli.build_parser().parse_args(
        ["run-batch", "--benchmark", "station", "--suite", "whole", "--task-id", "0"]
        + ["--seeds", "1", "--program", "p.py"]
    )
    with pytest.raises(ZeroDivisionError):
        args.handler(args)
    adapter = _adapter(station)
    adapter.check_success()
    assert adapter.episode.played_out is True


def test_sweeps_are_sorted_by_success_and_then_by_throughput(tmp_path, monkeypatch, capsys):
    from cap_harness.station import score

    sweeps = {
        "slow": (99.2, 10, 0),
        "perfect": (100, 20, 0),
        "fast": (99.0, 20.1, 1),
        "almost": (98.9, 40, 0),
        "poor": (97.0, 40, 0),
        "same": (97.9, 30, 0),
    }
    for name, (share, speed, damaged) in sweeps.items():
        run = tmp_path / name / "51/r"
        (run / "evaluation").mkdir(parents=True)
        (run / "outcome.json").write_text(json.dumps({"program_ok": True, "task_success": False}))
        (run / "evaluation/station.json").write_text(
            json.dumps({"successes": share, "tries": 100, "throughput": speed, "damaged": damaged})
        )
    monkeypatch.setattr("sys.argv", ["score", *(str(tmp_path / name) for name in sweeps)])
    assert score.main() == 0
    lines = capsys.readouterr().out.splitlines()
    assert [Path(line.split(":")[0]).name for line in lines] == [
        *("fast", "perfect", "slow", "almost", "poor", "same")
    ]

    # Only some of the scenes
    other = tmp_path / "slow/66/r"
    shutil.copytree(tmp_path / "poor/51/r", other)
    for seeds, success in ((["51"], "99.2%"), (["66"], "97.0%")):
        monkeypatch.setattr("sys.argv", ["score", str(tmp_path / "slow"), "--seeds", *seeds])
        assert score.main() == 0
        assert success in capsys.readouterr().out

    # A scene without a result is a failure, with as many tries as the others have
    lost = tmp_path / "slow/67/r"
    lost.mkdir(parents=True)
    (lost / "run.json").write_text("{}")
    monkeypatch.setattr("sys.argv", ["score", str(tmp_path / "slow"), "--seeds", "51", "67"])
    assert score.main() == 0
    line = capsys.readouterr().out
    assert "success 49.6%, 5.00 per minute" in line
    assert "1 more without a result" in line
    assert score.combine([{}, {}])["success_rate"] == 0.0
