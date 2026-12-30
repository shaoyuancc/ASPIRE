"""The provider services and clients for the robot of a station, with a made-up robot.

It has two arms with different numbers of joints on turned bases, so that nothing can count on one
kind of robot. The planners themselves need a graphics card and are not started here.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cap_harness.contracts import (
    PointCloud,
    Pose,
    RobotPlanningContext,
    RobotState,
    register_embodiment,
)
from cap_harness.errors import ErrorCode
from cap_harness.geometry import matrix_to_pose, pose_to_matrix
from cap_harness.providers import station
from cap_harness.providers.curobo import CuRoboProvider
from cap_harness.providers.graspnet import ContactGraspNetProvider
from cap_harness.providers.pyroki import PyRokiProvider

NAME = "made_up_services_robot"
ARMS = {"near": ["near_a", "near_b"], "far": ["far_a", "far_b", "far_c"]}
CUROBO_YML = """
robot_cfg:
  kinematics:
    tool_frames: [near_hand, far_hand]
    lock_joints: null
    collision_link_names: [near_1]
    self_collision_ignore: {near_1: [near_2]}
"""
SCENE_YML = "cuboid: {table: {dims: [2.0, 1.0, 0.2], pose: [0, 0, -0.1, 1, 0, 0, 0]}}\n"


def _urdf() -> str:
    parts = ['<robot name="made_up">', '<link name="station"/>']

    def joint(name: str, kind: str, parent: str, child: str, xyz: str, rpy: str = "0 0 0") -> None:
        parts.append(
            f'<link name="{child}"/><joint name="{name}" type="{kind}"><parent link="{parent}"/>'
            f'<child link="{child}"/><origin xyz="{xyz}" rpy="{rpy}"/><axis xyz="0 0 1"/></joint>'
        )

    for arm, xyz, rpy in (("near", "0.5 0 0", "0 0 1.5"), ("far", "-0.5 0.2 0.1", "0.1 0.2 0.3")):
        joint(f"{arm}_mount", "fixed", "station", f"{arm}_base", xyz, rpy)
        parent = f"{arm}_base"
        for index, name in enumerate(ARMS[arm], start=1):
            joint(name, "revolute", parent, f"{arm}_{index}", "0 0 0.2")
            parent = f"{arm}_{index}"
        joint(f"{arm}_grasp", "fixed", parent, f"{arm}_hand", "0 0 0.1")
    return "\n".join([*parts, "</robot>"])


def _forget() -> None:
    for function in (
        station.arms,
        station.base_transforms,
        station.fixtures,
        station._planning_config,
    ):
        function.cache_clear()


@pytest.fixture
def robot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    folder = tmp_path / NAME / "services"
    folder.mkdir(parents=True)
    arms = {
        arm: {"joints": joints, "base_link": f"{arm}_base", "hand_link": f"{arm}_hand"}
        for arm, joints in ARMS.items()
    }
    (folder / "robot.json").write_text(json.dumps({"name": NAME, "arms": arms}))
    (folder / "robot.urdf").write_text(_urdf())
    (folder / "curobo.yml").write_text(CUROBO_YML)
    (folder / "scene.yml").write_text(SCENE_YML)
    (folder / "segmentation_spheres.yml").write_text(
        "collision_spheres: {near_1: [{center: [0, 0, 0], radius: 0.1}]}\n"
    )
    monkeypatch.setenv(station.ROBOT_DIR_VARIABLE, str(folder.parent))
    register_embodiment(NAME, [len(joints) for joints in ARMS.values()])
    _forget()
    yield folder
    _forget()


class _Response:
    status_code = 200
    text = ""

    def __init__(self, payload: object) -> None:
        self._payload = payload

    def json(self) -> object:
        return self._payload


class _Session:
    def __init__(self, payload: object) -> None:
        self.payload = payload
        self.sent: list[dict[str, Any]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> _Response:
        self.sent.append(kwargs["json"])
        return _Response(self.payload)


def _pose(x: float, y: float, z: float, frame: str = "station") -> Pose:
    half = np.sqrt(0.5)
    return Pose(np.array([x, y, z]), np.array([half, 0.0, half, 0.0]), frame)


def _state() -> RobotState:
    return RobotState(
        joint_positions={arm: np.full(len(joints), 0.1) for arm, joints in ARMS.items()},
        joint_velocities={arm: np.zeros(len(joints)) for arm, joints in ARMS.items()},
        end_effector_poses={arm: _pose(0.0, 0.0, 0.5) for arm in ARMS},
        gripper_positions=dict.fromkeys(ARMS, 1.0),
        base_frame="station",
        joint_names=ARMS,
        embodiment=NAME,
    )


def _context() -> RobotPlanningContext:
    return RobotPlanningContext(
        embodiment=NAME,
        model=station.MODEL,
        joint_names=ARMS,
        base_transforms=station.base_transforms(),
        end_effector_links={arm: arm for arm in ARMS},
    )


def _encoded(value: np.ndarray) -> str:
    with io.BytesIO() as buffer:
        np.save(buffer, value, allow_pickle=False)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def _decoded(value: str) -> np.ndarray:
    with io.BytesIO(base64.b64decode(value)) as buffer:
        return np.load(buffer, allow_pickle=False)


def test_model_needs_the_folder_of_a_robot(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(station.ROBOT_DIR_VARIABLE, raising=False)
    _forget()
    assert not station.is_configured()
    with pytest.raises(FileNotFoundError, match=station.ROBOT_DIR_VARIABLE):
        station.arms()


def test_bases_come_from_the_urdf_and_moved_ones_are_refused(robot: Path) -> None:
    bases = station.base_transforms()
    np.testing.assert_allclose(bases["near"][:3, 3], [0.5, 0.0, 0.0])
    np.testing.assert_allclose(bases["near"][:2, 0], [np.cos(1.5), np.sin(1.5)])
    assert station.base_mismatch(bases) is None

    moved = {arm: transform.copy() for arm, transform in bases.items()}
    moved["far"][0, 3] += 0.01
    assert "'far' is 0.0100 m" in str(station.base_mismatch(moved))
    turned = {**bases, "near": np.eye(4)}
    turned["near"][:3, 3] = bases["near"][:3, 3]
    assert "1.5000 rad" in str(station.base_mismatch(turned))
    broken = {**bases, "near": np.full((4, 4), np.nan)}
    assert station.base_mismatch(broken) is not None
    assert "far" in str(station.base_mismatch({"near": bases["near"]}))


def test_one_arm_alone_starts_at_its_base(robot: Path) -> None:
    root = station.single_arm_urdf("far")
    joints = [j.get("name") for j in root.iter("joint") if j.get("type") == "revolute"]
    assert joints == ARMS["far"]
    links = {link.get("name") for link in root.iter("link")}
    assert links == {"far_base", "far_1", "far_2", "far_3", "far_hand"}


def test_other_arms_are_locked_for_a_plan_of_one_arm(robot: Path) -> None:
    kinematics = station.planning_config({"far_a": 0.1, "far_b": 0.2, "far_c": 0.3})["robot_cfg"][
        "kinematics"
    ]
    assert kinematics["lock_joints"] == {"far_a": 0.1, "far_b": 0.2, "far_c": 0.3}
    assert kinematics["tool_frames"] == ["near_hand"]
    assert kinematics["urdf_path"] == str(robot / "robot.urdf")

    everything = station.planning_config()["robot_cfg"]["kinematics"]
    assert everything["lock_joints"] is None
    assert everything["tool_frames"] == ["near_hand", "far_hand"]
    carve = station.segmentation_config()["robot_cfg"]["kinematics"]
    assert carve["self_collision_ignore"] == {}
    assert carve["collision_spheres"]["near_1"][0]["radius"] == 0.1


def test_points_on_the_table_are_left_to_its_box(robot: Path) -> None:
    points = np.array([[0.0, 0.0, 0.004], [0.0, 0.0, 0.02], [1.2, 0.0, 0.0]])
    np.testing.assert_array_equal(station.drop_fixture_points(points), points[1:])


def test_pyroki_client_asks_for_one_arm_in_the_frame_of_its_base(robot: Path) -> None:
    session = _Session(
        {
            "joint_positions": [0.2, 0.3, 0.4],
            "position_error_m": 0.0,
            "orientation_error_rad": 0.0,
        }
    )
    provider = PyRokiProvider(session=session)  # type: ignore[arg-type]
    target = _pose(0.1, 0.2, 0.3)

    result = provider.solve_ik_with_context(target, _state(), arm="far", context=_context())

    assert result.ok, result.error
    np.testing.assert_allclose(result.joint_positions, [0.2, 0.3, 0.4])
    sent = session.sent[0]
    assert (sent["model"], sent["arm"]) == (station.MODEL, "far")
    assert sent["prev_cfg"] == pytest.approx([0.1, 0.1, 0.1])
    in_base = Pose(
        np.array(sent["target_pose_wxyz_xyz"][4:]),
        np.array(sent["target_pose_wxyz_xyz"][:4]),
        "base",
    )
    np.testing.assert_allclose(
        station.base_transforms()["far"] @ pose_to_matrix(in_base),
        pose_to_matrix(target),
        atol=1e-9,
    )

    short = provider.solve_ik_with_context(
        target, _state(), arm="far", context=_context(), seed_joints=np.zeros(7)
    )
    assert not short.ok and short.error is not None
    assert short.error.code is ErrorCode.INVALID_REQUEST
    # Without the context the client cannot know the base, so it still refuses
    assert not provider.solve_ik(target, _state(), arm="far").ok


def test_curobo_client_takes_the_number_of_joints_from_the_state(robot: Path) -> None:
    session = _Session({"joint_positions": [0.2, 0.3]})
    provider = CuRoboProvider(session=session)  # type: ignore[arg-type]
    result = provider.solve_ik_with_context(
        _pose(0.1, 0.2, 0.3), _state(), arm="near", context=_context()
    )
    assert result.ok, result.error
    assert session.sent[0]["target"]["position"] == pytest.approx([0.1, 0.2, 0.3])
    assert not provider.solve_ik_with_context(
        _pose(0.1, 0.2, 0.3), _state(), arm="far", context=_context()
    ).ok


def test_curobo_service_checks_the_request_against_the_model(
    robot: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = pytest.importorskip("cap_harness.providers.curobo.service")

    def request(**changes: object) -> Any:
        fields: dict[str, Any] = {
            "base_frame": "station",
            "model": station.MODEL,
            "arm": "near",
            "target": {"type": "pose"},
            "joint_positions": {arm: [0.1] * len(joints) for arm, joints in ARMS.items()},
            "joint_names": ARMS,
            "base_transforms": {a: t.tolist() for a, t in station.base_transforms().items()},
            "end_effector_links": {arm: arm for arm in ARMS},
        }
        return service.PlanRequest(**{**fields, **changes})

    good = request()
    assert service._validate(good) == ("near", "far")
    assert service._locked_joints(good) == {"far_a": 0.1, "far_b": 0.1, "far_c": 0.1}
    assert service._hand_link(good, "near") == "near_hand"
    # A solver for each arm, and another one for all of them together
    assert len({service._robot_config(request(arm=arm)) for arm in ARMS}) == 2

    moved = {arm: np.eye(4).tolist() for arm in ARMS}
    swapped = {"near": ["near_b", "near_a"], "far": ARMS["far"]}
    too_long = {"near": [0.1] * 7, "far": [0.1] * 3}
    for changes, text in (
        ({"base_transforms": moved}, "base of arm 'near'"),
        ({"joint_names": swapped}, "joints of near"),
        ({"joint_positions": too_long}, "invalid joints for near"),
    ):
        with pytest.raises(service.HTTPException) as refused:
            service._validate(request(**changes))
        assert refused.value.status_code == 400
        assert text in str(refused.value.detail)

    monkeypatch.delenv(station.ROBOT_DIR_VARIABLE)
    with pytest.raises(service.HTTPException) as unconfigured:
        service._validate(good)
    assert unconfigured.value.status_code == 503


def test_graspnet_client_gives_grasps_of_another_gripper_in_the_frame_of_the_cloud() -> None:
    raw = np.eye(4)
    raw[:3, 3] = [0.1, -0.2, 0.3]
    session = _Session(
        {
            "grasps_base64": _encoded(raw[None]),
            "scores_base64": _encoded(np.array([0.8])),
            "contact_pts_base64": _encoded(np.array([[0.1, -0.2, 0.4]])),
        }
    )
    provider = ContactGraspNetProvider(
        session=session,  # type: ignore[arg-type]
        gripper_width_m=0.12,
        fingertip_m=0.05,
    )
    cloud = PointCloud(points=np.array([[0.0, 0.1, 0.5], [0.1, 0.0, 0.5]]), frame="station")
    camera = _pose(0.4, 0.5, 0.6)

    result = provider.generate_grasps(cloud, camera_pose=camera)

    assert result.ok, result.error
    assert session.sent[0]["gripper_width_m"] == 0.12
    seen = _decoded(session.sent[0]["pc_segment_base64"])
    T = pose_to_matrix(camera)
    np.testing.assert_allclose(seen @ T[:3, :3].T + T[:3, 3], cloud.points, atol=1e-12)
    grasp = result.grasps[0]
    assert grasp.frame == "station" and grasp.width_m == 0.12
    # The fingertips of the other gripper are where those of the Panda hand would be
    shift = np.eye(4)
    shift[2, 3] = 0.1124 - 0.05
    np.testing.assert_allclose(grasp.transform, T @ raw @ shift, atol=1e-9)
    np.testing.assert_allclose(
        grasp.metadata["contact_point"], T[:3, :3] @ [0.1, -0.2, 0.4] + T[:3, 3]
    )

    other = matrix_to_pose(np.eye(4), frame="elsewhere")
    assert not provider.generate_grasps(cloud, camera_pose=other).ok
    with pytest.raises(ValueError, match="belong together"):
        ContactGraspNetProvider(gripper_width_m=0.12)


def test_graspnet_service_scales_the_scene_for_a_wider_gripper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = pytest.importorskip("cap_harness.providers.graspnet.service")
    seen: list[np.ndarray] = []
    grasp = np.eye(4)[None]
    grasp[0, :3, 3] = [0.02, 0.0, 0.3]

    def predict(full: np.ndarray, segment: np.ndarray, request: object) -> tuple[np.ndarray, ...]:
        seen.append(full)
        return grasp, np.array([0.5]), np.array([[0.04, 0.0, 0.3 + service.TRAINED_DEPTH_M]])

    monkeypatch.setattr(service, "_predict", predict)
    request = service.PlanPointCloudsRequest(
        pc_full_base64="", pc_segment_base64="", gripper_width_m=2 * service.TRAINED_WIDTH_M
    )
    points = np.array([[0.1, 0.2, 0.8]])
    grasps, _, contacts = service._predict_for_width(points, points, request)

    np.testing.assert_allclose(seen[0], points / 2)
    np.testing.assert_allclose(contacts[0, 0], 0.08)
    # Same distance from the pose to the contact as for the published gripper
    np.testing.assert_allclose(contacts[0, 2] - grasps[0, 2, 3], service.TRAINED_DEPTH_M)
    np.testing.assert_allclose(grasps[0, :2, 3], [0.04, 0.0])
