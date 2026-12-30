"""Typed PyRoki IK client for the provider service on port 8116."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import requests

from cap_harness.contracts import (
    JOINT_DIMENSION,
    IKResult,
    Pose,
    RobotPlanningContext,
    RobotState,
)
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.geometry import (
    invert_transform,
    matrix_to_pose,
    pose_to_matrix,
    quaternion_wxyz_to_matrix,
)

from .. import station
from ..http import HttpProviderClient, ProviderHttpError
from .wire import IK_PATH

DEFAULT_PYROKI_URL = "http://127.0.0.1:8116"
PYROKI_CONFIGURATION_DIMENSION = JOINT_DIMENSION + 1
PANDA_EEF_TO_HAND_OFFSET_M = np.array([0.0, 0.0, -0.1], dtype=np.float64)
MAX_POSITION_ERROR_M = 0.02
MAX_ORIENTATION_ERROR_RAD = 0.15


class PyRokiProvider:
    """Solve the exact requested pose, optionally seeded by current joints."""

    def __init__(
        self,
        base_url: str = DEFAULT_PYROKI_URL,
        *,
        timeout_s: float | tuple[float, float] = 15.0,
        max_retries: int = 2,
        retry_backoff_s: float = 0.1,
        session: requests.Session | None = None,
    ) -> None:
        self._http = HttpProviderClient(
            base_url,
            timeout_s=timeout_s,
            max_retries=max_retries,
            retry_backoff_s=retry_backoff_s,
            session=session,
        )

    @property
    def base_url(self) -> str:
        return self._http.base_url

    def health(self) -> bool:
        return self._http.health()

    def solve_ik(
        self,
        target_pose: Pose,
        robot_state: RobotState,
        *,
        arm: str = "primary",
        seed_joints: np.ndarray | None = None,
    ) -> IKResult:
        return self._solve(target_pose, robot_state, arm=arm, seed_joints=seed_joints)

    def solve_ik_with_context(
        self,
        target_pose: Pose,
        robot_state: RobotState,
        *,
        arm: str = "primary",
        context: RobotPlanningContext,
        seed_joints: np.ndarray | None = None,
    ) -> IKResult:
        """Same as ``solve_ik``, and also solves for the station.

        Its poses are in one frame for all arms, so the base of the arm has to be known. The
        Panda embodiments express their poses in the base of the arm and need no context.
        """
        return self._solve(
            target_pose, robot_state, arm=arm, seed_joints=seed_joints, context=context
        )

    def _solve(
        self,
        target_pose: Pose,
        robot_state: RobotState,
        *,
        arm: str,
        seed_joints: np.ndarray | None,
        context: RobotPlanningContext | None = None,
    ) -> IKResult:
        embodiment = robot_state.embodiment if isinstance(robot_state, RobotState) else "robosuite"
        if not isinstance(target_pose, Pose) or not isinstance(robot_state, RobotState):
            return self._failure(
                ErrorCode.INVALID_REQUEST,
                "target_pose and robot_state must be typed contract values",
                arm=arm,
                embodiment=embodiment,
            )
        on_station = context is not None and context.model == station.MODEL
        if not on_station and embodiment not in {"libero", "robosuite"}:
            return self._failure(
                ErrorCode.UNSUPPORTED,
                f"PyRoki does not support embodiment {robot_state.embodiment!r}",
                arm=arm,
                embodiment=robot_state.embodiment,
            )
        if target_pose.frame != robot_state.base_frame:
            return self._failure(
                ErrorCode.INVALID_REQUEST,
                "target pose frame does not match the robot base frame",
                arm=arm,
                embodiment=embodiment,
                details={
                    "target_frame": target_pose.frame,
                    "base_frame": robot_state.base_frame,
                },
            )
        if arm not in robot_state.joint_positions:
            return self._failure(
                ErrorCode.NOT_FOUND,
                f"robot state has no arm {arm!r}",
                arm=arm,
                embodiment=embodiment,
            )

        seed = robot_state.joint_positions[arm] if seed_joints is None else seed_joints
        try:
            seed = np.asarray(seed, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            return self._failure(
                ErrorCode.INVALID_REQUEST,
                "seed joints must be a finite joint vector",
                arm=arm,
                embodiment=embodiment,
                details={"error": str(exc)},
            )
        joint_dimension = len(robot_state.joint_positions[arm])
        if seed.shape != (joint_dimension,) or not bool(np.all(np.isfinite(seed))):
            return self._failure(
                ErrorCode.INVALID_REQUEST,
                f"seed joints must be {joint_dimension} finite values",
                arm=arm,
                embodiment=embodiment,
            )

        if on_station:
            base = context.base_transforms.get(arm)
            if base is None:
                return self._failure(
                    ErrorCode.NOT_FOUND,
                    f"planning context has no arm {arm!r}",
                    arm=arm,
                    embodiment=embodiment,
                )
            wire_pose = matrix_to_pose(
                invert_transform(base) @ pose_to_matrix(target_pose), frame=f"{arm}_base"
            )
            target_wxyz_xyz = np.concatenate((wire_pose.quaternion_wxyz, wire_pose.position))
            provider_seed = seed
            target_link = context.end_effector_links[arm]
        else:
            # The public pose targets LIBERO's robot0_eef frame, while the pinned
            # PyRoki service solves panda_hand. Convert only at the provider boundary.
            hand_position = target_pose.position + (
                quaternion_wxyz_to_matrix(target_pose.quaternion_wxyz) @ PANDA_EEF_TO_HAND_OFFSET_M
            )
            target_wxyz_xyz = np.concatenate((target_pose.quaternion_wxyz, hand_position))
            provider_seed = np.concatenate((seed, np.zeros(1, dtype=np.float64)))
            target_link = "panda_hand"
        payload: dict[str, object] = {
            "target_pose_wxyz_xyz": target_wxyz_xyz.tolist(),
            "prev_cfg": provider_seed.tolist(),
        }
        if on_station:
            payload.update({"model": station.MODEL, "arm": arm})
        try:
            response = self._http.post_json(IK_PATH, payload)
            provider_configuration = np.asarray(response.get("joint_positions"), dtype=np.float64)
            position_error_m = float(response.get("position_error_m"))
            orientation_error_rad = float(response.get("orientation_error_rad"))
            if provider_configuration.shape != provider_seed.shape or not bool(
                np.all(np.isfinite(provider_configuration))
            ):
                raise ValueError(
                    f"joint_positions must be a finite {len(provider_seed)}-value configuration"
                )
            if not np.isfinite(position_error_m) or not np.isfinite(orientation_error_rad):
                raise ValueError("IK residuals must be finite")
            joints = provider_configuration[:joint_dimension]
        except ProviderHttpError as exc:
            return IKResult(
                ok=False,
                arm=arm,
                error=exc.error,
                embodiment=embodiment,
            )
        except (TypeError, ValueError, KeyError) as exc:
            return self._failure(
                ErrorCode.IK_FAILED,
                "PyRoki returned an invalid IK response",
                arm=arm,
                embodiment=embodiment,
                details={"provider": "pyroki", "error": str(exc)},
            )

        if (
            position_error_m > MAX_POSITION_ERROR_M
            or orientation_error_rad > MAX_ORIENTATION_ERROR_RAD
        ):
            return self._failure(
                ErrorCode.IK_FAILED,
                "PyRoki solution exceeds the public pose residual limits",
                arm=arm,
                embodiment=embodiment,
                details={
                    "provider": "pyroki",
                    "position_error_m": position_error_m,
                    "orientation_error_rad": orientation_error_rad,
                    "max_position_error_m": MAX_POSITION_ERROR_M,
                    "max_orientation_error_rad": MAX_ORIENTATION_ERROR_RAD,
                },
            )
        return IKResult(
            ok=True,
            joint_positions=joints,
            arm=arm,
            embodiment=embodiment,
            diagnostics={
                "provider": "pyroki",
                "target_frame": target_pose.frame,
                "provider_target_link": target_link,
                "position_error_m": position_error_m,
                "orientation_error_rad": orientation_error_rad,
            },
        )

    @staticmethod
    def _failure(
        code: ErrorCode,
        message: str,
        *,
        arm: str,
        embodiment: str,
        details: Mapping[str, object] | None = None,
    ) -> IKResult:
        return IKResult(
            ok=False,
            arm=arm,
            embodiment=embodiment,
            error=ApiError(code=code, message=message, details=details or {}),
        )


PyrokiProvider = PyRokiProvider
PyRokiClient = PyRokiProvider

__all__ = ["DEFAULT_PYROKI_URL", "PyRokiClient", "PyRokiProvider", "PyrokiProvider"]
