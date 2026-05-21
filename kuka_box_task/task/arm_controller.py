"""Arm motion and gripper wrapper for the dual-arm task."""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from ..compat import load_motion_generation, load_motion_policy_controller, load_prim_utils, load_rotation_utils

logger = logging.getLogger(__name__)

_POSITION_TOLERANCE = 0.015
_JOINT_TOLERANCE = 0.05


class NullGripper:
    """Fallback gripper used when no Isaac gripper is available yet."""

    def __init__(self, name: str = "null_gripper") -> None:
        self.name = name
        self.closed = False

    def open(self) -> None:
        self.closed = False
        logger.debug("%s open()", self.name)

    def close(self) -> None:
        self.closed = True
        logger.debug("%s close()", self.name)

    def pause(self) -> None:
        logger.debug("%s pause()", self.name)

    def resume(self) -> None:
        logger.debug("%s resume()", self.name)


class ArmController:
    """Manages Cartesian, joint-space, and gripper commands for one KUKA arm."""

    def __init__(
        self,
        robot: Any,
        end_effector_frame: str,
        rmpflow_config_path: str,
        robot_description_path: str,
        gripper: Any | None = None,
    ) -> None:
        self._robot = robot
        self._ee_frame = end_effector_frame
        self._paused = False
        self.gripper: Any = gripper or NullGripper(f"{robot.name}_gripper")

        motion_mod = load_motion_generation()
        controller_mod = load_motion_policy_controller()
        RmpFlow = motion_mod.RmpFlow
        ArticulationMotionPolicy = motion_mod.ArticulationMotionPolicy
        MotionPolicyController = controller_mod.MotionPolicyController

        self._rmpflow = RmpFlow(
            robot_description_path=robot_description_path,
            rmpflow_config_path=rmpflow_config_path,
            urdf_path=robot_description_path,
            end_effector_frame_name=end_effector_frame,
            maximum_substep_size=0.00334,
        )
        self._motion_policy = ArticulationMotionPolicy(
            robot_articulation=robot,
            motion_policy=self._rmpflow,
            default_physics_dt=1 / 60.0,
        )
        self._controller = MotionPolicyController(
            name=f"{robot.name}_controller",
            articulation_motion_policy=self._motion_policy,
        )

        self._target_position: Optional[np.ndarray] = None
        self._target_orientation: Optional[np.ndarray] = None
        self._target_joints: Optional[np.ndarray] = None
        self._mode: str = "idle"

    def move_to_position(self, position: np.ndarray, orientation: Optional[np.ndarray] = None) -> bool:
        """Set a Cartesian TCP target and return True once the target is reached."""
        if self._paused:
            return False

        if orientation is None:
            orientation = load_rotation_utils().euler_angles_to_quat(np.array([0.0, np.pi, 0.0]))

        if self._target_position is None or not np.allclose(position, self._target_position, atol=1e-4):
            self._target_position = position.copy()
            self._target_orientation = orientation.copy()
            self._target_joints = None
            self._mode = "cartesian"
            self._rmpflow.set_end_effector_target(position, orientation)

        return self._is_at_position(position)

    def move_to_joint_positions(self, joint_positions: np.ndarray) -> bool:
        """Command all joints to target angles and return True once reached."""
        if self._paused:
            return False

        if self._target_joints is None or not np.allclose(joint_positions, self._target_joints, atol=1e-4):
            self._target_joints = joint_positions.copy()
            self._target_position = None
            self._target_orientation = None
            self._mode = "joint"

        current = self._robot.get_joint_positions()
        if current is None:
            return False
        return bool(np.all(np.abs(current - joint_positions) < _JOINT_TOLERANCE))

    def step(self, dt: float) -> None:
        """Apply the currently active motion command."""
        if self._paused:
            return
        if self._mode == "cartesian" and self._target_position is not None:
            action = self._controller.forward(
                target_end_effector_position=self._target_position,
                target_end_effector_orientation=self._target_orientation,
            )
            self._robot.apply_action(action)
        elif self._mode == "joint" and self._target_joints is not None:
            current = self._robot.get_joint_positions()
            if current is not None:
                delta = np.clip(self._target_joints - current, -0.05, 0.05)
                self._robot.set_joint_velocities(delta * 2.0)

    def open_gripper(self) -> None:
        self._call_gripper("open")

    def close_gripper(self) -> None:
        self._call_gripper("close")

    def pause(self) -> None:
        self._paused = True
        try:
            self._robot.set_joint_velocities(np.zeros(self._robot.num_dof))
        except Exception as exc:
            logger.debug("Could not zero joint velocities during pause: %s", exc)

    def resume(self) -> None:
        self._paused = False

    def pause_grasp(self) -> None:
        self._call_gripper("pause")

    def resume_grasp(self) -> None:
        self._call_gripper("resume")

    def _call_gripper(self, method_name: str) -> None:
        method = getattr(self.gripper, method_name, None)
        if method is None:
            logger.debug("Gripper %s has no %s() method.", self.gripper, method_name)
            return
        try:
            method()
        except TypeError:
            method(action=method_name)
        except Exception as exc:
            logger.warning("Gripper %s() failed: %s", method_name, exc)

    def _is_at_position(self, target: np.ndarray) -> bool:
        ee_pos = self._get_ee_position()
        if ee_pos is None:
            return False
        return bool(np.linalg.norm(ee_pos - target) < _POSITION_TOLERANCE)

    def _get_ee_position(self) -> Optional[np.ndarray]:
        try:
            prim_utils = load_prim_utils()
            if hasattr(prim_utils, "get_prim_pose"):
                pos, _ = prim_utils.get_prim_pose(f"{self._robot.prim_path}/{self._ee_frame}")
                return np.array(pos)
            if hasattr(prim_utils, "get_world_pose"):
                pos, _ = prim_utils.get_world_pose(f"{self._robot.prim_path}/{self._ee_frame}")
                return np.array(pos)
        except Exception as exc:
            logger.debug("Could not read end-effector position: %s", exc)
        return None
