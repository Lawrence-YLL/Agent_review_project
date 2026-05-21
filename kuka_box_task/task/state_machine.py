"""Finite-state machine for the dual-arm box task."""

from __future__ import annotations

import logging
from enum import Enum, auto
from typing import Callable, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


class TaskState(Enum):
    IDLE = auto()
    MOVING_ARM1_TO_LID = auto()
    GRASPING_LID = auto()
    MOVING_LID_TO_TEMP = auto()
    RELEASING_LID = auto()
    MOVING_ARM2_TO_BLOCK = auto()
    GRASPING_BLOCK = auto()
    PLACING_BLOCK = auto()
    RELEASING_BLOCK = auto()
    MOVING_ARM1_TO_TEMP_LID = auto()
    GRASPING_LID_AGAIN = auto()
    CLOSING_LID = auto()
    HOMING = auto()
    DONE = auto()
    ERROR = auto()

    def label(self) -> str:
        labels = {
            TaskState.MOVING_ARM1_TO_LID: "Opening Lid",
            TaskState.GRASPING_LID: "Opening Lid",
            TaskState.MOVING_LID_TO_TEMP: "Opening Lid",
            TaskState.RELEASING_LID: "Opening Lid",
            TaskState.MOVING_ARM2_TO_BLOCK: "Picking Object",
            TaskState.GRASPING_BLOCK: "Picking Object",
            TaskState.PLACING_BLOCK: "Placing Object",
            TaskState.RELEASING_BLOCK: "Placing Object",
            TaskState.MOVING_ARM1_TO_TEMP_LID: "Closing Lid",
            TaskState.GRASPING_LID_AGAIN: "Closing Lid",
            TaskState.CLOSING_LID: "Closing Lid",
            TaskState.HOMING: "Homing",
        }
        return labels.get(self, self.name.replace("_", " ").title())


class TaskStateMachine:
    """Finite-state machine that drives the dual-arm box task."""

    def __init__(
        self,
        arm1_controller,
        arm2_controller,
        scene_objects: dict,
        safety_monitor,
        on_state_change: Optional[Callable[[TaskState], None]] = None,
        temp_lid_position: Optional[np.ndarray] = None,
        home_pose_arm1: Optional[np.ndarray] = None,
        home_pose_arm2: Optional[np.ndarray] = None,
    ) -> None:
        self._arm1 = arm1_controller
        self._arm2 = arm2_controller
        self._objects = scene_objects
        self._safety = safety_monitor
        self._on_state_change = on_state_change

        self._state: TaskState = TaskState.IDLE
        self._paused_state: Optional[TaskState] = None
        self._step_counter = 0
        self._hold_frames = 0

        self._TEMP_LID_POS = temp_lid_position if temp_lid_position is not None else np.array([0.6, 0.4, 0.85])
        self._HOME_POSE_ARM1 = home_pose_arm1 if home_pose_arm1 is not None else np.zeros(7)
        self._HOME_POSE_ARM2 = home_pose_arm2 if home_pose_arm2 is not None else np.zeros(7)

        self._handlers: Dict[TaskState, Callable[[float], None]] = {
            TaskState.IDLE: self._handle_idle,
            TaskState.MOVING_ARM1_TO_LID: self._handle_moving_arm1_to_lid,
            TaskState.GRASPING_LID: self._handle_grasping_lid,
            TaskState.MOVING_LID_TO_TEMP: self._handle_moving_lid_to_temp,
            TaskState.RELEASING_LID: self._handle_releasing_lid,
            TaskState.MOVING_ARM2_TO_BLOCK: self._handle_moving_arm2_to_block,
            TaskState.GRASPING_BLOCK: self._handle_grasping_block,
            TaskState.PLACING_BLOCK: self._handle_placing_block,
            TaskState.RELEASING_BLOCK: self._handle_releasing_block,
            TaskState.MOVING_ARM1_TO_TEMP_LID: self._handle_moving_arm1_to_temp_lid,
            TaskState.GRASPING_LID_AGAIN: self._handle_grasping_lid_again,
            TaskState.CLOSING_LID: self._handle_closing_lid,
            TaskState.HOMING: self._handle_homing,
            TaskState.DONE: self._handle_done,
            TaskState.ERROR: self._handle_error,
        }

    @property
    def state(self) -> TaskState:
        return self._state

    @property
    def paused_state(self) -> Optional[TaskState]:
        return self._paused_state

    def start(self) -> None:
        if self._state != TaskState.IDLE:
            logger.warning("start() called while not IDLE (current: %s).", self._state)
            return
        self._transition_to(TaskState.MOVING_ARM1_TO_LID)

    def reset(self) -> None:
        logger.info("TaskStateMachine reset.")
        self._paused_state = None
        self._step_counter = 0
        self._hold_frames = 0
        self._transition_to(TaskState.IDLE)

    def step(self, dt: float) -> None:
        self._step_counter += 1

        if self._safety.is_hazard_detected():
            if self._paused_state is None and self._state not in (TaskState.IDLE, TaskState.DONE, TaskState.ERROR):
                logger.warning("Safety hazard detected; pausing at state %s.", self._state)
                self._paused_state = self._state
                self._arm1.pause()
                self._arm2.pause()
                self._arm1.pause_grasp()
                self._arm2.pause_grasp()
            return

        if self._paused_state is not None:
            logger.info("Safety zone clear; resuming from state %s.", self._paused_state)
            self._arm1.resume_grasp()
            self._arm2.resume_grasp()
            self._arm1.resume()
            self._arm2.resume()
            self._paused_state = None

        handler = self._handlers.get(self._state)
        if handler is None:
            logger.error("No handler registered for state %s.", self._state)
            self._transition_to(TaskState.ERROR)
            return
        try:
            handler(dt)
        except KeyError as exc:
            logger.error("Scene object missing for state %s: %s", self._state, exc)
            self._transition_to(TaskState.ERROR)
        except Exception as exc:
            logger.exception("State handler %s failed: %s", self._state, exc)
            self._transition_to(TaskState.ERROR)

    def _handle_idle(self, dt: float) -> None:
        return

    def _handle_moving_arm1_to_lid(self, dt: float) -> None:
        lid_pos = self._objects["lid"].get_world_pose()[0]
        if self._arm1.move_to_position(lid_pos + np.array([0.0, 0.0, 0.15])):
            self._transition_to(TaskState.GRASPING_LID)

    def _handle_grasping_lid(self, dt: float) -> None:
        lid_pos = self._objects["lid"].get_world_pose()[0]
        if self._arm1.move_to_position(lid_pos):
            self._arm1.close_gripper()
            self._transition_to(TaskState.MOVING_LID_TO_TEMP)

    def _handle_moving_lid_to_temp(self, dt: float) -> None:
        if self._arm1.move_to_position(self._TEMP_LID_POS):
            self._transition_to(TaskState.RELEASING_LID)

    def _handle_releasing_lid(self, dt: float) -> None:
        self._arm1.open_gripper()
        if self._wait_frames(30):
            self._transition_to(TaskState.MOVING_ARM2_TO_BLOCK)

    def _handle_moving_arm2_to_block(self, dt: float) -> None:
        block_pos = self._objects["block"].get_world_pose()[0]
        if self._arm2.move_to_position(block_pos + np.array([0.0, 0.0, 0.15])):
            self._transition_to(TaskState.GRASPING_BLOCK)

    def _handle_grasping_block(self, dt: float) -> None:
        block_pos = self._objects["block"].get_world_pose()[0]
        if self._arm2.move_to_position(block_pos):
            self._arm2.close_gripper()
            self._transition_to(TaskState.PLACING_BLOCK)

    def _handle_placing_block(self, dt: float) -> None:
        box_pos = self._objects["box"].get_world_pose()[0]
        if self._arm2.move_to_position(box_pos + np.array([0.0, 0.0, 0.05])):
            self._transition_to(TaskState.RELEASING_BLOCK)

    def _handle_releasing_block(self, dt: float) -> None:
        self._arm2.open_gripper()
        if self._wait_frames(30):
            self._transition_to(TaskState.MOVING_ARM1_TO_TEMP_LID)

    def _handle_moving_arm1_to_temp_lid(self, dt: float) -> None:
        if self._arm1.move_to_position(self._TEMP_LID_POS + np.array([0.0, 0.0, 0.15])):
            self._transition_to(TaskState.GRASPING_LID_AGAIN)

    def _handle_grasping_lid_again(self, dt: float) -> None:
        if self._arm1.move_to_position(self._TEMP_LID_POS):
            self._arm1.close_gripper()
            self._transition_to(TaskState.CLOSING_LID)

    def _handle_closing_lid(self, dt: float) -> None:
        box_pos = self._objects["box"].get_world_pose()[0]
        if self._arm1.move_to_position(box_pos + np.array([0.0, 0.0, 0.12])):
            self._arm1.open_gripper()
            if self._wait_frames(30):
                self._transition_to(TaskState.HOMING)

    def _handle_homing(self, dt: float) -> None:
        arm1_done = self._arm1.move_to_joint_positions(self._HOME_POSE_ARM1)
        arm2_done = self._arm2.move_to_joint_positions(self._HOME_POSE_ARM2)
        if arm1_done and arm2_done:
            self._transition_to(TaskState.DONE)

    def _handle_done(self, dt: float) -> None:
        return

    def _handle_error(self, dt: float) -> None:
        return

    def _transition_to(self, new_state: TaskState) -> None:
        logger.info("State: %s -> %s", self._state.name, new_state.name)
        self._state = new_state
        self._step_counter = 0
        self._hold_frames = 0
        if self._on_state_change:
            self._on_state_change(new_state)

    def _wait_frames(self, n: int) -> bool:
        self._hold_frames += 1
        return self._hold_frames >= n
