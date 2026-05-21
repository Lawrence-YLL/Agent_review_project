from __future__ import annotations

import unittest
from unittest.mock import Mock

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - environment guard
    np = None

if np is not None:
    from kuka_box_task.task.state_machine import TaskState, TaskStateMachine


class FakeObject:
    def __init__(self, position):
        self._position = np.array(position, dtype=float)

    def get_world_pose(self):
        return self._position, np.array([1.0, 0.0, 0.0, 0.0])


class FakeArm:
    def __init__(self):
        self.closed = False
        self.paused = False
        self.pause_grasp_called = False
        self.resume_grasp_called = False

    def move_to_position(self, position, orientation=None):
        return True

    def move_to_joint_positions(self, joint_positions):
        return True

    def close_gripper(self):
        self.closed = True

    def open_gripper(self):
        self.closed = False

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def pause_grasp(self):
        self.pause_grasp_called = True

    def resume_grasp(self):
        self.resume_grasp_called = True


@unittest.skipIf(np is None, "numpy is required for task state-machine tests")
class TaskStateMachineTests(unittest.TestCase):
    def make_machine(self, safety=None):
        arm1 = FakeArm()
        arm2 = FakeArm()
        safety = safety or Mock(is_hazard_detected=Mock(return_value=False))
        objects = {
            "box": FakeObject([0.0, 0.0, 0.83]),
            "lid": FakeObject([0.0, 0.0, 0.935]),
            "block": FakeObject([0.35, 0.0, 0.83]),
        }
        machine = TaskStateMachine(arm1, arm2, objects, safety)
        return machine, arm1, arm2, safety

    def test_full_flow_reaches_done_with_immediate_motion(self):
        machine, _, _, _ = self.make_machine()
        machine.start()

        for _ in range(140):
            machine.step(1 / 60.0)
            if machine.state == TaskState.DONE:
                break

        self.assertEqual(machine.state, TaskState.DONE)

    def test_safety_hazard_pauses_and_resumes(self):
        safety = Mock()
        safety.is_hazard_detected.side_effect = [True, False]
        machine, arm1, arm2, _ = self.make_machine(safety=safety)
        machine.start()

        machine.step(1 / 60.0)
        self.assertEqual(machine.paused_state, TaskState.MOVING_ARM1_TO_LID)
        self.assertTrue(arm1.paused)
        self.assertTrue(arm2.paused)
        self.assertTrue(arm1.pause_grasp_called)

        machine.step(1 / 60.0)
        self.assertIsNone(machine.paused_state)
        self.assertFalse(arm1.paused)
        self.assertFalse(arm2.paused)
        self.assertTrue(arm1.resume_grasp_called)


if __name__ == "__main__":
    unittest.main()
