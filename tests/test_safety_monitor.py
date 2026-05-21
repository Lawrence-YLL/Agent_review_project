from __future__ import annotations

import unittest

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - environment guard
    np = None

if np is not None:
    from kuka_box_task.safety.safety_monitor import SafetyConfig, SafetyMonitor


@unittest.skipIf(np is None, "numpy is required for safety monitor tests")
class SafetyMonitorTests(unittest.TestCase):
    def test_point_in_aabb(self):
        monitor = SafetyMonitor(config=SafetyConfig())
        self.assertTrue(monitor._point_in_aabb(np.array([0.0, 0.0, 1.0])))
        self.assertFalse(monitor._point_in_aabb(np.array([2.0, 0.0, 1.0])))

    def test_disabled_virtual_zone_clears_hazard(self):
        monitor = SafetyMonitor(enable_virtual_zone=True)
        monitor._hazard_active = True
        monitor.set_virtual_zone_enabled(False)
        self.assertFalse(monitor.is_hazard_detected())
        self.assertFalse(monitor.enabled)


if __name__ == "__main__":
    unittest.main()
