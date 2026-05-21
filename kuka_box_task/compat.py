"""Small compatibility helpers for Isaac Sim namespace changes.

Isaac Sim 5.x documentation prefers the ``isaacsim.*`` package family, while
many examples and older installs still expose ``omni.isaac.*``.  The extension
uses these helpers so runtime code can prefer the 5.x names and gracefully fall
back when only the legacy modules are present.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Iterable


def import_first(module_names: Iterable[str]) -> ModuleType:
    """Import and return the first available module from ``module_names``."""
    errors: list[str] = []
    for module_name in module_names:
        try:
            return importlib.import_module(module_name)
        except ImportError as exc:
            errors.append(f"{module_name}: {exc}")
    joined = "\n".join(errors)
    raise ImportError(f"None of the Isaac Sim modules could be imported:\n{joined}")


def load_core_api() -> ModuleType:
    return import_first(("isaacsim.core.api", "omni.isaac.core"))


def load_core_objects() -> ModuleType:
    return import_first(("isaacsim.core.api.objects", "omni.isaac.core.objects"))


def load_core_robots() -> ModuleType:
    return import_first(("isaacsim.core.api.robots", "omni.isaac.core.robots"))


def load_nucleus_utils() -> ModuleType:
    return import_first(("isaacsim.core.utils.nucleus", "omni.isaac.core.utils.nucleus"))


def load_stage_utils() -> ModuleType:
    return import_first(("isaacsim.core.utils.stage", "omni.isaac.core.utils.stage"))


def load_rotation_utils() -> ModuleType:
    return import_first(("isaacsim.core.utils.rotations", "omni.isaac.core.utils.rotations"))


def load_prim_utils() -> ModuleType:
    return import_first(("isaacsim.core.utils.prims", "omni.isaac.core.utils.prims"))


def load_motion_generation() -> ModuleType:
    return import_first((
        "isaacsim.robot.motion.motion_generation",
        "omni.isaac.motion_generation",
    ))


def load_motion_policy_controller() -> ModuleType:
    return import_first((
        "isaacsim.robot.motion.motion_generation.motion_policy_controller",
        "omni.isaac.motion_generation.motion_policy_controller",
    ))


def load_surface_gripper_module() -> ModuleType:
    return import_first((
        "isaacsim.robot.manipulators.grippers.surface_gripper",
        "omni.isaac.manipulators.grippers.surface_gripper",
    ))
