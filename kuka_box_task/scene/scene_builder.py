"""
Scene construction for the KUKA dual-arm box task.

The builder keeps spatial layout, object masses, and Isaac asset paths in one
configuration object.  Imports are intentionally lazy so non-Isaac unit tests can
exercise task logic without requiring the Isaac Sim Python environment.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import numpy as np

from ..compat import load_core_objects, load_core_robots, load_nucleus_utils, load_stage_utils

logger = logging.getLogger(__name__)


@dataclass
class SceneConfig:
    """Physical and spatial parameters for the demo scene."""

    table_position: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.4]))
    table_scale: np.ndarray = field(default_factory=lambda: np.array([1.2, 0.8, 0.02]))

    box_position: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.83]))
    box_scale: np.ndarray = field(default_factory=lambda: np.array([0.20, 0.20, 0.10]))
    box_mass_kg: float = 0.5

    lid_position: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.935]))
    lid_scale: np.ndarray = field(default_factory=lambda: np.array([0.21, 0.21, 0.01]))
    lid_mass_kg: float = 0.15

    block_position: np.ndarray = field(default_factory=lambda: np.array([0.35, 0.0, 0.83]))
    block_scale: np.ndarray = field(default_factory=lambda: np.array([0.05, 0.05, 0.05]))
    block_mass_kg: float = 0.1

    arm1_position: np.ndarray = field(default_factory=lambda: np.array([-0.5, 0.0, 0.82]))
    arm2_position: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.0, 0.82]))

    temp_lid_position: np.ndarray = field(default_factory=lambda: np.array([0.6, 0.4, 0.85]))
    home_pose_arm1: np.ndarray = field(default_factory=lambda: np.zeros(7))
    home_pose_arm2: np.ndarray = field(default_factory=lambda: np.zeros(7))

    robot_usd_path: str = "/Isaac/Robots/Kuka/LBR_iiwa/lbr_iiwa.usd"
    robot_description_path: str = "/Isaac/Robots/Kuka/LBR_iiwa/lbr_iiwa.urdf"
    rmpflow_config_path: str = "/Isaac/Robots/Kuka/LBR_iiwa/rmpflow/robot_descriptor.yaml"
    end_effector_frame: str = "iiwa_link_ee"

    contact_offset: float = 0.002
    rest_offset: float = 0.0


class SceneBuilder:
    """Builds the USD stage and returns handles to robots and scene objects."""

    ARM1_PRIM = "/World/Kuka_Arm1"
    ARM2_PRIM = "/World/Kuka_Arm2"
    TABLE_PRIM = "/World/Table"
    BOX_PRIM = "/World/Box"
    LID_PRIM = "/World/Lid"
    BLOCK_PRIM = "/World/Block"
    SAFETY_ZONE_PRIM = "/World/SafetyZone"

    def __init__(self, world: Any, config: SceneConfig | None = None) -> None:
        self._world = world
        self._config = config or SceneConfig()

    @property
    def config(self) -> SceneConfig:
        return self._config

    def build(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        cfg = self._config
        objects_mod = load_core_objects()
        robots_mod = load_core_robots()
        stage_mod = load_stage_utils()
        nucleus_mod = load_nucleus_utils()

        FixedCuboid = objects_mod.FixedCuboid
        DynamicCuboid = objects_mod.DynamicCuboid
        Robot = robots_mod.Robot
        add_reference_to_stage = stage_mod.add_reference_to_stage
        get_assets_root_path = nucleus_mod.get_assets_root_path

        assets_root = get_assets_root_path()
        if not assets_root:
            raise RuntimeError(
                "Could not resolve Isaac assets root. In Isaac Sim 5.1, confirm "
                "the assets extension/Nucleus connection is available."
            )

        robot_usd = self._asset_path(assets_root, cfg.robot_usd_path)

        self._world.scene.add(
            FixedCuboid(
                prim_path=self.TABLE_PRIM,
                name="table",
                position=cfg.table_position,
                scale=cfg.table_scale,
                color=np.array([0.45, 0.35, 0.25]),
            )
        )

        box = self._world.scene.add(
            FixedCuboid(
                prim_path=self.BOX_PRIM,
                name="box",
                position=cfg.box_position,
                scale=cfg.box_scale,
                color=np.array([0.2, 0.5, 0.8]),
            )
        )
        self._set_physics_properties(self.BOX_PRIM, cfg.box_mass_kg, static_body=True)

        lid = self._world.scene.add(
            DynamicCuboid(
                prim_path=self.LID_PRIM,
                name="lid",
                position=cfg.lid_position,
                scale=cfg.lid_scale,
                color=np.array([0.2, 0.7, 0.9]),
                mass=cfg.lid_mass_kg,
            )
        )
        self._set_physics_properties(self.LID_PRIM, cfg.lid_mass_kg)

        block = self._world.scene.add(
            DynamicCuboid(
                prim_path=self.BLOCK_PRIM,
                name="block",
                position=cfg.block_position,
                scale=cfg.block_scale,
                color=np.array([0.9, 0.4, 0.1]),
                mass=cfg.block_mass_kg,
            )
        )
        self._set_physics_properties(self.BLOCK_PRIM, cfg.block_mass_kg)

        self._add_safety_zone_visual()

        add_reference_to_stage(usd_path=robot_usd, prim_path=self.ARM1_PRIM)
        add_reference_to_stage(usd_path=robot_usd, prim_path=self.ARM2_PRIM)

        arm1 = self._world.scene.add(
            Robot(prim_path=self.ARM1_PRIM, name="arm1", position=cfg.arm1_position)
        )
        arm2 = self._world.scene.add(
            Robot(prim_path=self.ARM2_PRIM, name="arm2", position=cfg.arm2_position)
        )

        logger.info("Scene built successfully with robot asset %s.", robot_usd)
        return {"arm1": arm1, "arm2": arm2}, {"box": box, "lid": lid, "block": block}

    def robot_description_path(self) -> str:
        assets_root = load_nucleus_utils().get_assets_root_path()
        if not assets_root:
            raise RuntimeError("Could not resolve Isaac assets root for robot description.")
        return self._asset_path(assets_root, self._config.robot_description_path)

    def rmpflow_config_path(self) -> str:
        assets_root = load_nucleus_utils().get_assets_root_path()
        if not assets_root:
            raise RuntimeError("Could not resolve Isaac assets root for RMPflow config.")
        return self._asset_path(assets_root, self._config.rmpflow_config_path)

    @staticmethod
    def _asset_path(assets_root: str, path: str) -> str:
        if path.startswith(("omniverse://", "http://", "https://")):
            return path
        return f"{assets_root.rstrip('/')}/{path.lstrip('/')}"

    def _add_safety_zone_visual(self) -> None:
        try:
            from pxr import Gf, UsdGeom
            import omni.usd

            stage = omni.usd.get_context().get_stage()
            cube = UsdGeom.Cube.Define(stage, self.SAFETY_ZONE_PRIM)
            cube.CreateSizeAttr(1.0)
            cube.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.2))
            cube.AddScaleOp().Set(Gf.Vec3f(1.6, 1.2, 0.8))
            cube.GetDisplayColorAttr().Set([(1.0, 0.7, 0.0)])
            cube.GetPurposeAttr().Set("guide")
        except Exception as exc:
            logger.debug("Safety zone visualization skipped: %s", exc)

    def _set_physics_properties(self, prim_path: str, mass: float, static_body: bool = False) -> None:
        try:
            import omni.usd
            from pxr import PhysxSchema, UsdPhysics
        except Exception as exc:
            logger.warning("Could not import USD/PhysX APIs for %s: %s", prim_path, exc)
            return

        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            logger.warning("Prim %s not found; skipping physics setup.", prim_path)
            return

        UsdPhysics.CollisionAPI.Apply(prim)
        try:
            mesh_api = UsdPhysics.MeshCollisionAPI.Apply(prim)
            mesh_api.GetApproximationAttr().Set("convexHull")
        except Exception:
            logger.debug("Mesh collision approximation not applicable to %s.", prim_path)

        if not static_body:
            mass_api = UsdPhysics.MassAPI.Apply(prim)
            mass_api.GetMassAttr().Set(mass)

        physx_api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        physx_api.GetContactOffsetAttr().Set(self._config.contact_offset)
        physx_api.GetRestOffsetAttr().Set(self._config.rest_offset)

        logger.debug("Physics properties applied to %s (mass=%.2f, static=%s).", prim_path, mass, static_body)
