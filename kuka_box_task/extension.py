"""Omniverse Kit extension entry point for the KUKA dual-arm box task."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .compat import load_core_api, load_surface_gripper_module
from .scene.scene_builder import SceneBuilder, SceneConfig
from .safety.safety_monitor import SafetyConfig, SafetyMonitor
from .task.arm_controller import ArmController, NullGripper
from .task.state_machine import TaskState, TaskStateMachine

logger = logging.getLogger(__name__)

try:
    import carb
except Exception:  # pragma: no cover - used only outside Isaac Sim
    class _CarbFallback:
        @staticmethod
        def log_warn(message: str) -> None:
            logger.warning(message)

        @staticmethod
        def log_error(message: str) -> None:
            logger.error(message)

    carb = _CarbFallback()

try:
    import omni.ext
except Exception:  # pragma: no cover - used only outside Isaac Sim
    class _IExtFallback:
        pass

    class _OmniExtFallback:
        IExt = _IExtFallback

    class _OmniFallback:
        ext = _OmniExtFallback()

    omni = _OmniFallback()
else:
    import omni

try:
    import omni.ui as ui
except Exception:  # pragma: no cover - UI only exists inside Kit
    ui = None

_WINDOW_WIDTH = 360
_WINDOW_HEIGHT = 500
_BTN_HEIGHT = 36

_STATE_COLORS: dict[TaskState, int] = {
    TaskState.IDLE: 0xFF_88_88_88,
    TaskState.DONE: 0xFF_44_CC_44,
    TaskState.ERROR: 0xFF_CC_33_33,
}
_DEFAULT_STATE_COLOR = 0xFF_FF_AA_00


class KukaBoxTaskExtension(omni.ext.IExt):
    """Isaac Sim extension lifecycle and UI wiring."""

    def on_startup(self, ext_id: str) -> None:
        logger.info("KukaBoxTaskExtension starting (ext_id=%s).", ext_id)

        self._world: Any | None = None
        self._state_machine: TaskStateMachine | None = None
        self._arm1_ctrl: ArmController | None = None
        self._arm2_ctrl: ArmController | None = None
        self._safety_monitor: SafetyMonitor | None = None
        self._window: Any | None = None
        self._status_label: Any | None = None
        self._safety_checkbox: Any | None = None

        self._scene_config = SceneConfig()
        self._build_ui()

    def on_shutdown(self) -> None:
        logger.info("KukaBoxTaskExtension shutting down.")
        self._remove_physics_callback()
        if self._world is not None:
            try:
                self._world.clear()
            except Exception as exc:
                logger.debug("World clear during shutdown failed: %s", exc)
            self._world = None
        if self._window is not None:
            self._window.destroy()
            self._window = None

    def _build_ui(self) -> None:
        if ui is None:
            logger.warning("omni.ui is unavailable; extension UI was not built.")
            return

        self._window = ui.Window("KUKA Box Task", width=_WINDOW_WIDTH, height=_WINDOW_HEIGHT)
        with self._window.frame:
            with ui.VStack(spacing=8):
                ui.Label("Dual-Arm Box Task Controller", style={"font_size": 16, "font_weight": "bold"}, height=28)
                ui.Separator()

                ui.Label("Task Status", height=20)
                self._status_label = ui.Label(
                    TaskState.IDLE.label(),
                    style={"color": _STATE_COLORS[TaskState.IDLE], "font_size": 14},
                    height=24,
                )

                ui.Separator()

                with ui.HStack(height=_BTN_HEIGHT, spacing=8):
                    ui.Button("Start Task", clicked_fn=self._on_start_clicked, style={"background_color": 0xFF_22_88_44})
                    ui.Button("Reset", clicked_fn=self._on_reset_clicked, style={"background_color": 0xFF_44_44_99})

                ui.Separator()

                ui.Label("Box Position  (X / Y)", height=20)
                with ui.HStack(height=24, spacing=4):
                    ui.Label("X", width=14)
                    self._box_x_drag = ui.FloatDrag(min=-0.5, max=0.5, step=0.01, tooltip="Box center X (meters)")
                    self._box_x_drag.model.set_value(float(self._scene_config.box_position[0]))
                    ui.Label("Y", width=14)
                    self._box_y_drag = ui.FloatDrag(min=-0.4, max=0.4, step=0.01, tooltip="Box center Y (meters)")
                    self._box_y_drag.model.set_value(float(self._scene_config.box_position[1]))

                ui.Label("Block Position  (X / Y)", height=20)
                with ui.HStack(height=24, spacing=4):
                    ui.Label("X", width=14)
                    self._blk_x_drag = ui.FloatDrag(min=-0.5, max=0.5, step=0.01, tooltip="Block center X (meters)")
                    self._blk_x_drag.model.set_value(float(self._scene_config.block_position[0]))
                    ui.Label("Y", width=14)
                    self._blk_y_drag = ui.FloatDrag(min=-0.4, max=0.4, step=0.01, tooltip="Block center Y (meters)")
                    self._blk_y_drag.model.set_value(float(self._scene_config.block_position[1]))

                ui.Button("Apply Positions & Rebuild", height=_BTN_HEIGHT, clicked_fn=self._on_apply_positions)

                ui.Separator()

                ui.Label("Collaborative Safety", height=20)
                with ui.HStack(height=28, spacing=8):
                    ui.Label("Enable virtual safety zone", width=220)
                    self._safety_checkbox = ui.CheckBox()
                    self._safety_checkbox.model.set_value(True)
                    self._safety_checkbox.model.add_value_changed_fn(self._on_safety_checkbox_changed)

    def _on_start_clicked(self) -> None:
        if self._state_machine is not None and self._state_machine.state not in (
            TaskState.IDLE,
            TaskState.DONE,
            TaskState.ERROR,
        ):
            carb.log_warn("Task already running.")
            return
        self._load_scene_and_start()

    def _on_reset_clicked(self) -> None:
        if self._state_machine is not None:
            self._state_machine.reset()
        if self._safety_monitor is not None:
            self._safety_monitor.clear()
        self._update_status_label(TaskState.IDLE)

    def _on_apply_positions(self) -> None:
        self._scene_config.box_position = np.array([
            self._box_x_drag.model.get_value_as_float(),
            self._box_y_drag.model.get_value_as_float(),
            self._scene_config.box_position[2],
        ])
        self._scene_config.block_position = np.array([
            self._blk_x_drag.model.get_value_as_float(),
            self._blk_y_drag.model.get_value_as_float(),
            self._scene_config.block_position[2],
        ])
        logger.info("Positions updated: box=%s block=%s", self._scene_config.box_position, self._scene_config.block_position)
        self._load_scene_and_start()

    def _on_safety_checkbox_changed(self, model) -> None:
        enabled = bool(model.get_value_as_bool())
        if self._safety_monitor is not None:
            self._safety_monitor.set_virtual_zone_enabled(enabled)

    def _load_scene_and_start(self) -> None:
        try:
            self._remove_physics_callback()
            if self._world is not None:
                self._world.clear()

            World = load_core_api().World
            self._world = World(stage_units_in_meters=1.0)
            self._world.scene.add_default_ground_plane()

            builder = SceneBuilder(self._world, self._scene_config)
            robots, objects = builder.build()

            self._safety_monitor = SafetyMonitor(
                config=SafetyConfig(),
                enable_virtual_zone=self._is_safety_checkbox_enabled(),
                enable_depth_camera=False,
            )

            self._arm1_ctrl = ArmController(
                robot=robots["arm1"],
                end_effector_frame=self._scene_config.end_effector_frame,
                rmpflow_config_path=builder.rmpflow_config_path(),
                robot_description_path=builder.robot_description_path(),
                gripper=self._create_gripper("arm1", SceneBuilder.ARM1_PRIM),
            )
            self._arm2_ctrl = ArmController(
                robot=robots["arm2"],
                end_effector_frame=self._scene_config.end_effector_frame,
                rmpflow_config_path=builder.rmpflow_config_path(),
                robot_description_path=builder.robot_description_path(),
                gripper=self._create_gripper("arm2", SceneBuilder.ARM2_PRIM),
            )

            self._state_machine = TaskStateMachine(
                arm1_controller=self._arm1_ctrl,
                arm2_controller=self._arm2_ctrl,
                scene_objects=objects,
                safety_monitor=self._safety_monitor,
                on_state_change=self._update_status_label,
                temp_lid_position=self._scene_config.temp_lid_position,
                home_pose_arm1=self._scene_config.home_pose_arm1,
                home_pose_arm2=self._scene_config.home_pose_arm2,
            )

            self._world.add_physics_callback("box_task_step", self._physics_step)
            self._world.reset()
            self._state_machine.start()
            logger.info("Scene loaded and task started.")
        except Exception as exc:
            logger.exception("Failed to load KUKA box task scene: %s", exc)
            carb.log_error(f"Failed to load KUKA box task scene: {exc}")
            self._update_status_label(TaskState.ERROR)

    def _create_gripper(self, arm_name: str, arm_prim_path: str) -> Any:
        try:
            module = load_surface_gripper_module()
            SurfaceGripper = getattr(module, "SurfaceGripper")
            gripper = SurfaceGripper(
                prim_path=f"{arm_prim_path}/SurfaceGripper",
                name=f"{arm_name}_surface_gripper",
                end_effector_prim_path=f"{arm_prim_path}/{self._scene_config.end_effector_frame}",
                translate=0.0,
                direction="x",
            )
            initialize = getattr(gripper, "initialize", None)
            if initialize is not None:
                initialize()
            logger.info("SurfaceGripper created for %s.", arm_name)
            return gripper
        except Exception as exc:
            logger.warning("SurfaceGripper unavailable for %s; using NullGripper: %s", arm_name, exc)
            return NullGripper(f"{arm_name}_null_gripper")

    def _physics_step(self, step_size: float, *args, **kwargs) -> None:
        try:
            if self._safety_monitor:
                self._safety_monitor.step()
            if self._arm1_ctrl:
                self._arm1_ctrl.step(step_size)
            if self._arm2_ctrl:
                self._arm2_ctrl.step(step_size)
            if self._state_machine:
                self._state_machine.step(step_size)
        except Exception as exc:
            logger.exception("Physics step failed: %s", exc)
            self._update_status_label(TaskState.ERROR)
            if self._state_machine is not None:
                self._state_machine.reset()

    def _remove_physics_callback(self) -> None:
        if self._world is None:
            return
        try:
            self._world.remove_physics_callback("box_task_step")
        except Exception as exc:
            logger.debug("Physics callback removal skipped: %s", exc)

    def _is_safety_checkbox_enabled(self) -> bool:
        if self._safety_checkbox is None:
            return True
        try:
            return bool(self._safety_checkbox.model.get_value_as_bool())
        except Exception:
            return True

    def _update_status_label(self, state: TaskState) -> None:
        color = _STATE_COLORS.get(state, _DEFAULT_STATE_COLOR)
        if self._status_label is not None:
            self._status_label.text = state.label()
            self._status_label.set_style({"color": color})
