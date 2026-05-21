"""Collaborative safety monitor for the dual-arm work cell."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SafetyConfig:
    """Parameters for virtual-zone and optional depth-camera safety checks."""

    zone_min: np.ndarray = field(default_factory=lambda: np.array([-0.8, -0.6, 0.80]))
    zone_max: np.ndarray = field(default_factory=lambda: np.array([0.8, 0.6, 1.60]))

    depth_camera_prim: str = "/World/SafetyCamera"
    depth_hazard_threshold_m: float = 0.5
    depth_hazard_pixel_count: int = 50

    detection_frames: int = 3
    clear_frames: int = 6


class SafetyMonitor:
    """Evaluates whether a human or obstacle has entered the work cell."""

    def __init__(
        self,
        config: SafetyConfig | None = None,
        human_proxy_paths: List[str] | None = None,
        enable_virtual_zone: bool = True,
        enable_depth_camera: bool = False,
    ) -> None:
        self._cfg = config or SafetyConfig()
        self._human_proxy_paths = list(human_proxy_paths or [])
        self._use_virtual_zone = enable_virtual_zone
        self._use_depth = enable_depth_camera
        self._consecutive_hits = 0
        self._consecutive_clears = 0
        self._hazard_active = False

    @property
    def enabled(self) -> bool:
        return self._use_virtual_zone or self._use_depth

    def set_virtual_zone_enabled(self, enabled: bool) -> None:
        self._use_virtual_zone = enabled
        if not enabled and not self._use_depth:
            self.clear()
        logger.info("Virtual safety zone enabled=%s", enabled)

    def set_depth_camera_enabled(self, enabled: bool) -> None:
        self._use_depth = enabled
        if not enabled and not self._use_virtual_zone:
            self.clear()
        logger.info("Depth safety enabled=%s", enabled)

    def clear(self) -> None:
        self._consecutive_hits = 0
        self._consecutive_clears = 0
        self._hazard_active = False

    def step(self) -> None:
        """Update hazard state once per physics step."""
        raw_hazard = False
        if self._use_virtual_zone:
            raw_hazard = raw_hazard or self._check_virtual_zone()
        if self._use_depth:
            raw_hazard = raw_hazard or self._check_depth_camera()

        if raw_hazard:
            self._consecutive_hits += 1
            self._consecutive_clears = 0
        else:
            self._consecutive_hits = 0
            self._consecutive_clears += 1

        if self._consecutive_hits >= self._cfg.detection_frames:
            self._hazard_active = True
        elif self._consecutive_clears >= self._cfg.clear_frames:
            self._hazard_active = False

    def is_hazard_detected(self) -> bool:
        return self._hazard_active

    def add_human_proxy(self, prim_path: str) -> None:
        if prim_path not in self._human_proxy_paths:
            self._human_proxy_paths.append(prim_path)
            logger.info("Human proxy registered: %s", prim_path)

    def remove_human_proxy(self, prim_path: str) -> None:
        if prim_path in self._human_proxy_paths:
            self._human_proxy_paths.remove(prim_path)
            logger.info("Human proxy removed: %s", prim_path)

    def _check_virtual_zone(self) -> bool:
        try:
            import omni.usd
        except Exception as exc:
            logger.debug("Virtual safety zone skipped outside Isaac Sim: %s", exc)
            return False

        stage = omni.usd.get_context().get_stage()
        for path in self._human_proxy_paths:
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                continue
            pos = self._read_translation(prim)
            if pos is not None and self._point_in_aabb(pos):
                logger.debug("Human proxy %s inside safety zone.", path)
                return True
        return False

    def _check_depth_camera(self) -> bool:
        """Conceptual RGB-D safety check using a depth annotator when available."""
        try:
            import omni.replicator.core as rep

            annotator = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
            depth_data = annotator.get_data()
            if depth_data is None:
                return False
            near_pixels = int(np.sum(np.asarray(depth_data) < self._cfg.depth_hazard_threshold_m))
            return near_pixels >= self._cfg.depth_hazard_pixel_count
        except Exception as exc:
            logger.debug("Depth camera check unavailable: %s", exc)
            return False

    @staticmethod
    def _read_translation(prim) -> np.ndarray | None:
        xform = prim.GetAttribute("xformOp:translate")
        if xform and xform.HasValue():
            return np.array(xform.Get())
        return None

    def _point_in_aabb(self, point: np.ndarray) -> bool:
        return bool(np.all(point >= self._cfg.zone_min) and np.all(point <= self._cfg.zone_max))
