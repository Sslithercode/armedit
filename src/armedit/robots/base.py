"""Robot profile: everything robot-specific the library needs, in one frozen record."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco


@dataclass(frozen=True)
class Site:
    body: str
    name: str
    pos: tuple[float, float, float]
    size: tuple[float, float, float]
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class RobotProfile:
    name: str
    scene_xml: Path
    sim_joints: tuple[str, ...]
    motor_names: tuple[str, ...]
    home: tuple[float, ...]
    action_scale: tuple[float, ...]
    frame_skip: int
    jaw: dict[str, float]
    grasp_radius: float
    grasp_body: str
    sites: tuple[Site, ...]
    hardware_driver: str
    default_robot_id: str

    def spec(self) -> mujoco.MjSpec:
        spec = mujoco.MjSpec.from_file(str(self.scene_xml))
        for s in self.sites:
            spec.body(s.body).add_site(name=s.name, pos=list(s.pos), size=list(s.size), rgba=list(s.rgba))
        return spec
