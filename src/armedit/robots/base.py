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
class HardwareProfile:
    """The real arm's measured geometry, in the model's frame (metres, radians), and its servos."""
    motor_model: str
    pivot_y: float                              # shoulder rotation axis: mat coordinates start here
    base_front_y: float                         # flat front face of the base at the table
    fixed_tip: tuple[float, float, float]       # tip of the fixed jaw, in the grasp body's frame
    jaw_ref: dict[str, float]                   # model jaw angle fully closed, fully open, on a 2.5 cm block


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
    hardware: HardwareProfile | None = None     # None: no real-arm support

    def spec(self) -> mujoco.MjSpec:
        spec = mujoco.MjSpec.from_file(str(self.scene_xml))
        for s in self.sites:
            spec.body(s.body).add_site(name=s.name, pos=list(s.pos), size=list(s.size), rgba=list(s.rgba))
        return spec
