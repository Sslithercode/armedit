from pathlib import Path

from armedit.robots.base import HardwareProfile, RobotProfile, Site

PROFILE = RobotProfile(
    name="so100",
    scene_xml=Path(__file__).resolve().parent / "assets" / "scene.xml",
    sim_joints=("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"),
    motor_names=("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"),
    home=(0.0, -1.6, 1.6, 1.2, 0.0, 0.8),
    action_scale=(0.04, 0.04, 0.04, 0.04, 0.04, 0.12),
    frame_skip=10,
    jaw={"open": 0.9, "closed": -0.1, "grasp": 0.15, "release": 0.6},
    grasp_radius=0.02,
    grasp_body="Fixed_Jaw",
    sites=(
        Site("Fixed_Jaw", "grip", (-0.0080, -0.0914, 0.0), (0.004, 0, 0), (0, 1, 0, 0.5)),
        Site("Fixed_Jaw", "finger_tip", (-0.0080, -0.12, 0.0), (0.003, 0, 0), (0, 0, 1, 0.5)),
    ),
    hardware_driver="lerobot:so100_follower",
    default_robot_id="my_follower",
    hardware=HardwareProfile(
        motor_model="sts3215",
        pivot_y=-0.0452,
        base_front_y=-0.071,
        fixed_tip=(0.0105, -0.1055, 0.0),
        jaw_ref={"closed": -0.174, "open": 1.75, "block": 0.05},
    ),
)
