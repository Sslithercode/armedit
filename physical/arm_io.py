"""The arm the physical loop talks to: RealArm (LeRobot SO-100 over USB) or FakeArm (the MuJoCo sim standing in
for it, with made-up servo offsets, for testing everything without hardware).

Both speak LeRobot units on the wire (read_raw / send_raw) and sim joint angles through a JointMap
(read_q / send_q), so the conversion code is exercised the same way in both."""
import time

import numpy as np

from physical.common import ACTION_SCALE, BLOCK_HALF, MOTORS, ROBOT_ID


class RealArm:
    def __init__(self, port, jmap=None, robot_id=ROBOT_ID, max_step_deg=15.0, max_step_gripper=15.0):
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
        # cap per command, measured from the PRESENT position: it must leave enough error for the servo to lift the
        # arm against gravity (6 deg stalled the shoulder with the arm reaching out); the network steps ~2.3 deg
        limit = {m: max_step_deg for m in MOTORS[:5]}
        limit["gripper"] = max_step_gripper   # percent per command: a safety net, the network moves less per step
        # torque stays on when the program ends, so the arm holds its last pose instead of dropping;
        # physical.relax turns it off with the arm supported
        self.robot = SOFollower(SOFollowerRobotConfig(port=port, id=robot_id, use_degrees=True,
                                                      max_relative_target=limit, disable_torque_on_disconnect=False))
        self.jmap = jmap
        self.realtime = True

    def connect(self):
        """Connect without a jump: before LeRobot turns torque on (at the end of configure()), each motor's goal is
        set to where it already is, so the arm holds its current pose instead of driving to a stale goal."""
        bus = self.robot.bus
        bus.connect()
        if not self.robot.is_calibrated:
            bus.disconnect(disable_torque=False)
            raise RuntimeError("the motors' calibration does not match the LeRobot calibration file: "
                               "run lerobot-calibrate for this arm first")
        bus.disable_torque()
        here = bus.sync_read("Present_Position", normalize=False)
        bus.sync_write("Goal_Position", here, normalize=False)
        self.robot.configure()          # PID gains, gripper current limits; torque back on, holding `here`

    def read_raw(self, n=1):
        """{motor: value}, averaged over n reads."""
        reads = [self.robot.get_observation() for _ in range(n)]
        return {m: float(np.mean([r[f"{m}.pos"] for r in reads])) for m in MOTORS}

    def send_raw(self, values):
        self.robot.send_action({f"{m}.pos": float(v) for m, v in values.items()})

    def read_q(self):
        return self.jmap.to_sim(self.read_raw())

    def send_q(self, q):
        self.send_raw(self.jmap.to_robot(q))

    def torque(self, on):
        (self.robot.bus.enable_torque if on else self.robot.bus.disable_torque)()

    def close(self):
        if self.robot.is_connected:
            self.robot.disconnect()


class FakeArm:
    """The sorting sim as a stand-in arm. `true_map` plays the real servos' (unknown) relation to the model;
    the loop under test only sees LeRobot-unit readings. The block is placed at block_xy, square to the arm."""

    def __init__(self, true_map, jmap=None, block_xy=(0.0, -0.245), red=True, noise_deg=0.0, seed=0):
        from arm.so100_sort import So100SortEnv
        import mujoco
        self._mj = mujoco
        self.env = So100SortEnv()
        self.env.reset(seed=seed, options={"red": red})
        a = self.env.block_qadr
        self.env.d.qpos[a:a + 7] = [block_xy[0], block_xy[1], BLOCK_HALF, 1, 0, 0, 0]
        mujoco.mj_forward(self.env.m, self.env.d)
        self.true_map, self.jmap, self.noise = true_map, jmap, noise_deg
        self.rng = np.random.default_rng(seed)
        self.realtime = False

    def connect(self):
        pass

    def read_raw(self, n=1):
        r = self.true_map.to_robot(self.env.d.qpos[:6])
        if self.noise:
            r = {m: v + self.rng.normal(0, self.noise) for m, v in r.items()}
        return r

    def send_raw(self, values):
        q = self.true_map.to_sim(values)
        a = np.clip((q - self.env.d.ctrl[:6]) / ACTION_SCALE, -1, 1)
        self.env.step(a)

    def read_q(self):
        return self.jmap.to_sim(self.read_raw())

    def send_q(self, q):
        self.send_raw(self.jmap.to_robot(q))

    def set_pose(self, q):
        """Hold the arm in a pose by hand (map_joints with --fake)."""
        self.env.d.qpos[:6] = q
        self.env.d.ctrl[:6] = q
        self._mj.mj_forward(self.env.m, self.env.d)

    def torque(self, on):
        pass

    def close(self):
        pass


def sleep_until(deadline):
    while True:
        left = deadline - time.perf_counter()
        if left <= 0:
            return
        time.sleep(min(left, 0.002))
