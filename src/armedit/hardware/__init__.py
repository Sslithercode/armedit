"""The real arm: calibrate it, check the calibration, and run a task's network on it (`armedit hardware ...`).

Importing this package needs neither LeRobot nor a camera library; those load when a command touches the hardware."""


class HardwareError(RuntimeError):
    """A real-arm command was refused or failed; the message says what to do."""
