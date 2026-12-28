"""How hard can the gripper squeeze a block before its overload protection trips and lets go? (That is what sets
SQUEEZE_PERCENT in armedit.hardware.env.)"""
from __future__ import annotations

import sys
import time


def grip_test(arm, closed=0.0, levels=(2, 4, 7, 12), seconds=6.0, wait=10.0, sleep=time.sleep):
    """The body joints hold. The gripper opens, closes slowly until it stops on the block, then squeezes each level
    (percent past contact) for a few seconds. Returns the readings; a load that collapses means it tripped. `closed`:
    what the gripper reads fully shut on nothing. This is the one command that goes past the run's squeeze limit."""
    def say(text):
        print(text, file=sys.stderr, flush=True)

    pose = arm.read_raw()

    def send(g):
        arm.send_raw({**pose, "gripper": g})
        sleep(0.05)

    g = pose["gripper"]
    while g < 75:
        g = min(75, g + 3)
        send(g)
    say(f"PUT THE BLOCK BETWEEN THE JAWS NOW and hold it there ({wait:.0f} s)")
    sleep(wait)
    say("closing slowly...")
    touched = False
    while g > 0 and not touched:
        g -= 0.5
        send(g)
        touched = arm.gripper_load()[0] - g > 3         # the jaw lags its command: it is on the block
    if not touched or arm.gripper_load()[0] < closed + 3:
        send(75)
        return {"contact": None, "levels": [], "note": "the jaw closed without meeting a block"}
    sleep(0.5)
    contact = arm.gripper_load()[0]
    say(f"contact at {contact:.1f} %: let go of the block now")
    out = []
    try:
        for s in levels:
            send(contact - s)
            rows = []
            for _ in range(max(1, int(seconds / 0.5))):
                rows.append([float(v) for v in arm.gripper_load()])
                sleep(0.5)
            out.append({"past_contact": s, "position_current_load": rows})
            say(f"{s:g} % past contact: load {rows[0][2]:.0f} -> {rows[-1][2]:.0f}")
    finally:
        say("opening: catch the block")
        send(contact + 15)
    return {"contact": round(contact, 1), "levels": out}
