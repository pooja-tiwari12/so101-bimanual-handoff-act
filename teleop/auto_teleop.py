"""Find which USB port is which arm automatically, then start two-arm teleoperation.

How it works: calibration writes each arm's homing offsets and joint limits into its
own motors. This script reads those values from every connected arm (read-only, nothing
moves) and matches them to the 4 calibration files, so you never unplug cables.

Usage (after `source .venv/bin/activate`, with all 4 arms powered and plugged in):
    python auto_teleop.py            # detect + show the teleop command
    python auto_teleop.py --run      # detect + start teleoperation
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")

CAL = os.path.expanduser("~/.cache/huggingface/lerobot/calibration")
ROBOT_ID, TELEOP_ID = "bimanual_follower", "bimanual_leader"
ARMS = {  # role -> calibration file
    "left follower": f"{CAL}/robots/so_follower/{ROBOT_ID}_left.json",
    "right follower": f"{CAL}/robots/so_follower/{ROBOT_ID}_right.json",
    "left leader": f"{CAL}/teleoperators/so_leader/{TELEOP_ID}_left.json",
    "right leader": f"{CAL}/teleoperators/so_leader/{TELEOP_ID}_right.json",
}
MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
GOOD, OK = 30, 300  # total mismatch (motor ticks) for an exact / acceptable match


def fingerprint_from_file(path):
    d = json.load(open(path))
    return {m: (d[m]["homing_offset"], d[m]["range_min"], d[m]["range_max"]) for m in MOTORS}


def fingerprint_from_port(port):
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    bus = FeetechMotorsBus(port=port, motors={m: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100)
                                              for i, m in enumerate(MOTORS)})
    bus.connect()
    try:
        off = bus.sync_read("Homing_Offset", normalize=False)
        lo = bus.sync_read("Min_Position_Limit", normalize=False)
        hi = bus.sync_read("Max_Position_Limit", normalize=False)
    finally:
        bus.disconnect(disable_torque=False)
    return {m: (off[m], lo[m], hi[m]) for m in MOTORS}


def distance(a, b):
    return sum(abs(x - y) for m in MOTORS for x, y in zip(a[m], b[m]))


def match(readings, files):
    """readings: port -> fingerprint, files: role -> fingerprint. Greedy best unique match."""
    pairs = sorted((distance(r, f), port, role) for port, r in readings.items() for role, f in files.items())
    used_p, used_r, result = set(), set(), {}
    for d, port, role in pairs:
        if port not in used_p and role not in used_r:
            result[role] = (port, d)
            used_p.add(port)
            used_r.add(role)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="start teleoperation after detection")
    args = ap.parse_args()

    missing = [p for p in ARMS.values() if not os.path.exists(p)]
    if missing:
        sys.exit("Missing calibration files:\n  " + "\n  ".join(missing))
    files = {role: fingerprint_from_file(p) for role, p in ARMS.items()}

    ports = sorted(glob.glob("/dev/tty.usbmodem*") + glob.glob("/dev/ttyACM*"))  # Mac + Linux
    print(f"Found {len(ports)} USB arm port(s): {', '.join(ports) or 'none'}")
    if len(ports) not in (1, 2, 4):
        sys.exit("\nConnect 1 arm (check it), 2 arms (1 leader + 1 follower, same side), or all 4 (needs a USB hub).\n"
                 "Check that each arm has POWER on and its USB cable is plugged in, then run this again.")
    if len(ports) == 1:
        return single_arm(ports[0], files)
    if len(ports) == 2:
        return single_pair(ports, files, args.run)

    readings = {}
    for p in ports:
        try:
            readings[p] = fingerprint_from_port(p)
            print(f"  read motors on {p}: OK")
        except Exception as e:
            print(f"  !! could not read motors on {p}: {str(e).splitlines()[0][:100]}")
    result = match(readings, files)

    print("\n===== Arm detection =====")
    problems = []
    for role in ARMS:
        if role not in result:
            print(f"  ??   {role:15s} -> not found")
            problems.append(role)
            continue
        port, d = result[role]
        tag = "OK  " if d <= GOOD else ("OK? " if d <= OK else "BAD ")
        print(f"  {tag} {role:15s} -> {port}   (mismatch {d})")
        if d > OK:
            problems.append(role)

    if problems:
        print("\nThese arms don't match their calibration file: " + ", ".join(problems))
        print("Either the file is from a different arm, or the arm was changed. Recalibrate just that arm, e.g.:")
        print("  lerobot-calibrate --robot.type=so101_follower --robot.id=bimanual_follower_left --robot.port=<PORT>")
        print("  lerobot-calibrate --teleop.type=so101_leader --teleop.id=bimanual_leader_left --teleop.port=<PORT>")
        sys.exit(1)

    lf, rf = result["left follower"][0], result["right follower"][0]
    ll, rl = result["left leader"][0], result["right leader"][0]
    with open("ports.env", "w") as f:
        f.write(f"export LF={lf}\nexport RF={rf}\nexport LL={ll}\nexport RL={rl}\n")
    print("\nSaved ports to ports.env  (load them anytime with:  source ports.env)")

    cmd = ["lerobot-teleoperate",
           "--robot.type=bi_so_follower", f"--robot.id={ROBOT_ID}",
           f"--robot.left_arm_config.port={lf}", f"--robot.right_arm_config.port={rf}",
           "--teleop.type=bi_so_leader", f"--teleop.id={TELEOP_ID}",
           f"--teleop.left_arm_config.port={ll}", f"--teleop.right_arm_config.port={rl}"]
    print("\nTeleop command:\n  " + " \\\n    ".join(cmd))

    if args.run:
        print("\nSAFETY: put each leader in roughly the same pose as its follower, keep hands clear of the followers.")
        if input("Press Enter to start (or type q to quit): ").strip().lower() == "q":
            return
        print("Move the leaders SLOWLY. Press Ctrl+C to stop.\n")
        subprocess.run(cmd)


def single_arm(port, files):
    """1 arm connected: identify it, check its calibration, then show live joint readings."""
    import time

    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    try:
        reading = fingerprint_from_port(port)
    except Exception as e:
        sys.exit(f"  !! could not read motors on {port}: {str(e).splitlines()[0][:100]}\n"
                 "  -> Is the arm's power on? Is the USB cable firmly plugged in?")
    role, (_, d) = min(((r, (port, distance(reading, f))) for r, f in files.items()), key=lambda x: x[1][1])
    print("\n===== Arm detection =====")
    if d > OK:
        print(f"  BAD  this arm does not match any calibration file (closest: {role}, mismatch {d}).")
        print("  -> Recalibrate it with lerobot-calibrate (see README / ask Claude).")
        sys.exit(1)
    print(f"  {'OK  ' if d <= GOOD else 'OK? '} this is the {role.upper()}  on {port}   (mismatch {d})")

    cal = json.load(open(ARMS[role]))
    motors = {m: Motor(i + 1, "sts3215", MotorNormMode.RANGE_0_100 if m == "gripper" else MotorNormMode.RANGE_M100_100)
              for i, m in enumerate(MOTORS)}
    bus = FeetechMotorsBus(port=port, motors=motors,
                           calibration={m: MotorCalibration(**cal[m]) for m in MOTORS})
    print("\nLive joint readings. The arm is limp: HOLD IT, then move each joint by hand.")
    print("Body joints go -100..100 (about 0 = middle), gripper 0 (closed) .. 100 (open). Ctrl+C to stop.\n")
    bus.connect()
    bus.disable_torque()
    try:
        while True:
            pos = bus.sync_read("Present_Position")
            print("  " + "  ".join(f"{m[:11]:>11s}:{pos[m]:6.1f}" for m in MOTORS), end="\r", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n\nDone. Unplug this arm and plug in the next one.")
    finally:
        bus.disconnect(disable_torque=False)


def single_pair(ports, files, run):
    """2 arms connected: identify them and teleoperate that one leader/follower pair."""
    readings = {}
    for p in ports:
        try:
            readings[p] = fingerprint_from_port(p)
            print(f"  read motors on {p}: OK")
        except Exception as e:
            sys.exit(f"  !! could not read motors on {p}: {str(e).splitlines()[0][:100]}")
    result = match(readings, files)

    print("\n===== Arm detection =====")
    for role, (port, d) in result.items():
        tag = "OK  " if d <= GOOD else ("OK? " if d <= OK else "BAD ")
        print(f"  {tag} {role:15s} -> {port}   (mismatch {d})")
    bad = [r for r, (_, d) in result.items() if d > OK]
    if bad:
        print("\nThis arm doesn't match its calibration file: " + ", ".join(bad) + ". Recalibrate it, e.g.:")
        print("  lerobot-calibrate --robot.type=so101_follower --robot.id=bimanual_follower_left --robot.port=<PORT>")
        sys.exit(1)

    sides = {r.split()[0] for r in result}
    kinds = {r.split()[1] for r in result}
    if kinds != {"leader", "follower"} or len(sides) != 1:
        sys.exit("\nYou connected " + " + ".join(result) + ".\n"
                 "Connect one LEADER and one FOLLOWER from the SAME side (both left or both right).")
    side = sides.pop()
    fport, lport = result[f"{side} follower"][0], result[f"{side} leader"][0]
    cmd = ["lerobot-teleoperate",
           "--robot.type=so101_follower", f"--robot.id={ROBOT_ID}_{side}", f"--robot.port={fport}",
           "--teleop.type=so101_leader", f"--teleop.id={TELEOP_ID}_{side}", f"--teleop.port={lport}"]
    print(f"\nDetected the {side.upper()} pair.\nTeleop command:\n  " + " \\\n    ".join(cmd))
    if run:
        print("\nSAFETY: put the leader in roughly the same pose as the follower, keep hands clear of the follower.")
        if input("Press Enter to start (or type q to quit): ").strip().lower() == "q":
            return
        print("Move the leader SLOWLY. Press Ctrl+C to stop.\n")
        subprocess.run(cmd)


if __name__ == "__main__":
    main()
