from pathlib import Path
from serial.tools import list_ports
import time

def scan():
    return {
        p.device: p
        for p in list_ports.comports()
        if p.vid is not None
        or p.device.startswith(("/dev/ttyACM", "/dev/ttyUSB"))
    }

def aliases_for(device):
    aliases = []
    for directory in ("/dev/serial/by-id", "/dev/serial/by-path"):
        folder = Path(directory)
        if folder.exists():
            for entry in sorted(folder.iterdir()):
                if entry.resolve() == Path(device).resolve():
                    aliases.append(str(entry))
    return aliases

roles = [
    "Left follower",
    "Right follower",
    "Left leader",
    "Right leader",
]

known = set(scan())
mapped = {}

for role in roles:
    input(f"\nConnect {role} by USB, then press Enter: ")
    time.sleep(2)

    current = scan()
    added = set(current) - known

    if len(added) != 1:
        raise SystemExit(
            f"Expected one new serial port; found {sorted(added)}.\n"
            "Stop here and paste this output."
        )

    device = added.pop()
    mapped[role] = (current[device], aliases_for(device))
    known = set(current)
    print(f"Identified {role}: {device}")

print("\n=== FOUR-ARM USB MAPPING ===")
for role, (port, aliases) in mapped.items():
    print(f"\n{role}: {port.device}")
    print(f"  Description: {port.description}")
    print(f"  Serial number: {port.serial_number}")
    for alias in aliases:
        print(f"  Persistent path: {alias}")
