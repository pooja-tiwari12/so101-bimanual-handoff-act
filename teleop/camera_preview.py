"""Live preview + FPS test for the project cameras, using LeRobot's own camera code.

Usage (after `source .venv/bin/activate`):
    python camera_preview.py left_wrist=1 right_wrist=2 top=3
    python camera_preview.py top=1 --seconds 30          # stop automatically after 30 s
    python camera_preview.py top=1 --no-view             # FPS test only, no viewer window

Each argument is name=index (indexes come from `lerobot-find-cameras opencv`).
Press Ctrl+C to stop. A summary with the real FPS of each camera is printed at the end.
"""
import argparse
import time
import warnings

warnings.filterwarnings("ignore")

from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("cams", nargs="+", help="name=index, e.g. top=3")
parser.add_argument("--width", type=int, default=640)
parser.add_argument("--height", type=int, default=480)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = until Ctrl+C)")
parser.add_argument("--no-view", action="store_true", help="don't open the Rerun viewer")
args = parser.parse_args()

cams = {}
for item in args.cams:
    name, idx = item.split("=")
    cfg = OpenCVCameraConfig(index_or_path=int(idx), width=args.width, height=args.height, fps=args.fps)
    cam = OpenCVCamera(cfg)
    print(f"Connecting {name} (index {idx}) at {args.width}x{args.height} @ {args.fps} fps ...")
    try:
        cam.connect()
    except Exception as e:
        print(f"  !! {name} failed: {e}")
        print("  -> Check the index with `lerobot-find-cameras opencv`, the USB cable, and camera permission.")
        for c in cams.values():
            c.disconnect()
        raise SystemExit(1)
    cams[name] = cam
    print(f"  OK: {name}")

if not args.no_view:
    import rerun as rr
    rr.init("camera_preview", spawn=True)

counts = {n: 0 for n in cams}
misses = {n: 0 for n in cams}
start = last_print = time.perf_counter()
print("\nStreaming... press Ctrl+C to stop.\n")
try:
    while True:
        for name, cam in cams.items():
            try:
                frame = cam.async_read(timeout_ms=500)
            except Exception:
                misses[name] += 1
                continue
            counts[name] += 1
            if not args.no_view:
                rr.log(f"cameras/{name}", rr.Image(frame).compress(jpeg_quality=80))
        now = time.perf_counter()
        if now - last_print >= 2:
            el = now - start
            print("  " + "   ".join(f"{n}: {counts[n] / el:4.1f} fps" for n in cams))
            last_print = now
        if args.seconds and now - start >= args.seconds:
            break
except KeyboardInterrupt:
    pass
finally:
    el = time.perf_counter() - start
    for cam in cams.values():
        cam.disconnect()
    print("\n===== Summary =====")
    all_ok = True
    for n in cams:
        fps = counts[n] / el if el else 0
        ok = fps >= 0.85 * args.fps and misses[n] == 0
        all_ok &= ok
        print(f"  {'OK  ' if ok else 'SLOW'} {n:12s} {fps:5.1f} fps   frames={counts[n]}  timeouts={misses[n]}")
    print("All cameras good for recording!" if all_ok else
          "Some cameras are slow/dropping frames: try another USB port, fewer cameras per hub, or better lighting.")
