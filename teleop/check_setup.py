"""Setup check. Run with:  python check_setup.py  (after activating .venv)"""
import importlib
import os
import shutil
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")
ok_count, fail_count = 0, 0


def check(name, fn):
    global ok_count, fail_count
    try:
        detail = fn()
        print(f"  [OK]   {name}" + (f"  ({detail})" if detail else ""))
        ok_count += 1
    except Exception as e:
        print(f"  [FAIL] {name}  -> {type(e).__name__}: {str(e).splitlines()[0][:120]}")
        fail_count += 1


def version(mod, expected=None):
    def _():
        m = importlib.import_module(mod)
        v = getattr(m, "__version__", "?")
        if expected and not v.startswith(expected):
            raise RuntimeError(f"found {v}, expected {expected}")
        return v
    return _


print("\n1. Python environment")
check("Python 3.12", lambda: (sys.version.split()[0] if sys.version_info[:2] == (3, 12)
                              else (_ for _ in ()).throw(RuntimeError(sys.version.split()[0]))))
check("Virtual env active", lambda: sys.prefix if sys.prefix != sys.base_prefix
      else (_ for _ in ()).throw(RuntimeError("run: source .venv/bin/activate")))

print("\n2. Core packages")
check("torch 2.11.0", version("torch", "2.11.0"))
check("torchvision 0.26.0", version("torchvision", "0.26.0"))
check("lerobot", version("lerobot"))
for mod in ["numpy", "cv2", "serial", "scservo_sdk", "datasets", "rerun", "pyrealsense2"]:
    check(mod, version(mod))


def gpu():
    import torch
    if torch.cuda.is_available():
        dev, name = "cuda", torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        dev, name = "mps", "Apple GPU"
    else:
        return "no GPU: CPU only (fine for recording; train elsewhere)"
    x = torch.ones(3, device=dev) * 2
    return f"{name} works (--policy.device={dev}), test result {x.sum().item()}"


check("GPU for training", gpu)

print("\n3. Video (FFmpeg + TorchCodec)")
check("ffmpeg command", lambda: shutil.which("ffmpeg") or (_ for _ in ()).throw(RuntimeError("not found")))
if sys.platform == "darwin":
    check("FFmpeg 8 path set (Mac)", lambda: os.environ["DYLD_FALLBACK_LIBRARY_PATH"]
          if "ffmpeg@8" in os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
          else (_ for _ in ()).throw(RuntimeError("re-run: source .venv/bin/activate")))
check("torchcodec 0.11.1", lambda: (importlib.import_module("torchcodec.decoders"),
                                    importlib.import_module("torchcodec").__version__)[1])

print("\n4. LeRobot parts for this project")
check("SO-101 follower/leader", lambda: (importlib.import_module("lerobot.robots.so_follower"),
                                         importlib.import_module("lerobot.teleoperators.so_leader")) and "")
check("Bimanual (bi_so_follower / bi_so_leader)",
      lambda: (importlib.import_module("lerobot.robots.bi_so_follower"),
               importlib.import_module("lerobot.teleoperators.bi_so_leader")) and "")
check("OpenCV cameras", lambda: importlib.import_module("lerobot.cameras.opencv") and "")
check("ACT policy", lambda: importlib.import_module("lerobot.policies.act.modeling_act").ACTPolicy and "")
for cmd in ["lerobot-find-port", "lerobot-find-cameras", "lerobot-calibrate",
            "lerobot-teleoperate", "lerobot-record", "lerobot-train"]:
    check(cmd, lambda c=cmd: shutil.which(c) or (_ for _ in ()).throw(RuntimeError("command not found")))

print("\n5. Calibration files (the 4 official bimanual files)")
cal = os.path.expanduser("~/.cache/huggingface/lerobot/calibration")
for rel in ["robots/so_follower/bimanual_follower_left.json",
            "robots/so_follower/bimanual_follower_right.json",
            "teleoperators/so_leader/bimanual_leader_left.json",
            "teleoperators/so_leader/bimanual_leader_right.json"]:
    check(os.path.basename(rel), lambda p=os.path.join(cal, rel): "" if os.path.exists(p)
          else (_ for _ in ()).throw(RuntimeError("missing: copy it from the project folder")))

print("\n6. USB arm ports plugged in now")
ports = sorted(p for p in os.listdir("/dev") if p.startswith(("tty.usbmodem", "ttyACM")))
print("  " + (", ".join("/dev/" + p for p in ports) if ports else "none connected (OK if arms are unplugged)"))

print(f"\nResult: {ok_count} OK, {fail_count} FAIL")
print("Everything is installed!" if fail_count == 0 else "Fix the [FAIL] lines above (send them to Claude).")
