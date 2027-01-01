"""Count the episodes uploaded to the your-hf-org Hugging Face org.

Usage (after `source .venv/bin/activate`):
    python count_episodes.py
"""
import json
import warnings

warnings.filterwarnings("ignore")
from huggingface_hub import HfApi, hf_hub_download

ORG = "your-hf-org"
api = HfApi()
total, usable = 0, 0
print(f"{'dataset':58s} {'episodes':>8s}  cameras")
for d in sorted(api.list_datasets(author=ORG), key=lambda d: d.id):
    try:
        info = json.load(open(hf_hub_download(d.id, "meta/info.json", repo_type="dataset", force_download=True)))
    except Exception:
        print(f"{d.id:58s} {'(no data)':>8s}")
        continue
    cams = [k.split(".")[-1] for k in info["features"] if k.startswith("observation.images")]
    ok = len(cams) == 3 and not any("depth" in c for c in cams) and info["total_episodes"] > 1
    n = info["total_episodes"]
    total += n
    usable += n if ok else 0
    print(f"{d.id:58s} {n:8d}  {len(cams)} {'OK' if ok else '<- not used (wrong cameras or test)'}")
print(f"\nAll episodes: {total}    Usable for training (3 cameras, no depth): {usable}")
