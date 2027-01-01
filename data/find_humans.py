"""Scan every episode of the clean dataset for people (hands/arms) in any camera.

Samples 2 frames per second from all 3 cameras, runs a COCO person detector on each
frame, and saves every flagged frame for manual review.
Usage: python find_humans.py   (after source .venv/bin/activate)
"""
import ast
import json
import os
import subprocess
import warnings

warnings.filterwarnings("ignore")
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision.io import read_image
from torchvision.models.detection import (FasterRCNN_MobileNet_V3_Large_FPN_Weights,
                                          fasterrcnn_mobilenet_v3_large_fpn)

ROOT = "datasets/clean"
OUT = "ep_review/humans"
CAMS = ["left_overhead"]  # wrist cams always see the operators in the background
FPS_SAMPLE = 2
THRESH = 0.30  # low on purpose: better to over-flag and check by eye

# map clean episode index -> (source dataset, source episode)
src = []
for r in ast.literal_eval(open("data/merge_ids.txt").read()):
    files = [f for f in os.listdir(os.path.dirname(hf_hub_download(r, "meta/info.json", repo_type="dataset")))]
    ep = pd.read_parquet(hf_hub_download(r, "meta/episodes/chunk-000/file-000.parquet", repo_type="dataset"))
    src += [(r.split("_")[-1], int(e)) for e in ep.episode_index]
src.pop(2)  # merged episode 2 (172000 ep2) was deleted

eps = pd.read_parquet(f"{ROOT}/meta/episodes/chunk-000/file-000.parquet").sort_values("episode_index")
assert len(eps) == len(src) == 114

os.makedirs(f"{OUT}/frames", exist_ok=True)
model = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT).eval()
tf = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT.transforms()

hits, n_frames = [], 0
for _, e in eps.iterrows():
    ei = int(e.episode_index)
    for cam in CAMS:
        k = f"videos/observation.images.{cam}"
        v = f"{ROOT}/videos/observation.images.{cam}/chunk-{int(e[k + '/chunk_index']):03d}/file-{int(e[k + '/file_index']):03d}.mp4"
        t0, t1 = e[k + "/from_timestamp"], e[k + "/to_timestamp"]
        d = f"{OUT}/frames/{ei:03d}_{cam}"
        os.makedirs(d, exist_ok=True)
        if not os.listdir(d): subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", v,
                        "-vf", f"fps={FPS_SAMPLE},scale=320:-1", f"{d}/%04d.jpg"], check=True)
        imgs = sorted(os.listdir(d))
        n_frames += len(imgs)
        batch = [tf(read_image(f"{d}/{f}")) for f in imgs]
        with torch.no_grad():
            for i in range(0, len(batch), 16):
                for j, out in enumerate(model(batch[i:i + 16])):
                    s = out["scores"][out["labels"] == 1]
                    if len(s) and s.max() >= THRESH:
                        f = imgs[i + j]
                        t = (int(f[:4]) - 1) / FPS_SAMPLE
                        hits.append(dict(clean_ep=ei, dataset=src[ei][0], src_ep=src[ei][1], cam=cam,
                                         t=t, score=round(float(s.max()), 2), file=f"{d}/{f}"))
    print(f"episode {ei:3d}/113 done, flagged so far: {len(hits)}", flush=True)

pd.DataFrame(hits).to_csv(f"{OUT}/flagged.csv", index=False)
print(f"\nchecked {n_frames} frames, flagged {len(hits)}")
