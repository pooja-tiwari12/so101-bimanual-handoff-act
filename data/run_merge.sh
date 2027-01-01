#!/bin/bash
# Merge the 16 recording sessions, drop the 1 bad episode, upload as private.
set -e
cd "$(dirname "$0")/.." && source .venv/bin/activate
IDS=$(cat data/merge_ids.txt)
rm -rf datasets/merged datasets/clean
echo "== 1. MERGE"
lerobot-edit-dataset --new_repo_id your-hf-org/so101_handoff_merged --new_root datasets/merged \
  --operation.type merge --operation.repo_ids "$IDS"
echo "== 2. CHECK merged episode 2 is the bad one (172000 ep2, 29.3 s = 879 frames)"
python -c "
import pandas as pd,glob
ep=pd.concat(pd.read_parquet(f) for f in sorted(glob.glob('datasets/merged/meta/episodes/*/*.parquet')))
print('merged episodes:',len(ep)); n=int(ep[ep.episode_index==2].length.iloc[0]); print('episode 2 length:',n); assert len(ep)==115 and n==879, 'STOP: episode 2 is not the bad one'"
echo "== 3. DELETE bad episode"
lerobot-edit-dataset --repo_id your-hf-org/so101_handoff_merged --root datasets/merged \
  --new_repo_id your-hf-org/so101_handoff_clean --new_root datasets/clean \
  --operation.type delete_episodes --operation.episode_indices "[2]"
echo "== 4. UPLOAD (private)"
python -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds=LeRobotDataset('your-hf-org/so101_handoff_clean', root='datasets/clean')
print('clean episodes:',ds.meta.total_episodes,'frames:',ds.meta.total_frames,'cams:',ds.meta.camera_keys)
ds.push_to_hub(private=True)"
echo "== DONE"
