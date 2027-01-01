"""How well does the model predict the arm motion 0-3 s ahead? (no robot needed)"""
import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np, torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
MODEL = "your-hf-org/act_so101_handoff_v2"; EPISODES = [0, 25, 50, 75, 105]; STRIDE = 10
H = [0, 15, 30, 60, 99]  # steps ahead (30 steps = 1 s)
dev = "mps"
policy = ACTPolicy.from_pretrained(MODEL).to(dev).eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=MODEL,
    preprocessor_overrides={"device_processor": {"device": dev}}, postprocessor_overrides={"device_processor": {"device": "cpu"}})
ds = LeRobotDataset("PoojaAvadhesh/so101_handoff_clean_v2", root="datasets/clean_v2", episodes=EPISODES)
names = ds.meta.features["action"]["names"]
epi = np.array(ds.hf_dataset["episode_index"]); acts = np.stack(ds.hf_dataset["action"])
E = {h: [] for h in H}; B = {h: [] for h in H}
for ep in EPISODES:
    fr = np.where(epi == ep)[0]
    for i in fr[::STRIDE]:
        item = ds[int(i)]
        batch = pre({k: v for k, v in item.items() if k.startswith("observation") or k == "task"})
        with torch.no_grad(): chunk = policy.predict_action_chunk(batch)
        chunk = post(chunk.reshape(-1, chunk.shape[-1])).cpu().numpy()
        for h in H:
            j = i + h
            if j > fr[-1]: continue
            E[h].append(np.abs(chunk[h] - acts[j])); B[h].append(np.abs(acts[i] - acts[j]))
    print(f"episode {ep} done", flush=True)
print(f"\n{'ahead':>8s} {'model error':>12s} {'do-nothing error':>17s}  model better by")
for h in H:
    e, b = np.mean(E[h]), np.mean(B[h])
    print(f"{h/30:6.1f} s {e:12.2f} {b:17.2f}   {100*(1-e/b):5.0f}%")
# per-joint at 1 s
print("\nper joint, 1 s ahead:")
for n, e, b in zip(names, np.mean(E[30], 0), np.mean(B[30], 0)): print(f"  {n:26s} model {e:5.2f}   do-nothing {b:5.2f}")
