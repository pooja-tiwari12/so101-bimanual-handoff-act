"""Offline check of the trained ACT model (no robot needed).

For a few recorded episodes, feed the model the real camera images + arm state at each
frame and compare its predicted next action with what the operator actually did.
Usage: python eval_offline.py   (after source .venv/bin/activate)
"""
import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

MODEL = "your-hf-org/act_so101_handoff_v2"
EPISODES = [0, 25, 50, 75, 105]
STRIDE = 3  # check every 3rd frame (10 per second)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

policy = ACTPolicy.from_pretrained(MODEL).to(dev).eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=MODEL, preprocessor_overrides={"device_processor": {"device": dev}}, postprocessor_overrides={"device_processor": {"device": "cpu"}})
ds = LeRobotDataset("PoojaAvadhesh/so101_handoff_clean_v2", root="datasets/clean_v2", episodes=EPISODES)
names = ds.meta.features["action"]["names"]
start = ds.meta.episodes["dataset_from_index"]; end = ds.meta.episodes["dataset_to_index"]

rows = []
for k, ep in enumerate(EPISODES):
    lo, hi = int(start[ep]), int(end[ep])
    true, pred, hold = [], [], []
    # frames of this episode inside the filtered dataset
    ep_idx = np.where(np.array(ds.hf_dataset["episode_index"]) == ep)[0][::STRIDE]
    for i in ep_idx:
        item = ds[int(i)]
        state = item["observation.state"].numpy()
        batch = pre({k2: v for k2, v in item.items() if k2.startswith("observation") or k2 == "task"})
        with torch.no_grad():
            a = policy.predict_action_chunk(batch)[:, 0]
        pred.append(post(a).cpu().numpy()[0]); true.append(item["action"].numpy()); hold.append(state)
    true, pred, hold = map(np.array, (true, pred, hold))
    err, base = np.abs(pred - true).mean(0), np.abs(hold - true).mean(0)
    rows.append((ep, err, base))
    print(f"episode {ep:3d}: model error {err.mean():5.2f}   'do nothing' error {base.mean():5.2f}   ({len(ep_idx)} frames)", flush=True)
    if k == 0:
        fig, axs = plt.subplots(3, 4, figsize=(16, 9)); t = np.arange(len(true)) * STRIDE / 30
        for j, ax in enumerate(axs.flat[:len(names)]):
            ax.plot(t, true[:, j], label="operator (recorded)"); ax.plot(t, pred[:, j], "--", label="model")
            ax.set_title(names[j], fontsize=9)
        axs.flat[0].legend(fontsize=8); fig.supxlabel("time (s)"); fig.tight_layout()
        fig.savefig(f"eval_offline/episode_{ep}.png", dpi=90)

err = np.mean([r[1] for r in rows], 0); base = np.mean([r[2] for r in rows], 0)
print(f"\n{'joint':28s} {'model err':>9s} {'do-nothing err':>15s}")
for n, e, b in zip(names, err, base): print(f"{n:28s} {e:9.2f} {b:15.2f}")
print(f"{'AVERAGE':28s} {err.mean():9.2f} {base.mean():15.2f}")
