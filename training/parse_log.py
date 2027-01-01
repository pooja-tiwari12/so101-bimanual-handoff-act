"""Pull the loss numbers out of the downloaded Colab notebook and plot them."""
import json, re, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import pandas as pd
nb = json.load(open(sys.argv[1]))
text = ""
for c in nb["cells"]:
    for o in c.get("outputs", []):
        t = o.get("text") or o.get("data", {}).get("text/plain", "")
        text += "".join(t) if isinstance(t, list) else t
rows = []
for m in re.finditer(r"Training:\s+\d+%\s+(\d+)/100000.*?epch:([\d.]+) loss:([\d.]+) grdn:([\d.]+).*?l1_loss:([\d.]+) kld_loss:([\d.]+)", text):
    s, ep, loss, g, l1, kld = m.groups()
    rows.append(dict(step=int(s), epoch=float(ep), loss=float(loss), grad_norm=float(g), l1_loss=float(l1), kld_loss=float(kld)))
df = pd.DataFrame(rows).drop_duplicates("step").sort_values("step")
print(f"found {len(df)} log points, steps {df.step.min()} -> {df.step.max()}")
df.to_csv("training_log/losses.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, col, title in zip(axs, ["loss", "l1_loss", "kld_loss"], ["Total loss (L1 + 10×KLD)", "L1 loss (action error)", "KLD loss (shown as 0 below 0.001)"]):
    ax.plot(df.step, df[col], lw=1.2); ax.set_yscale("log" if col != "kld_loss" else "linear"); ax.set_title(title); ax.set_xlabel("Training steps"); ax.grid(alpha=.3)
fig.suptitle("ACT training on 111 handoff demos (100k steps, NVIDIA L4)"); fig.tight_layout()
fig.savefig("training_log/loss_curves.png", dpi=130)
for s in [200, 1000, 5000, 10000, 20000, 50000, 100000]:
    r = df.iloc[(df.step - s).abs().argmin()]
    print(f"step {int(r.step):6d}  loss {r.loss:.3f}  l1 {r.l1_loss:.3f}  kld {r.kld_loss:.4f}  grdn {r.grad_norm:.1f}")
