"""Draws Figures 4.1 to 4.3 from results.json."""
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

r = json.load(open("results.json"))
labels = ["blackmail", "defamation", "benign"]
cm = np.array(r["confusion_matrix"])
ConfusionMatrixDisplay(cm, display_labels=labels).plot(cmap="Blues")
plt.savefig("fig4_1.png", dpi=200, bbox_inches="tight")
plt.close()

tp = np.diag(cm)
p = tp / np.maximum(cm.sum(0), 1)
rec = tp / np.maximum(cm.sum(1), 1)
f1 = 2 * p * rec / np.maximum(p + rec, 1e-9)
x = np.arange(3)
for off, v, n in [(-0.25, p, "Precision"), (0, rec, "Recall"), (0.25, f1, "F1")]:
    plt.bar_label(plt.bar(x + off, v, 0.23, label=n), fmt="%.2f", fontsize=8)
plt.xticks(x, labels)
plt.ylim(0, 1.2)
plt.ylabel("Score")
plt.legend(loc="upper center", ncol=3, frameon=False)
plt.savefig("fig4_2.png", dpi=200, bbox_inches="tight")
plt.close()

names = {"loss": "Training loss", "eval_loss": "Validation loss", "eval_macro_f1": "Validation macro-F1"}
for key, name in names.items():
    pts = [(e["epoch"], e[key]) for e in r["log"] if key in e]
    if pts:
        plt.plot(*zip(*pts), marker="o", label=name)
plt.xticks([1, 2, 3, 4, 5])
plt.xlabel("Epoch")
plt.legend(loc="center right")
plt.savefig("fig4_3.png", dpi=200, bbox_inches="tight")
