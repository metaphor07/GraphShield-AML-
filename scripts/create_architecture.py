from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

root = Path(__file__).resolve().parents[1]
output = root / "reports" / "figures" / "system_architecture.png"
fig, ax = plt.subplots(figsize=(14, 5))
ax.axis("off")
boxes = [
    (0.02, 0.55, "Data\nCSV / fixture"),
    (0.18, 0.55, "Validation +\ntemporal split"),
    (0.36, 0.72, "Tabular\nbaselines"),
    (0.36, 0.38, "Graph features +\nGraphSAGE"),
    (0.55, 0.55, "Calibration +\nmodel selection"),
    (0.73, 0.72, "Fast API\npath"),
    (0.73, 0.38, "Graph-enriched\nAPI path"),
    (0.90, 0.55, "SQLite log +\nmonitoring"),
]
for x, y, text in boxes:
    patch = FancyBboxPatch((x, y), 0.12, 0.17, boxstyle="round,pad=0.02", transform=ax.transAxes)
    ax.add_patch(patch)
    ax.text(x + 0.06, y + 0.085, text, ha="center", va="center", transform=ax.transAxes, fontsize=10)
connections = [
    ((0.14, 0.635), (0.18, 0.635)),
    ((0.30, 0.635), (0.36, 0.805)),
    ((0.30, 0.635), (0.36, 0.465)),
    ((0.48, 0.805), (0.55, 0.635)),
    ((0.48, 0.465), (0.55, 0.635)),
    ((0.67, 0.635), (0.73, 0.805)),
    ((0.67, 0.635), (0.73, 0.465)),
    ((0.85, 0.805), (0.90, 0.635)),
    ((0.85, 0.465), (0.90, 0.635)),
]
for start, end in connections:
    ax.annotate("", xy=end, xytext=start, xycoords=ax.transAxes, arrowprops={"arrowstyle": "->"})
fig.suptitle("GraphShield AML — System Architecture", fontsize=16)
fig.tight_layout()
fig.savefig(output, dpi=180, bbox_inches="tight")
plt.close(fig)
print(output)
