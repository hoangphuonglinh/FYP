"""Renders the BridgeCrossing environment layout to a PDF."""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

GRID_SIZE = 20
GRID = np.arange(GRID_SIZE**2).reshape(GRID_SIZE, GRID_SIZE)
START_STATE  = int(GRID[-1, 0])
GOAL_STATES  = list(GRID[:7, :].flatten())
LAVA_STATES  = list(GRID[8:12, :8].flatten()) + list(GRID[8:12, -9:].flatten())

# Build a 2-D colour map: 0=safe, 1=goal, 2=lava, 3=start
grid_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
for s in GOAL_STATES:
    r, c = divmod(s, GRID_SIZE)
    grid_map[r, c] = 1
for s in LAVA_STATES:
    r, c = divmod(s, GRID_SIZE)
    grid_map[r, c] = 2
r_start, c_start = divmod(START_STATE, GRID_SIZE)
grid_map[r_start, c_start] = 3

cmap = ListedColormap(["#e3dcdc", "#45b89b", "#d06872", "#69aad8"])

fig, ax = plt.subplots(figsize=(8, 8))
ax.imshow(grid_map, cmap=cmap, vmin=0, vmax=3, origin="upper")

# Grid lines
for x in range(GRID_SIZE + 1):
    ax.axhline(x - 0.5, color="gray", linewidth=0.4)
    ax.axvline(x - 0.5, color="gray", linewidth=0.4)

# Annotate Start and Goal
# ax.text(c_start, r_start, "START", ha="center", va="center", fontsize=10, fontweight='bold', color="black")
# # Use the first goal state for simplicity
# r_goal, c_goal = divmod(GOAL_STATES[len(GOAL_STATES)//2], GRID_SIZE)
# ax.text(c_goal, r_goal, "GOAL", ha="center", va="center", fontsize=14, fontweight='bold', color="black")

# Annotate the bridge passage
# ax.annotate("bridge passage", xy=(9, 10), xytext=(12, 14),
#             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5),
#             fontsize=12, fontweight='bold', color="black",
#             bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

ax.set_xticks(range(GRID_SIZE))
ax.set_yticks(range(GRID_SIZE))
ax.tick_params(labelsize=10)

legend = [
    mpatches.Patch(color="#45b89b", label="Goal"),
    mpatches.Patch(color="#d06872", label="Lava"),
    mpatches.Patch(color="#e3dcdc", label="Safe"),
    mpatches.Patch(color="#69aad8", label="Start"),
]
ax.legend(handles=legend, loc="upper right", fontsize=14,
          framealpha=0.9, edgecolor="gray")

plt.tight_layout()
out = "bridge_crossing_env.pdf"
plt.savefig(out, format="pdf", dpi=150)
print(f"Saved → {out}")
plt.show()
