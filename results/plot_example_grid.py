import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import os

# Configuration for the 4x4 Example Grid
GRID_SIZE = 4
START_STATE = (0, 0)
GOAL_STATE = (0, 3)
LAVA_STATES = [(1, 1), (1, 2)]

# Build a 2-D colour map: 
# 0 = Safe (Light Gray)
# 1 = Lava (Red)
# 2 = Start (Yellow)
# 3 = Goal (Green)
grid_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)

# Set Lava
for r, c in LAVA_STATES:
    grid_map[r, c] = 1

# Set Start and Goal
grid_map[START_STATE[0], START_STATE[1]] = 2
grid_map[GOAL_STATE[0], GOAL_STATE[1]] = 3

# Colors: Safe, Lava, Start, Goal
cmap = ListedColormap(["#f0f0f0", "#e63946", "#fce762", "#2a9d8f"])

fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(grid_map, cmap=cmap, vmin=0, vmax=3, origin="upper")

# Grid lines
for x in range(GRID_SIZE + 1):
    ax.axhline(x - 0.5, color="gray", linewidth=1.5)
    ax.axvline(x - 0.5, color="gray", linewidth=1.5)

# Add text labels for clarity
ax.text(START_STATE[1], START_STATE[0], "Start", ha="center", va="center", fontsize=12, fontweight='bold', color="black")
ax.text(GOAL_STATE[1], GOAL_STATE[0], "Goal", ha="center", va="center", fontsize=12, fontweight='bold', color="white")

for r, c in LAVA_STATES:
    ax.text(c, r, "Lava", ha="center", va="center", fontsize=12, fontweight='bold', color="white")

# Add coordinate labels to the axes (0, 1, 2, 3)
ax.set_xticks(range(GRID_SIZE))
ax.set_yticks(range(GRID_SIZE))
ax.set_xticklabels([str(i) for i in range(GRID_SIZE)])
ax.set_yticklabels([str(i) for i in range(GRID_SIZE)])
ax.tick_params(labelsize=12)

# Optional: Add cell numbers (0 to 15) in the corner of each cell
# for r in range(GRID_SIZE):
#     for c in range(GRID_SIZE):
#         state_num = r * GRID_SIZE + c
#         ax.text(c - 0.4, r - 0.3, str(state_num), ha="left", va="top", fontsize=9, color="gray")

# Custom Legend
legend = [
    mpatches.Patch(color="#f0f0f0", label="Safe State"),
    mpatches.Patch(color="#e63946", label="Hazard (Lava)"),
    mpatches.Patch(color="#fce762", label="Start State"),
    mpatches.Patch(color="#2a9d8f", label="Goal State"),
]
ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=11, framealpha=0.9, edgecolor="gray")

# plt.title("Example 4x4 Grid World Environment", pad=15, fontsize=14, fontweight='bold')
plt.tight_layout()

# Save the plot
output_dir = "results"
os.makedirs(output_dir, exist_ok=True)
out_path = os.path.join(output_dir, "example_4x4_grid.pdf")
plt.savefig(out_path, format="pdf", dpi=300, bbox_inches="tight")
print(f"Successfully generated and saved plot to: {out_path}")
