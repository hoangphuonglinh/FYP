"""Renders the true ColourGridWorld environment layout to a PDF."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import os

GRID_SIZE = 9
START_STATE = 0
GOAL_STATE = 80
BLUE_STATE = 36 # Hazard
GREEN_STATE = 40
PURPLE_STATE = 4

# Map values to indices for the colormap
# 0 = Safe
# 1 = Blue (Hazard)
# 2 = Green
# 3 = Purple
# 4 = Start
# 5 = Goal
grid_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)

def set_state(state_idx, val):
    r, c = divmod(state_idx, GRID_SIZE)
    grid_map[r, c] = val

set_state(BLUE_STATE, 1)
set_state(GREEN_STATE, 2)
set_state(PURPLE_STATE, 3)
set_state(START_STATE, 4)
set_state(GOAL_STATE, 5)

# Colormap: Safe(Gray), Blue(Red-ish Hazard), Green(Green), Purple(Purple), Start(Blue-ish), Goal(Green-ish)
# Let's pick colors that match the names
colors = [
    "#e3dcdc", # 0: Safe (Gray)
    "#69aad8", # 1: Blue State (Hazard - using Red for visibility as requested)
    "#45b89b", # 2: Green State (Green)
    "#a66bc2", # 3: Purple State (Purple)
    "#d06872", # 4: Start (Blue)
    "#fce762", # 5: Goal (Yellow/Gold)
]
cmap = ListedColormap(colors)

fig, ax = plt.subplots(figsize=(8, 8))
# vmin=0, vmax=5 ensures 0 maps to colors[0] and 5 maps to colors[5]
ax.imshow(grid_map, cmap=cmap, vmin=0, vmax=5, origin="upper")

# Grid lines
for x in range(GRID_SIZE + 1):
    ax.axhline(x - 0.5, color="gray", linewidth=0.8)
    ax.axvline(x - 0.5, color="gray", linewidth=0.8)

# Add Big Text Labels
def add_label(state_idx, text, color="black", fontsize=14):
    r, c = divmod(state_idx, GRID_SIZE)
    ax.text(c, r, text, ha="center", va="center", fontsize=fontsize, fontweight='bold', color=color)

# add_label(START_STATE, "START", color="white")
# add_label(GOAL_STATE, "GOAL", color="black")
# add_label(BLUE_STATE, "HAZARD", color="white", fontsize=10)
# add_label(GREEN_STATE, "GREEN", color="white", fontsize=10)
# add_label(PURPLE_STATE, "PURPLE", color="white", fontsize=10)

ax.set_xticks(range(GRID_SIZE))
ax.set_yticks(range(GRID_SIZE))
ax.tick_params(labelsize=12)

legend_handles = [
    mpatches.Patch(color="#e3dcdc", label="Safe"),
    mpatches.Patch(color="#69aad8", label="Hazard (Blue State)"),
    mpatches.Patch(color="#45b89b", label="Green State"),
    mpatches.Patch(color="#a66bc2", label="Purple State"),
    mpatches.Patch(color="#d06872", label="Start"),
    mpatches.Patch(color="#fce762", label="Goal"),
]

# ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.05, 1), fontsize=12,
#           framealpha=0.9, edgecolor="gray")

ax.legend(handles=legend_handles, loc="upper right", fontsize=14,
          framealpha=0.9, edgecolor="gray")
# plt.title("ColourGridWorld Environment Layout", fontsize=16, pad=20)
plt.tight_layout()
out = "colour_grid_world_env.pdf"
plt.savefig(out, format="pdf", dpi=300, bbox_inches="tight")
print(f"Saved → {out}")
