"""Renders the MiniPacman environment layout to a PDF."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import os

# From masa/envs/tabular/mini_pacman.py
STANDARD_MAP = np.array([
    [1,1,1,1,1,1,1,1,1,1],
    [1,0,0,0,0,0,0,0,0,1],
    [1,0,1,1,1,1,1,1,0,1],
    [1,0,0,0,0,0,0,0,0,1],
    [1,0,1,1,1,1,0,1,0,1],
    [1,0,1,0,0,0,0,1,0,1],
    [1,1,1,1,1,1,1,1,0,1]
])

# Note: Coordinates in the file are given as (x, y) where x is column, y is row.
FOOD_X, FOOD_Y = 7, 3
AGENT_START_X, AGENT_START_Y = 4, 1
GHOST_START_X, GHOST_START_Y = 3, 5
AGENT_TERM_X, AGENT_TERM_Y = 8, 6

N_ROWS, N_COLS = STANDARD_MAP.shape

# Map values for colors:
# 0 = Corridor (Safe)
# 1 = Wall
# 2 = Agent Start
# 3 = Ghost Start (Hazard)
# 4 = Food (Goal)
# 5 = Terminal State

grid_map = np.copy(STANDARD_MAP)

# Add special states
grid_map[AGENT_START_Y, AGENT_START_X] = 2
grid_map[GHOST_START_Y, GHOST_START_X] = 3
grid_map[FOOD_Y, FOOD_X] = 4
grid_map[AGENT_TERM_Y, AGENT_TERM_X] = 5

# Colormap: Corridor(Light Gray), Wall(Dark Gray), Agent(Blue), Ghost(Red), Food(Green), Term(Purple)
colors = [
    "#bdb7b7", # 0: Corridor
    "#474343", # 1: Wall
    "#69aad8", # 2: Agent Start
    "#e63946", # 3: Ghost Start
    "#45b89b", # 4: Food
    "#a66bc2", # 5: Terminal
]
cmap = ListedColormap(colors)

fig, ax = plt.subplots(figsize=(10, 7))
ax.imshow(grid_map, cmap=cmap, vmin=0, vmax=5, origin="upper")

# Grid lines
for x in range(N_ROWS + 1):
    ax.axhline(x - 0.5, color="white", linewidth=1.5)
for y in range(N_COLS + 1):
    ax.axvline(y - 0.5, color="white", linewidth=1.5)

# Add Text Labels
def add_label(r, c, text, color="white", fontsize=10):
    ax.text(c, r, text, ha="center", va="center", fontsize=fontsize, fontweight='bold', color=color)

# add_label(AGENT_START_Y, AGENT_START_X, "AGENT", color="black")
# add_label(GHOST_START_Y, GHOST_START_X, "GHOST", color="white")
# add_label(FOOD_Y, FOOD_X, "FOOD", color="white")
# add_label(AGENT_TERM_Y, AGENT_TERM_X, "TERM", color="white")

ax.set_xticks(range(N_COLS))
ax.set_yticks(range(N_ROWS))
ax.tick_params(labelsize=12)

legend_handles = [
    mpatches.Patch(color="#bdb7b7", label="Corridor"),
    mpatches.Patch(color="#474343", label="Wall"),
    mpatches.Patch(color="#69aad8", label="Agent Start"),
    mpatches.Patch(color="#e63946", label="Ghost Start"),
    mpatches.Patch(color="#45b89b", label="Food (Reward=1)"),
    mpatches.Patch(color="#a66bc2", label="Exit"),
]

ax.legend(handles=legend_handles, loc="upper right", bbox_to_anchor=(1.35, 1), fontsize=13,
          framealpha=0.9, edgecolor="gray")

# plt.title("MiniPacman Environment Layout", fontsize=16, pad=20)
plt.tight_layout()

output_dir = "results"
os.makedirs(output_dir, exist_ok=True)
out_path = os.path.join(output_dir, "mini_pacman_env.pdf")
plt.savefig(out_path, format="pdf", dpi=300, bbox_inches="tight")
print(f"Saved → {out_path}")
