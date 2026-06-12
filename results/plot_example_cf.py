import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import os

GRID_SIZE = 4
START_STATE = (0, 0)
GOAL_STATE = (0, 3)
LAVA_STATES = [(1, 1), (1, 2)]

# 0: Left, 1: Right, 2: Down, 3: Up
# Helper to quickly create policies
def make_policy(directions):
    policy = np.zeros(GRID_SIZE * GRID_SIZE, dtype=int)
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            policy[r * GRID_SIZE + c] = directions[r][c]
    return policy

# 1. The Naive User Task Policy (Q)
# The agent just wants to get to the bottom right as fast as possible.
# It ignores the lava completely.
q_dirs = [
    [1, 2, 2, 2], # R R R D
    [2, 1, 2, 2], # R R D D
    [1, 2, 1, 2], # R R LAVA LAVA
    [3, 1, 1, 0]  # R R R GOAL
]
q_policy = make_policy(q_dirs)

# 2. The Counterfactual Strategy (CF)
# The solver tries to match Q, but must route around the lava safely.
# If slip probability is 15%, walking directly next to the lava is too dangerous.
# It must take the outer top/left edge.
cf_dirs = [
    [1, 1, 1, 1], # R R R R (Takes the top route to avoid passing next to lava below)
    [2, 1, 2, 2], # R R D D
    [1, 2, 1, 2], # R R LAVA LAVA
    [3, 1, 1, 0]  # R R R GOAL
]
cf_policy = make_policy(cf_dirs)

def plot_grid_policy(policy, title, filename):
    grid_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
    for r, c in LAVA_STATES:
        grid_map[r, c] = 1
    grid_map[START_STATE[0], START_STATE[1]] = 2
    grid_map[GOAL_STATE[0], GOAL_STATE[1]] = 3

    cmap = ListedColormap(["#f0f0f0", "#e63946", "#fce762", "#2a9d8f"])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(grid_map, cmap=cmap, vmin=0, vmax=3, origin="upper")

    for x in range(GRID_SIZE + 1):
        ax.axhline(x - 0.5, color="gray", linewidth=1.5)
        ax.axvline(x - 0.5, color="gray", linewidth=1.5)

    ax.text(START_STATE[1], START_STATE[0], "Start", ha="center", va="top", fontsize=10, fontweight='bold', color="black")
    ax.text(GOAL_STATE[1], GOAL_STATE[0], "Goal", ha="center", va="center", fontsize=12, fontweight='bold', color="white")

    for r, c in LAVA_STATES:
        ax.text(c, r, "Lava", ha="center", va="center", fontsize=12, fontweight='bold', color="white")

    arrow_dx = {0: -0.35, 1: 0.35, 2: 0, 3: 0}
    arrow_dy = {0: 0, 1: 0, 2: 0.35, 3: -0.35}

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            s = r * GRID_SIZE + c
            if (r, c) in LAVA_STATES or (r, c) == GOAL_STATE:
                continue
                
            a = policy[s]
            dx = arrow_dx[a]
            dy = arrow_dy[a]
            
            center_y = r + 0.15 if s == 0 else r
            
            # Highlight changed actions in blue for the CF plot
            if filename == "example_4x4_cf_policy.pdf" and policy[s] != q_policy[s]:
                color = "#4b8bf5" # Blue for changed
                width = 3
            else:
                color = "black"
                width = 2
            
            ax.arrow(c - dx/2, center_y - dy/2, dx, dy, 
                     head_width=0.15, head_length=0.15, fc=color, ec=color, 
                     linewidth=width, zorder=10)

    ax.set_xticks(range(GRID_SIZE))
    ax.set_yticks(range(GRID_SIZE))
    ax.set_xticklabels([str(i) for i in range(GRID_SIZE)])
    ax.set_yticklabels([str(i) for i in range(GRID_SIZE)])
    ax.tick_params(labelsize=12)

    legend = [
        mpatches.Patch(color="#f0f0f0", label="Safe State"),
        mpatches.Patch(color="#e63946", label="Hazard (Lava)"),
        mpatches.Patch(color="#fce762", label="Start State"),
        mpatches.Patch(color="#2a9d8f", label="Goal State"),
    ]
    if filename == "example_4x4_cf_policy.pdf":
        legend.append(mpatches.Patch(color="#4b8bf5", label="Modified Action (CF)"))

    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=11, framealpha=0.9, edgecolor="gray")

    # plt.title(title, pad=15, fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_dir = "results"
    out_path = os.path.join(output_dir, filename)
    plt.savefig(out_path, format="pdf", dpi=300, bbox_inches="tight")
    print(f"Successfully generated and saved plot to: {out_path}")

plot_grid_policy(q_policy, "Naive User Task Policy ($Q$)", "example_4x4_task_policy.pdf")
plot_grid_policy(cf_policy, "Optimized Counterfactual Strategy ($CF$)", "example_4x4_cf_policy.pdf")
