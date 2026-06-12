import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import os

# 1. Environment Dynamics
GRID_SIZE = 4
N_STATES = 16
N_ACTIONS = 4
START_STATE = 0
GOAL_STATE = 3
LAVA_STATES = [5, 6] # (2,2)=10, (2,3)=11

# Slipping probability
# 85% chance to go intended direction, 5% to slip into the 3 other directions
P_INTENDED = 0.85
P_SLIP = 0.15

P = np.zeros((N_STATES, N_ACTIONS, N_STATES))
# 0: Left, 1: Right, 2: Down, 3: Up
act_map = {0: (0, -1), 1: (0, 1), 2: (1, 0), 3: (-1, 0)}

for r in range(GRID_SIZE):
    for c in range(GRID_SIZE):
        s = r * GRID_SIZE + c
        if s in LAVA_STATES + [GOAL_STATE]:
            for a in range(N_ACTIONS):
                P[s, a, s] = 1.0 # Terminal states
            continue
            
        for a in range(N_ACTIONS):
            # intended
            intended_r = np.clip(r + act_map[a][0], 0, GRID_SIZE-1)
            intended_c = np.clip(c + act_map[a][1], 0, GRID_SIZE-1)
            s_prime_intended = intended_r * GRID_SIZE + intended_c
            P[s, a, s_prime_intended] += P_INTENDED
            
            # slip
            for slip_a in range(N_ACTIONS):
                if slip_a != a:
                    slip_r = np.clip(r + act_map[slip_a][0], 0, GRID_SIZE-1)
                    slip_c = np.clip(c + act_map[slip_a][1], 0, GRID_SIZE-1)
                    s_prime_slip = slip_r * GRID_SIZE + slip_c
                    P[s, a, s_prime_slip] += P_SLIP / 3.0

# 2. Value Iteration for Maximally Safe Backup Policy (B)
B = np.zeros((N_STATES, N_ACTIONS))
gamma = 0.9
cost_coef = 10.0

for _ in range(200):
    new_B = np.zeros_like(B)
    for s in range(N_STATES):
        for a in range(N_ACTIONS):
            val = 0
            for s_prime in range(N_STATES):
                prob = P[s, a, s_prime]
                if prob > 0:
                    cost = cost_coef if s_prime in LAVA_STATES else 0.0
                    term = 1.0 if s_prime in LAVA_STATES + [GOAL_STATE] else 0.0
                    val += prob * (-cost + (1 - term) * gamma * np.max(B[s_prime]))
            new_B[s, a] = val
    B = new_B

greedy_policy = np.argmax(B, axis=1)

# 3. Plotting
grid_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
for s in LAVA_STATES:
    r, c = divmod(s, GRID_SIZE)
    grid_map[r, c] = 1

r_s, c_s = divmod(START_STATE, GRID_SIZE)
grid_map[r_s, c_s] = 2

r_g, c_g = divmod(GOAL_STATE, GRID_SIZE)
grid_map[r_g, c_g] = 3

cmap = ListedColormap(["#f0f0f0", "#e63946", "#fce762", "#2a9d8f"])

fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(grid_map, cmap=cmap, vmin=0, vmax=3, origin="upper")

for x in range(GRID_SIZE + 1):
    ax.axhline(x - 0.5, color="gray", linewidth=1.5)
    ax.axvline(x - 0.5, color="gray", linewidth=1.5)

ax.text(c_s, r_s, "Start", ha="center", va="top", fontsize=10, fontweight='bold', color="black")
ax.text(c_g, r_g, "Goal", ha="center", va="center", fontsize=12, fontweight='bold', color="white")

for s in LAVA_STATES:
    r, c = divmod(s, GRID_SIZE)
    ax.text(c, r, "Lava", ha="center", va="center", fontsize=12, fontweight='bold', color="white")

# Add arrows for the policy
arrow_dx = {0: -0.35, 1: 0.35, 2: 0, 3: 0}
arrow_dy = {0: 0, 1: 0, 2: 0.35, 3: -0.35} # y increases downwards

for r in range(GRID_SIZE):
    for c in range(GRID_SIZE):
        s = r * GRID_SIZE + c
        if s in LAVA_STATES + [GOAL_STATE]:
            continue
            
        a = greedy_policy[s]
        dx = arrow_dx[a]
        dy = arrow_dy[a]
        
        # Center of the cell
        center_x = c
        # slightly offset y for start state so text doesn't overlap
        center_y = r + 0.15 if s == START_STATE else r
        
        ax.arrow(center_x - dx/2, center_y - dy/2, dx, dy, 
                 head_width=0.15, head_length=0.15, fc='black', ec='black', 
                 linewidth=2, zorder=10)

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
ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=11, framealpha=0.9, edgecolor="gray")

# plt.title("Maximally Safe Backup Policy ($P_{slip} = 10\%$)", pad=15, fontsize=14, fontweight='bold')
plt.tight_layout()

output_dir = "results"
out_path = os.path.join(output_dir, "example_4x4_backup_policy.pdf")
plt.savefig(out_path, format="pdf", dpi=300, bbox_inches="tight")
print(f"Successfully generated and saved plot to: {out_path}")