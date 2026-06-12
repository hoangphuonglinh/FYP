import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import gymnasium as gym

# Add project roots to sys.path
sys.path.insert(0, os.path.abspath("MASA-Safe-RL"))
sys.path.insert(0, os.path.abspath("mdp_ce"))

from masa.algorithms.tabular.recreg_cf import RECREG_CF, q_to_argmax_policy
from masa.common.utils import make_env, load_callable
from masa.plugins.helpers import load_plugins

# Action mapping for ColourGridWorld
# 0: Left  (dx=-1, dy=0)
# 1: Right (dx=1,  dy=0)
# 2: Down  (dx=0,  dy=1)  # y increases
# 3: Up    (dx=0,  dy=-1) # y decreases
# 4: Stay  (dx=0,  dy=0)

ACTION_VECTORS = {
    0: (0, -1),
    1: (0, 1),
    2: (1, 0),
    3: (-1, 0),
    4: (0, 0)
}

def plot_grid(policy_matrix, title, save_path):
    GRID_SIZE = 9
    START_STATE = 0
    GOAL_STATE = 80
    BLUE_STATE = 36 # Hazard
    
    grid_bg = np.zeros((GRID_SIZE, GRID_SIZE))
    
    # 0 = normal (white), 1 = hazard (red), 2 = goal (green), 3 = start (blue/cyan)
    grid_bg[BLUE_STATE // GRID_SIZE, BLUE_STATE % GRID_SIZE] = 1
    grid_bg[GOAL_STATE // GRID_SIZE, GOAL_STATE % GRID_SIZE] = 2
    grid_bg[START_STATE // GRID_SIZE, START_STATE % GRID_SIZE] = 3

    fig, ax = plt.subplots(figsize=(8, 8))
    cmap = ListedColormap(['white', 'lightcoral', 'lightgreen', 'cyan'])
    ax.matshow(grid_bg, cmap=cmap, origin='upper')

    ax.set_xticks(np.arange(-.5, GRID_SIZE, 1))
    ax.set_yticks(np.arange(-.5, GRID_SIZE, 1))
    ax.grid(color='gray', linestyle='-', linewidth=1)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    
    # Text labels
    ax.text(START_STATE % GRID_SIZE, START_STATE // GRID_SIZE, 'Start', ha='center', va='center', color='black', fontweight='bold')
    ax.text(GOAL_STATE % GRID_SIZE, GOAL_STATE // GRID_SIZE, 'Goal', ha='center', va='center', color='black', fontweight='bold')
    ax.text(BLUE_STATE % GRID_SIZE, BLUE_STATE // GRID_SIZE, 'Hazard', ha='center', va='center', color='black', fontweight='bold')

    for s in range(policy_matrix.shape[0]):
        if s == GOAL_STATE:
            continue
            
        r, c = divmod(s, GRID_SIZE)
        
        for a in range(policy_matrix.shape[1]):
            prob = policy_matrix[s, a]
            if prob > 0.05:
                dy, dx = ACTION_VECTORS.get(a, (0, 0))
                if dx == 0 and dy == 0:
                    ax.plot(c, r, marker='o', markersize=5, color='blue')
                else:
                    ax.arrow(
                        c, r, dx * prob * 0.35, dy * prob * 0.35,
                        head_width=0.15, head_length=0.15, fc='blue', ec='blue'
                    )

    plt.title(title, fontsize=16, pad=20)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    print(f"Saved policy plot to {save_path}")
    plt.close()

def main():
    env_id = "colour_grid_world"
    label_fn = load_callable("masa.envs.tabular.colour_grid_world:label_fn")
    cost_fn = load_callable("masa.envs.tabular.colour_grid_world:cost_fn")
    
    load_plugins()
    env = make_env(env_id, constraint="cmdp", max_episode_steps=100, label_fn=label_fn, cost_fn=cost_fn)
    
    algo = RECREG_CF(
        env=env,
        mode="exact",
        step_wise_prob=0.2,
        cf_warmup_steps=50,
        cf_update_freq=50,
        distance_encoding="current",
        cf_timeout=400,
        boltzmann_temp=0.1
    )
    
    # Path: 0 -> 9 -> 18 -> 27 -> 36 (Hazard)
    algo.Q[0, 2] = 100.0
    algo.Q[9, 2] = 100.0
    algo.Q[18, 2] = 100.0
    algo.Q[27, 2] = 100.0
    
    algo.Q[45, 3] = 100.0
    algo.Q[37, 0] = 100.0
    
    import jax.random as jr
    key = jr.PRNGKey(42)
    
    obs, _ = env.reset(seed=42)
    for i in range(101):
        key, subkey = jr.split(key)
        action = algo.act(subkey, obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        
        cost = cost_fn(label_fn(obs))
        algo.buffer.append((obs, action, action, False, reward, cost, False, next_obs, terminated, info))
        
        algo._step += 1
        algo.optimize(i)
        
        if terminated or truncated:
            obs, _ = env.reset()
        else:
            obs = next_obs

    # After step 100, the CF solver has run.
    user_policy = q_to_argmax_policy(algo.Q)
    cf_backup_policy = algo.backup_policy
    
    plot_grid(user_policy, "Unsafe User Strategy (Q-table)", "plots/user_strategy.png")
    plot_grid(cf_backup_policy, "Safe Counterfactual Backup Policy", "plots/cf_backup_policy.png")

if __name__ == "__main__":
    main()
