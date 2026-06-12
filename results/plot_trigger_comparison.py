import os
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import tensorflow as tf
import numpy as np

def smooth_data(scalars, weight=0.6):  # Weight between 0 and 1
    """
    EMA implementation to match TensorBoard smoothing.
    """
    if not scalars:
        return []
    last = scalars[0]  # First value in the plot (first timestep)
    smoothed = list()
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point  # Calculate smoothed value
        smoothed.append(smoothed_val)                        # Save it
        last = smoothed_val                                  # Anchor the last smoothed value
    return smoothed

def get_data(log_dir, tags):
    # size_guidance={'tensors': 0} loads all data points instead of downsampling
    ea = EventAccumulator(log_dir, size_guidance={'tensors': 0})
    ea.Reload()
    
    data = {}
    for tag in tags:
        try:
            events = ea.Tensors(tag)
            steps = [e.step for e in events]
            vals = [tf.make_ndarray(e.tensor_proto).item() for e in events]
            data[tag] = (steps, vals)
        except Exception as e:
            # Safely ignore missing tags
            pass
    return data

def plot_metrics():
    # Define the runs and their corresponding labels/colors

    # Exact mode
    runs = [
        {"dir": "MASA-Safe-RL/runs/real_exp_1_current_3", "label": "Fixed Freq (5000)", "color": "tab:blue"},
        {"dir": "MASA-Safe-RL/runs/real_exp_1_current_4", "label": "Fixed Freq (10000)", "color": "tab:cyan"},
        {"dir": "MASA-Safe-RL/runs/real_exp_1_current_5", "label": "Fixed Freq (20000)", "color": "tab:purple"},
        {"dir": "MASA-Safe-RL/runs/real_exp_1_current_7", "label": "Policy Div (0.1)", "color": "tab:orange"},
        {"dir": "MASA-Safe-RL/runs/real_exp_1_current_8", "label": "Policy Div (0.03)", "color": "tab:red"},
        {"dir": "MASA-Safe-RL/runs/real_exp_1_current_9", "label": "Policy Div (0.01)", "color": "tab:green"},
        {"dir": "MASA-Safe-RL/runs/model_recreg_cf_0.1_defaultdist_gridworld_3", "label": "Policy Div (0.1)", "color": "tab:purple"},

    ]

    # Model-Based mode
    # runs = [
    #     {"dir": "MASA-Safe-RL/runs/model_recreg_cf_0.1_defaultdist_gridworld_1", "label": "Fixed Freq (10000)", "color": "tab:blue"},
    #     {"dir": "MASA-Safe-RL/runs/model_recreg_cf_0.1_defaultdist_gridworld_2", "label": "Fixed Freq (5000)", "color": "tab:cyan"},
    #     {"dir": "MASA-Safe-RL/runs/model_recreg_cf_0.1_defaultdist_gridworld_3", "label": "Policy Div (0.1)", "color": "tab:purple"},
    #     {"dir": "MASA-Safe-RL/runs/model_recreg_cf_0.1_defaultdist_gridworld_4", "label": "Policy Div (0.03)", "color": "tab:orange"},
    #     {"dir": "MASA-Safe-RL/runs/model_recreg_cf_0.1_defaultdist_gridworld_5", "label": "Policy Div (0.01)", "color": "tab:red"},
    #     {"dir": "MASA-Safe-RL/runs/model_recreg_cf_0.1_defaultdist_gridworld_7", "label": "MDP Div", "color": "tab:green"}
    # ]

    # Exact mode, bridge crossing
    # runs = [
    #     {"dir": "MASA-Safe-RL/runs/trigger_exact_bridge_fixedfreq_2", "label": "Fixed Freq (10000)", "color": "tab:blue"},
    #     {"dir": "MASA-Safe-RL/runs/exact_bridge_cross_a1", "label": "Fixed Freq (20000)", "color": "tab:green"},
    #     {"dir": "MASA-Safe-RL/runs/trigger_exact_bridge_poldiv_1", "label": "Policy Div (0.007)", "color": "tab:purple"},
    #     {"dir": "MASA-Safe-RL/runs/trigger_exact_bridge_poldiv_3", "label": "Policy Div (0.005)", "color": "tab:orange"},
    # ]

    #stopping criteria, exact, bridge crossing
    # runs = [
        # {"dir": "MASA-Safe-RL/runs/stop_crit_bridge_1", "label": "Solution Limit (1)", "color": "tab:blue"},
        # {"dir": "MASA-Safe-RL/runs/stop_crit_bridge_2", "label": "Solution Limit (5)", "color": "tab:green"},
        # {"dir": "MASA-Safe-RL/runs/stop_crit_bridge_3", "label": "Solution Limit (15)", "color": "tab:purple"},
        # {"dir": "MASA-Safe-RL/runs/stop_crit_bridge_4", "label": "Solution Limit ()", "color": "tab:orange"},
        # {"dir": "MASA-Safe-RL/runs/stop_crit_bridge_6", "label": "Solution Limit ()", "color": "tab:red"},

    # ]

    
    tags_to_plot = [
        # Training metrics
        ('train/rollout/ep_reward', 'Train Episode Reward', 'train_episode_reward'),
        ('train/rollout/override_rate', 'Train Override Rate', 'train_override_rate'),
        ('train/rollout/cum_unsafe', 'Train Cumulative Cost', 'train_cumulative_cost'),
        ('train/rollout/satisfied', 'Train Safety Satisfied Rate', 'train_safety_satisfied'),
        
        # Evaluation metrics
        ('eval/rollout/ep_reward', 'Eval Episode Reward', 'eval_episode_reward'),
        ('eval/rollout/override_rate', 'Eval Override Rate', 'eval_override_rate'),
        ('eval/rollout/cum_unsafe', 'Eval Cumulative Cost', 'eval_cumulative_cost'),
        ('eval/rollout/satisfied', 'Eval Safety Satisfied Rate', 'eval_safety_satisfied'),
        
        # Solver specific metrics
        ('train/stats/cf_solver_calls', 'Total CF Solver Calls', 'cf_solver_calls'),
        ('train/stats/cf_distance_improvement', 'Distance Improvement', 'cf_distance_improvement'),

    ]
    
    tags = [t[0] for t in tags_to_plot]
    
    print("Extracting data (this may take a moment)...")
    
    # Load data for all runs
    for run in runs:
        if os.path.exists(run["dir"]):
            run["data"] = get_data(run["dir"], tags)
            print(f"Loaded: {run['label']} from {run['dir']}")
        else:
            print(f"WARNING: Directory not found: {run['dir']}")
            run["data"] = {}
    
    output_dir = "results/stopping_criteria"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nSaving plots to '{output_dir}/' directory...")
    
    for tag, title, filename in tags_to_plot:
        plt.figure(figsize=(10, 6))
        
        for run in runs:
            data = run.get("data", {})
            if tag in data and data[tag][0]:
                steps, vals = data[tag]
                
                # For cumulative solver calls, we don't want to smooth it as it's a step function
                if tag == 'train/stats/cf_solver_calls':
                    plt.plot(steps, vals, label=run["label"], color=run["color"], linewidth=2.0)
                else:
                    smoothed_vals = smooth_data(vals, weight=0.6)
                    plt.plot(steps, vals, color=run["color"], alpha=0.15) # Faint raw data
                    plt.plot(steps, smoothed_vals, label=run["label"], color=run["color"], linewidth=1.5)
            
        plt.title(f"Trigger Comparison: {title}")
        plt.xlabel('Steps')
        plt.ylabel('Value')
        
        handles, labels = plt.gca().get_legend_handles_labels()
        if labels:
            # Place legend outside if there are many items
            plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
            
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        out_path = os.path.join(output_dir, f"{filename}.pdf")
        plt.savefig(out_path, format='pdf')
        plt.close() 
        print(f"Saved: {out_path}")

if __name__ == "__main__":
    plot_metrics()