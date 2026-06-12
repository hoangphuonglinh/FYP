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
            # Safely ignore missing tags since some runs (like q-learning) might not have override_rate
            pass
    return data

def plot_metrics():
    # gridworld
    # log_dir_recreg = "MASA-Safe-RL/runs/exact_recreg_0.1_defaultdist_gridworld_1"
    # log_dir_recreg_cf = "MASA-Safe-RL/runs/exact_recreg_cf_0.1_defaultdist_gridworld_1"
    # log_dir_qlearning = "MASA-Safe-RL/runs/qlearning_baseline_gridworld_2"
    # log_dir_qlearning_lambda = "MASA-Safe-RL/runs/qlearning_lambda_baseline_gridworld"
    # log_dir_sem = "MASA-Safe-RL/runs/sem_baseline_gridworld"

    
    # log_dir_recreg_mb = "MASA-Safe-RL/runs/mb_recreg_gridw_2"
    # log_dir_recreg_cf_mb = "MASA-Safe-RL/runs/mb_recregcf_gridw_1"



    # bridge_crossing
    log_dir_recreg = "MASA-Safe-RL/runs/exact_recreg_bridge_1"
    log_dir_recreg_cf = "MASA-Safe-RL/runs/exact_bridge_cross_a1"
    log_dir_qlearning = "MASA-Safe-RL/runs/qlearning_bridge"
    log_dir_qlearning_lambda = "MASA-Safe-RL/runs/qlearning_lambda"
    log_dir_sem = "MASA-Safe-RL/runs/sem_bridge"

    log_dir_recreg_mb = "MASA-Safe-RL/runs/model_based_recreg_bridge_3"
    log_dir_recreg_cf_mb = "MASA-Safe-RL/runs/mb_bridge_cross_15/events.out.tfevents.1781125762.LINH.63160.0.v2"


    # pacman
    # log_dir_recreg = "MASA-Safe-RL/runs/exact_pacman_recreg_1"
    # log_dir_recreg_cf = "MASA-Safe-RL/runs/exact_pacman_recreg_cf_1"
    # log_dir_qlearning = "MASA-Safe-RL/runs/qlearn_pacman_1"
    # log_dir_qlearning_lambda = "MASA-Safe-RL/runs/qlearn_lambda_pacman_1"
    # log_dir_sem = "MASA-Safe-RL/runs/sem_pacman_1"

    # log_dir_recreg_mb = "MASA-Safe-RL/runs/mb_pacman_recreg_2"
    # log_dir_recreg_cf_mb = "MASA-Safe-RL/runs/mb_pacman_recreg_cf_1"


    tags_to_plot = [
        # Training metrics
        ('train/rollout/ep_reward', 'Episode Reward', 'train_episode_reward'),
        ('train/rollout/override_rate', 'Override Rate', 'train_override_rate'),
        ('train/rollout/cum_unsafe', 'Cumulative Cost', 'train_cumulative_cost'),
        ('train/rollout/satisfied', 'Safety Satisfied Rate', 'train_safety_satisfied'),
        
        # Evaluation metrics
        ('eval/rollout/ep_reward', 'Episode Reward', 'eval_episode_reward'),
        ('eval/rollout/override_rate', 'Override Rate', 'eval_override_rate'),
        ('eval/rollout/cum_unsafe', 'Cumulative Cost', 'eval_cumulative_cost'),
        ('eval/rollout/satisfied', 'Safety Satisfied Rate', 'eval_safety_satisfied')
    ]
    
    tags = [t[0] for t in tags_to_plot]
    
    print("Extracting data (this may take a moment)...")
    data_recreg = get_data(log_dir_recreg, tags)
    data_recreg_cf = get_data(log_dir_recreg_cf, tags)
    data_qlearning = get_data(log_dir_qlearning, tags)
    data_qlearning_lambda = get_data(log_dir_qlearning_lambda, tags)
    data_sem = get_data(log_dir_sem, tags)

    data_recreg_mb = get_data(log_dir_recreg_mb, tags)
    data_recreg_cf_mb = get_data(log_dir_recreg_cf_mb, tags)


    output_dir = "results/pacman"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Saving plots to '{output_dir}/' directory...")
    
    for tag, title, filename in tags_to_plot:
        plt.figure(figsize=(8, 6))
        
        # Plot Q-learning Baseline if available (it won't have override_rate)
        if tag in data_qlearning and data_qlearning[tag][0]:
            steps, vals = data_qlearning[tag]
            smoothed_vals = smooth_data(vals, weight=0.6)
            plt.plot(steps, vals, color='tab:green', alpha=0.2)
            plt.plot(steps, smoothed_vals, label='Q-Learning (Unshielded)', color='tab:green', linewidth=1.5)
            
        if tag in data_qlearning_lambda and data_qlearning_lambda[tag][0]:
            steps, vals = data_qlearning_lambda[tag]
            smoothed_vals = smooth_data(vals, weight=0.6)
            plt.plot(steps, vals, color='tab:purple', alpha=0.2)
            plt.plot(steps, smoothed_vals, label='Q-Learning Lagrangian', color='tab:purple', linewidth=1.5)
            
        if tag in data_sem and data_sem[tag][0]:
            steps, vals = data_sem[tag]
            smoothed_vals = smooth_data(vals, weight=0.6)
            plt.plot(steps, vals, color='tab:red', alpha=0.2)
            plt.plot(steps, smoothed_vals, label='SEM', color='tab:red', linewidth=1.5)
            

        if tag in data_recreg and data_recreg[tag][0]:
            steps, vals = data_recreg[tag]
            smoothed_vals = smooth_data(vals, weight=0.6)
            plt.plot(steps, vals, color='tab:blue', alpha=0.2)
            plt.plot(steps, smoothed_vals, label='Exact RecReg (Baseline Shield)', color='tab:blue', linewidth=1.5)
            
        if tag in data_recreg_cf and data_recreg_cf[tag][0]:
            steps, vals = data_recreg_cf[tag]
            smoothed_vals = smooth_data(vals, weight=0.6)
            plt.plot(steps, vals, color='tab:orange', alpha=0.2)
            plt.plot(steps, smoothed_vals, label='Exact Shield-CF (Extended Shield)', color='tab:orange', linewidth=1.5)

        if tag in data_recreg_mb and data_recreg_mb[tag][0]:
            steps, vals = data_recreg_mb[tag]
            smoothed_vals = smooth_data(vals, weight=0.6)
            plt.plot(steps, vals, color='tab:pink', alpha=0.2)
            plt.plot(steps, smoothed_vals, label='Model-Based RecReg (Baseline Shield)', color='tab:pink', linewidth=2)
            
        if tag in data_recreg_cf_mb and data_recreg_cf_mb[tag][0]:
            steps, vals = data_recreg_cf_mb[tag]
            smoothed_vals = smooth_data(vals, weight=0.6)
            plt.plot(steps, vals, color='tab:cyan', alpha=0.2)
            plt.plot(steps, smoothed_vals, label='Model-Based Shield-CF (Extended Shield)', color='tab:cyan', linewidth=1.5)
            

        plt.title(title)
        plt.xlabel('Steps')
        plt.ylabel('Value')
        
        # Only show legend if we plotted something
        handles, labels = plt.gca().get_legend_handles_labels()
        if labels:
            plt.legend()
            
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        out_path = os.path.join(output_dir, f"{filename}.pdf")
        plt.savefig(out_path, format='pdf')
        plt.close() # Close figure to free memory
        print(f"Saved: {out_path}")

if __name__ == "__main__":
    plot_metrics()