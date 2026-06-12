import os
import glob
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def get_run_duration(log_dir):
    """
    Calculates the total wall-clock time of a run by finding the difference 
    between the first and last recorded events in the TensorBoard logs.
    """
    # If the user passed a specific file
    if os.path.isfile(log_dir):
        files = [log_dir]
    # If the user passed a directory, find the newest tfevents file
    else:
        files = glob.glob(os.path.join(log_dir, "events.out.tfevents.*"))
        if not files:
            print(f"Warning: No tfevents found in {log_dir}")
            return 0.0
        # Sort by modification time to get the latest run in the folder
        files.sort(key=os.path.getmtime)
        files = [files[-1]]
    
    event_file = files[0]
    
    # Load the events
    ea = EventAccumulator(event_file)
    ea.Reload()
    
    # Extract timestamps from all available scalar tags
    all_wall_times = []
    
    # Try finding tensors first (new format)
    if hasattr(ea, 'Tags') and 'tensors' in ea.Tags():
        for tag in ea.Tags()['tensors']:
            try:
                events = ea.Tensors(tag)
                for e in events:
                    all_wall_times.append(e.wall_time)
            except Exception:
                pass
                
    # Fallback to scalars (old format)
    if hasattr(ea, 'Tags') and 'scalars' in ea.Tags():
        for tag in ea.Tags()['scalars']:
            try:
                events = ea.Scalars(tag)
                for e in events:
                    all_wall_times.append(e.wall_time)
            except Exception:
                pass

    if not all_wall_times:
        print(f"Warning: No events with wall_time found in {event_file}")
        return 0.0
        
    # Calculate total duration in seconds
    min_time = min(all_wall_times)
    max_time = max(all_wall_times)
    
    duration_seconds = max_time - min_time
    duration_minutes = duration_seconds / 60.0
    
    return duration_minutes

def plot_training_times():
    
    # 1. Define the runs you want to compare
    # You can customize these lists for the different environments!
    


    #     log_dir_recreg = "MASA-Safe-RL/runs/exact_recreg_0.1_defaultdist_gridworld_1"
    # log_dir_recreg_cf = "MASA-Safe-RL/runs/exact_recreg_cf_0.1_defaultdist_gridworld_1"
    # log_dir_qlearning = "MASA-Safe-RL/runs/qlearning_baseline_gridworld_2"
    # log_dir_qlearning_lambda = "MASA-Safe-RL/runs/qlearning_lambda_baseline_gridworld"
    # log_dir_sem = "MASA-Safe-RL/runs/sem_baseline_gridworld"

    
    # log_dir_recreg_mb = "MASA-Safe-RL/runs/mb_recreg_gridw_2"
    # log_dir_recreg_cf_mb = "MASA-Safe-RL/runs/mb_recregcf_gridw_1"

    
    # bridge_crossing
    # log_dir_recreg = "MASA-Safe-RL/runs/exact_recreg_bridge_1"
    # log_dir_recreg_cf = "MASA-Safe-RL/runs/exact_bridge_cross_a1"
    # log_dir_qlearning = "MASA-Safe-RL/runs/qlearning_bridge"
    # log_dir_qlearning_lambda = "MASA-Safe-RL/runs/qlearning_lambda"
    # log_dir_sem = "MASA-Safe-RL/runs/sem_bridge"

    # log_dir_recreg_mb = "MASA-Safe-RL/runs/model_based_recreg_bridge_3"
    # log_dir_recreg_cf_mb = "MASA-Safe-RL/runs/mb_bridge_cross_12"


    # pacman
    log_dir_recreg = "MASA-Safe-RL/runs/exact_pacman_recreg_1"
    log_dir_recreg_cf = "MASA-Safe-RL/runs/exact_pacman_recreg_cf_1"
    log_dir_qlearning = "MASA-Safe-RL/runs/qlearn_pacman_1"
    log_dir_qlearning_lambda = "MASA-Safe-RL/runs/qlearn_lambda_pacman_1"
    log_dir_sem = "MASA-Safe-RL/runs/sem_pacman_1"

    log_dir_recreg_mb = "MASA-Safe-RL/runs/mb_pacman_recreg_2"
    log_dir_recreg_cf_mb = "MASA-Safe-RL/runs/mb_pacman_recreg_cf_1"

    runs = [
        {"dir": log_dir_recreg, "label": "RecReg Exact", "color": "tab:blue"},
        {"dir": log_dir_recreg_cf, "label": "RecReg-CF Exact", "color": "tab:cyan"},
        {"dir": log_dir_qlearning, "label": "Q learning", "color": "tab:purple"},
        {"dir": log_dir_qlearning_lambda, "label": "Q learning Lambda", "color": "tab:orange"},
        {"dir": log_dir_sem, "label": "SEM", "color": "tab:red"},
        {"dir": log_dir_recreg_mb, "label": "RecReg MB", "color": "tab:pink"},
        {"dir": log_dir_recreg_cf_mb, "label": "RecReg-CF MB", "color": "tab:green"},

    ]
    
    labels = []
    durations = []
    colors = []
    
    print("Calculating training times (this may take a moment)...")
    for run in runs:
        if os.path.exists(run["dir"]):
            dur = get_run_duration(run["dir"])
            labels.append(run["label"])
            durations.append(dur)
            colors.append(run["color"])
            print(f"{run['label']}: {dur:.2f} minutes")
        else:
            print(f"Skipping {run['label']}, directory not found.")

    if not durations:
        print("No data found to plot!")
        return

    # 2. Create the Bar Chart
    plt.figure(figsize=(10, 6))
    
    # Create bars
    bars = plt.bar(labels, durations, color=colors, edgecolor='black', alpha=0.8)
    
    # Add the text value on top of each bar
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + (max(durations)*0.02), 
                 f'{yval:.1f}m', ha='center', va='bottom', fontweight='bold')

    plt.title('Total Training Time Comparison (Bridge Crossing - Exact Mode)', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('Wall-clock Time (Minutes)', fontsize=12)
    plt.xlabel('Trigger Mode', fontsize=12)
    
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    
    # 3. Save the plot
    output_dir = "results/runtime"
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "training_time_comparison_pacman.pdf")
    
    plt.savefig(out_path, format='pdf', dpi=300)
    print(f"\nSaved plot to: {out_path}")

if __name__ == "__main__":
    plot_training_times()
