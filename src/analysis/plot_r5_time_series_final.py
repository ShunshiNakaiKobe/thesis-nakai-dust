
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
import sys

# Constants
E_CHARGE = 1.60217663e-19
RESULTS_DIR = "/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation/results"
OUTPUT_DIR = "/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation/production/analysis"

# Normalization
X_UPSTREAM = 64.0
DEBYE_LENGTH = 2.25

def plot_r5_final():
    filename = "feedback_long_r5.00um_s0.npz"
    filepath = os.path.join(RESULTS_DIR, filename)
    
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    # Load Result
    data = np.load(filepath)
    t = data['time']
    x = data['x']
    q = data['q'] / E_CHARGE
    
    # Japanese Font
    font_path = '/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc'
    if not os.path.exists(font_path):
        font_path = '/usr/share/fonts/google-noto-cjk/NotoSerifCJK-Regular.ttc'
    prop = fm.FontProperties(fname=font_path)
    
    # Plotting
    # Maintain aspect ratio/size roughly, maybe adjust if fonts are huge
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    
    # 1. Trajectory (Position X)
    x_norm = (x - X_UPSTREAM) / DEBYE_LENGTH
    
    axes[0].plot(t, x_norm, color='blue', linewidth=2, label='位置')
    axes[0].set_ylabel('x [$/ \lambda_D$]', fontproperties=prop, fontsize=24)
    axes[0].set_title('下流側ダストの位置変化', fontproperties=prop, fontsize=28)
    axes[0].tick_params(axis='both', labelsize=20)
    axes[0].grid(True)
    
    # Legend
    # axes[0].legend(prop=fm.FontProperties(fname=font_path, size=20), loc='upper right')
    
    # 2. Charge
    axes[1].plot(t, q, color='green', linewidth=2, label='電荷量')
    axes[1].set_xlabel('時間 [s]', fontproperties=prop, fontsize=24)
    axes[1].set_ylabel('電荷量 [e]', fontproperties=prop, fontsize=24)
    axes[1].set_title('電荷量の時間変化', fontproperties=prop, fontsize=28)
    axes[1].tick_params(axis='both', labelsize=20)
    axes[1].grid(True)
    
    # Legend (Charge plot usually doesn't need legend if label is clear in title/axis, but adding for consistency)
    # axes[1].legend(prop=fm.FontProperties(fname=font_path, size=20), loc='upper right')
    
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "detailed_r5_time_series_final.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")

if __name__ == "__main__":
    # Global font size update for ticks if not handled by tick_params
    plt.rcParams.update({'font.size': 20}) 
    plot_r5_final()
