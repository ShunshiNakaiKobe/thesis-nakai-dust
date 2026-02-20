
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import matplotlib.font_manager as fm
import os
import sys
from scipy.interpolate import interp1d
from scipy.optimize import brentq

# Constants
E_CHARGE = 1.60217663e-19
EPSILON_0 = 8.8541878e-12
FIXED_CHARGE_DENSITY = -8.010884e-10 
FIXED_POS_M_X = 64.0
FIXED_POS_M_Z = 15.5
RESULTS_DIR = "/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation/results"
FIELDS_PATH = "/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation/data/fields.npz"
OUTPUT_DIR = "/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation/production/analysis"
LIMIT_TIME = 50.0

# Normalization
X_UPSTREAM = 64.0
DEBYE_LENGTH = 2.25

# Physics for Floating Potential
Me = 9.109e-31
Mi = 1.67e-27
Te_eV = 13.0
Ti_eV = 1.0
kTe = Te_eV * E_CHARGE
kTi = Ti_eV * E_CHARGE
V_THE = np.sqrt(8.0 * kTe / (np.pi * Me))
V_THI = np.sqrt(8.0 * kTi / (np.pi * Mi))

def calc_current_balance(phi, ne, ni):
    term_e = E_CHARGE * phi / kTe
    term_i = E_CHARGE * phi / kTi
    C_e = np.pi * E_CHARGE * ne * V_THE
    C_i = np.pi * E_CHARGE * ni * V_THI
    
    if phi < 0:
        Ie = -C_e * np.exp(term_e)
        Ii = C_i * (1.0 - term_i)
    else:
        Ie = -C_e * (1.0 + term_e)
        Ii = C_i * np.exp(-term_i)
    return Ie + Ii

def get_floating_potential(ne, ni):
    if ne <= 0 or ni <= 0: return np.nan
    low, high = -2000.0, 0.0
    f_low = calc_current_balance(low, ne, ni)
    f_high = calc_current_balance(high, ne, ni)
    
    if np.isnan(f_low) or np.isnan(f_high): return np.nan
    
    if f_low * f_high > 0:
        if f_high < 0 and f_low < 0:
             low = -10000.0
             f_low = calc_current_balance(low, ne, ni)
        elif f_high > 0:
             return 0.0
             
    if f_low * f_high > 0: return np.nan
        
    try:
        phi_f = brentq(calc_current_balance, low, high, args=(ne, ni))
    except ValueError:
        phi_f = np.nan
    return phi_f

def load_fields():
    fdata = np.load(FIELDS_PATH)
    phi_map = fdata['phi']
    x_grid = fdata['x_grid']
    z_grid = fdata['z_grid']
    return phi_map, x_grid, z_grid

def animate_particle(filename, time_range, output_filename, title_suffix=""):
    filepath = os.path.join(RESULTS_DIR, filename)
    
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    # Load Data
    data = np.load(filepath)
    t = data['time']
    x = data['x']
    q = data['q'] / E_CHARGE
    
    # Check range
    if len(t) == 0: return
    
    t_start, t_end = time_range
    # Adjust range if simpler
    if t_start is None: t_start = t[0]
    if t_end is None: t_end = t[-1]
    
    # If range implies "Last 50s", calculate dynamic start
    if time_range[0] == 'LAST_50':
        t_end_real = t[-1]
        t_start_real = max(0, t_end_real - 50.0)
        t_start, t_end = t_start_real, t_end_real
    elif time_range[1] == 'FIRST_50':
         t_start, t_end = 0.0, 50.0
    
    print(f"Animating {filename}: {t_start:.1f}s to {t_end:.1f}s")
    
    mask = (t >= t_start) & (t <= t_end)
    t_plot = t[mask]
    x_plot = x[mask]
    q_plot = q[mask]
    
    if len(t_plot) < 2:
        print("Not enough data points.")
        return
        
    # Interpolate Data for Smooth Animation (Slower)
    # Target: 20s animation. 20fps -> 400 frames.
    n_frames = 400
    t_anim = np.linspace(t_plot[0], t_plot[-1], n_frames)
    
    # Interpolation functions (Quadratic)
    f_x = interp1d(t_plot, x_plot, kind='quadratic')
    x_anim = f_x(t_anim)
    
    x_norm_anim = (x_anim - X_UPSTREAM) / DEBYE_LENGTH
    
    # Load Fields and Calculate 1D Profile
    phi_map, x_grid, z_grid = load_fields()
    
    # Find Z index for Z=15.5
    idx_z = int(round((FIXED_POS_M_Z - z_grid[0]) / (z_grid[1] - z_grid[0])))
    phi_1d_bg = phi_map[idx_z, :] # Background Plasma Potential
    
    # Calculate Source Potential (User Formula)
    dist_1d = np.abs(x_grid - FIXED_POS_M_X)
    dist_1d[dist_1d < 1e-9] = 1e-9 # Avoid singularity
    
    R_REF = 15.5
    CHARGE_VAL = FIXED_CHARGE_DENSITY
    
    # Raw Potential
    phi_fixed_raw = -(CHARGE_VAL / (2.0 * np.pi * EPSILON_0)) * np.log(dist_1d / R_REF)
    
    # Offset Calculation (User Formula)
    dist_r = np.sqrt(FIXED_POS_M_X**2 + FIXED_POS_M_Z**2)
    ref_val = -(CHARGE_VAL / (2.0 * np.pi * EPSILON_0)) * np.log(dist_r / R_REF)
    
    phi_fixed_1d = phi_fixed_raw - ref_val
    
    # Total Potential
    phi_total_1d = phi_1d_bg + phi_fixed_1d
    
    # Normalized X grid
    x_grid_norm = (x_grid - X_UPSTREAM) / DEBYE_LENGTH
    
    # Japanese Font
    font_path = '/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc'
    if not os.path.exists(font_path):
        font_path = '/usr/share/fonts/google-noto-cjk/NotoSerifCJK-Regular.ttc'
    prop = fm.FontProperties(fname=font_path)
    
    # Setup Figure (Single Panel)
    fig, ax = plt.subplots(figsize=(16, 6))
    
    # Plot Potential Profile (Black Line)
    ax.plot(x_grid_norm, phi_total_1d, 'k-', linewidth=2.0, alpha=0.8, label='ポテンシャル')
    
    # Upstream Particle (Red Line)
    ax.axvline(0, color='red', linestyle='-', linewidth=2.0, label='上流微粒子位置')
    
    # Downstream Particle Dot (Blue)
    dot, = ax.plot([], [], 'bo', markersize=12, markeredgecolor='white', label='下流微粒子', zorder=10)
    
    # Labels and Style
    ax.set_xlabel('x [$/ \lambda_D$]', fontproperties=prop, fontsize=24)
    ax.set_ylabel('電位 [V]', fontproperties=prop, fontsize=24)
    ax.set_title(f'y中心におけるポテンシャル上の粒子運動', fontproperties=prop, fontsize=28)
    ax.tick_params(labelsize=21)
    
    # Legend removed
    # ax.legend(prop=prop_lgd, loc='upper right')
    ax.grid(True)
    
    # Limits
    ax.set_xlim(-3, 20)
    ax.set_ylim(-14, -8)
    
    plt.tight_layout()
    
    def update(frame):
        t_curr = t_anim[frame]
        x_n_curr = x_norm_anim[frame]
        
        # Calculate Y for particle on profile
        y_pot = np.interp(x_n_curr, x_grid_norm, phi_total_1d)
        
        dot.set_data([x_n_curr], [y_pot])
        ax.set_title(f'z中心におけるポテンシャル上の粒子運動 (t={t_curr:.1f}s)', fontproperties=prop, fontsize=28)
        
        return dot,

    print(f"Generating Animation with {n_frames} frames...")
    ani = animation.FuncAnimation(fig, update, frames=n_frames, blit=True)
    
    out_path = os.path.join(OUTPUT_DIR, output_filename)
    ani.save(out_path, writer='pillow', fps=20)
    print(f"Saved animation to {out_path}")

if __name__ == "__main__":
    plt.rcParams.update({'font.size': 14})
    
    # R=10, First 50s
    animate_particle(
        filename="feedback_long_r10.00um_s0.npz",
        time_range=('START', 'FIRST_50'),
        output_filename="detailed_r10_50s_final.gif"
    )
    
    # R=10, Last 50s (4950-5000s)
    animate_particle(
        filename="feedback_long_r10.00um_s0.npz",
        time_range=(4950.0, 5000.0),
        output_filename="detailed_r10_last50s_final.gif"
    )
