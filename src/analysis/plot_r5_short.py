
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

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

# Parameters for Normalization (Optional, but good for consistency)
X_UPSTREAM = 64.0
DEBYE_LENGTH = 2.25

# Physics Constants
Me = 9.109e-31
Mi = 1.67e-27
Te_eV = 13.0
Ti_eV = 1.0
kTe = Te_eV * E_CHARGE
kTi = Ti_eV * E_CHARGE
V_THE = np.sqrt(8.0 * kTe / (np.pi * Me))
V_THI = np.sqrt(8.0 * kTi / (np.pi * Mi))

from scipy.optimize import brentq

def calc_current_balance(phi, ne, ni):
    # phi is surface potential relative to plasma
    # Ie + Ii = 0
    Ie = 0.0
    Ii = 0.0
    
    term_e = E_CHARGE * phi / kTe
    term_i = E_CHARGE * phi / kTi
    
    C_e = np.pi * E_CHARGE * ne * V_THE
    C_i = np.pi * E_CHARGE * ni * V_THI
    
    if phi < 0:
        # Ion Focusing, Electron Repulsion
        # Ie = - C_e * exp(term_e)
        Ie = - C_e * np.exp(term_e)
        # Ii = C_i * (1 - term_i)  NOTE: term_i is negative, so (1 - term_i) is > 1
        Ii = C_i * (1.0 - term_i)
    else:
        # Electron Focusing, Ion Repulsion
        # Ie = - C_e * (1 + term_e)
        Ie = - C_e * (1.0 + term_e)
        # Ii = C_i * exp(-term_i)
        Ii = C_i * np.exp(-term_i)
    
    return Ie + Ii

def get_floating_potential(ne, ni):
    # Wrapper to find root of calc_current_balance
    
    # Check for invalid density
    if ne <= 0 or ni <= 0:
        return np.nan

    # Test boundaries
    low, high = -2000.0, 0.0
    f_low = calc_current_balance(low, ne, ni)
    f_high = calc_current_balance(high, ne, ni)
    
    if np.isnan(f_low) or np.isnan(f_high):
        return np.nan
        
    if f_low * f_high > 0:
        # Same sign. Try to expand?
        # If f_high < 0 (Normal for V=0), and f_low < 0, we need more negative.
        if f_high < 0 and f_low < 0:
             # Try deeper
             low = -10000.0
             f_low = calc_current_balance(low, ne, ni)
        elif f_high > 0:
             # Current positive at V=0? Rare (Ion dominated?).
             # Means floating potential is positive?
             # But our physics model assumes phi < 0 is OML ion focusing / electron repulsion.
             # If phi > 0, OML changes (Electron focusing, Ion repulsion).
             # We only implemented phi < 0 case in calc_current_balance (checking if phi>=0 returns 1.0).
             # So if root is positive, we return 0.0 or something.
             return 0.0
             
    if f_low * f_high > 0:
        # Still same sign
        # print(f"Failed to bracket: f({low})={f_low}, f({high})={f_high}, ne={ne}, ni={ni}")
        return np.nan
        
    try:
        phi_f = brentq(calc_current_balance, low, high, args=(ne, ni))
    except ValueError:
        phi_f = np.nan
        
    return phi_f

def plot_r5_detailed():
    filename = "feedback_long_r5.00um_s0.npz"
    filepath = os.path.join(RESULTS_DIR, filename)
    
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    # Load Result
    data = np.load(filepath)
    t = data['time']
    x = data['x']
    z = data['z']
    q = data['q'] / E_CHARGE
    ne = data['ne']
    ni = data['ni']
    
    # Limit time
    mask = t <= LIMIT_TIME
    t_plot = t[mask]
    x_plot = x[mask]
    q_plot = q[mask]
    ne_plot = ne[mask]
    ni_plot = ni[mask]
    
    # Calculate Floating Potential
    phi_float_plot = []
    for i in range(len(t_plot)):
        vf = get_floating_potential(ne_plot[i], ni_plot[i])
        phi_float_plot.append(vf)
    phi_float_plot = np.array(phi_float_plot)
    
    # Plotting Settings
    plt.rcParams.update({'font.size': 14})
    
    # Plotting
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # 1. Trajectory (Position X)
    x_norm = (x_plot - X_UPSTREAM) / DEBYE_LENGTH
    
    axes[0].plot(t_plot, x_norm, color='blue', linewidth=2)
    axes[0].set_xlabel('Time [s]', fontsize=16)
    axes[0].set_ylabel('Position [$\lambda_D$]', fontsize=16)
    axes[0].set_title('Trajectory (X-Position)', fontsize=18)
    axes[0].tick_params(axis='both', labelsize=14)
    axes[0].grid(True)
    
    # 2. Charge
    axes[1].plot(t_plot, q_plot, color='green', linewidth=2)
    axes[1].set_xlabel('Time [s]', fontsize=16)
    axes[1].set_ylabel('Charge [e]', fontsize=16)
    axes[1].set_title('Charge Evolution', fontsize=18)
    axes[1].tick_params(axis='both', labelsize=14)
    axes[1].grid(True)
    
    # 3. Floating Potential (Equilibrium Potential)
    axes[2].plot(t_plot, phi_float_plot, color='red', linewidth=2)
    axes[2].set_xlabel('Time [s]', fontsize=16)
    axes[2].set_ylabel('Floating Potential [V]', fontsize=16)
    axes[2].set_title('Floating Potential', fontsize=18)
    axes[2].tick_params(axis='both', labelsize=14)
    axes[2].grid(True)
    
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "detailed_r5_50s_floating.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    plot_r5_detailed()
