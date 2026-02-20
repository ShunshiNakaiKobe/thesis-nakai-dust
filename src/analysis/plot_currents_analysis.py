
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from scipy.optimize import brentq

# Constants
E_CHARGE = 1.60217663e-19
EPSILON_0 = 8.8541878e-12
Me = 9.109e-31
Mi = 1.67e-27
Te_eV = 13.0
Ti_eV = 1.0
kTe = Te_eV * E_CHARGE
kTi = Ti_eV * E_CHARGE
V_THE = np.sqrt(8.0 * kTe / (np.pi * Me))
V_THI = np.sqrt(8.0 * kTi / (np.pi * Mi))

# Simulation Parameters
X_UPSTREAM = 64.0
DEBYE_LENGTH = 2.25
PARTICLE_RADIUS = 5.0e-6 # 5 microns

RESULTS_DIR = "/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation/results"
FIELDS_PATH = "/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation/data/fields.npz"
OUTPUT_DIR = "/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation/production/analysis"

def calc_current_balance(phi, ne, ni):
    # phi is surface potential relative to plasma
    # Ie + Ii = 0
    Ie = 0.0
    Ii = 0.0
    
    term_e = E_CHARGE * phi / kTe
    term_i = E_CHARGE * phi / kTi
    
    C_e = np.pi * E_CHARGE * ne * V_THE * (PARTICLE_RADIUS**2) # Current, not normalized J
    C_i = np.pi * E_CHARGE * ni * V_THI * (PARTICLE_RADIUS**2)
    
    if phi < 0:
        # Ion Focusing, Electron Repulsion
        Ie = - C_e * np.exp(term_e)
        # term_i is negative, so (1 - term_i) is > 1
        Ii = C_i * (1.0 - term_i)
    else:
        # Electron Focusing, Ion Repulsion
        Ie = - C_e * (1.0 + term_e)
        Ii = C_i * np.exp(-term_i)
    
    return Ie + Ii, Ie, Ii

def get_derivatives(phi, ne, ni):
    # Calculate dI/dphi at a given potential
    # Used for charging time constant tau = C / (dI/dphi)
    
    term_e = E_CHARGE * phi / kTe
    term_i = E_CHARGE * phi / kTi
    
    C_e = np.pi * E_CHARGE * ne * V_THE * (PARTICLE_RADIUS**2)
    C_i = np.pi * E_CHARGE * ni * V_THI * (PARTICLE_RADIUS**2)
    
    # Derivatives
    if phi < 0:
        # Ie = - C_e * exp(term_e)
        dIe = - C_e * (E_CHARGE/kTe) * np.exp(term_e)
        
        # Ii = C_i * (1 - term_i)
        dIi = C_i * (-E_CHARGE/kTi) # - term_i slope is -1 * (const)
        # correction: d/dphi (1 - e phi / kTi) = - e/kTi
    else:
        # Ie = - C_e * (1 + term_e)
        dIe = - C_e * (E_CHARGE/kTe)
        
        # Ii = C_i * exp(-term_i)
        dIi = C_i * (-E_CHARGE/kTi) * np.exp(-term_i)
        
    G = dIe + dIi
    # G should be negative for stable equilibrium
    return G

def get_equilibrium_values(ne, ni):
    # wrapper to find root and returns phi_f, Ie, Ii
    
    if ne <= 0 or ni <= 0:
        return np.nan, np.nan, np.nan, np.nan

    def func(phi):
        val, _, _ = calc_current_balance(phi, ne, ni)
        return val

    # Bracket finding
    low, high = -100.0, 0.0 # Expect negative potential
    f_low = func(low)
    f_high = func(high)
    
    if np.isnan(f_low) or np.isnan(f_high):
         return np.nan, np.nan, np.nan, np.nan

    if f_low * f_high > 0:
        # Try wider search if not bracketed
        low = -1000.0
        f_low = func(low)
        if f_low * f_high > 0:
             # Fallback
             return np.nan, np.nan, np.nan, np.nan

    try:
        phi_f = brentq(func, low, high)
    except ValueError:
        return np.nan, np.nan, np.nan, np.nan
        
    _, Ie, Ii = calc_current_balance(phi_f, ne, ni)
    
    # Calculate Time Constant
    # C_dust = 4 * PI * epsilon0 * r
    C_dust = 4.0 * np.pi * EPSILON_0 * PARTICLE_RADIUS
    G = get_derivatives(phi_f, ne, ni)
    
    if G == 0:
        tau = np.inf
    else:
        tau = C_dust / np.abs(G)
        
    return phi_f, Ie, Ii, tau

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print(f"Loading fields from {FIELDS_PATH}")
    data = np.load(FIELDS_PATH)
    # shapes: phi(z, x), ne(z, x), ni(z, x)
    ne_field = data['ne']
    ni_field = data['ni']
    x_grid = data['x_grid']
    z_grid = data['z_grid']
    
    # Select Z-axis (Center of wake ~ 15.5)
    target_z = 15.5
    z_idx = np.argmin(np.abs(z_grid - target_z))
    print(f"Extracting profiles at z = {z_grid[z_idx]:.2f} (Index {z_idx})")
    
    ne_line = ne_field[z_idx, :]
    ni_line = ni_field[z_idx, :]
    
    # Filter only downstream values
    mask = x_grid > X_UPSTREAM
    x_downstream = x_grid[mask]
    ne_downstream = ne_line[mask]
    ni_downstream = ni_line[mask]
    
    # Calculate Equilibrium values for each position
    phi_f_list = []
    Ie_mag_list = []
    Ii_mag_list = []
    tau_list = []
    
    for i in range(len(x_downstream)):
        ne_val = ne_downstream[i]
        ni_val = ni_downstream[i]
        
        phi_f, Ie, Ii, tau = get_equilibrium_values(ne_val, ni_val)
        
        phi_f_list.append(phi_f)
        Ie_mag_list.append(abs(Ie)) # Magnitude
        Ii_mag_list.append(abs(Ii)) # Magnitude
        tau_list.append(tau)
        
    phi_f_arr = np.array(phi_f_list)
    Ie_mag_arr = np.array(Ie_mag_list)
    Ii_mag_arr = np.array(Ii_mag_list)
    tau_arr = np.array(tau_list)
    
    # Normalized X-axis
    x_norm = (x_downstream - X_UPSTREAM) / DEBYE_LENGTH
    
    # Plotting
    fig, axes = plt.subplots(4, 1, figsize=(10, 16), sharex=True)
    
    # 1. Densities
    axes[0].plot(x_norm, ne_downstream, label='$n_e$', color='blue')
    axes[0].plot(x_norm, ni_downstream, label='$n_i$', color='red')
    axes[0].set_ylabel('Density [$m^{-3}$]', fontsize=14)
    axes[0].set_title('Plasma Density Profile (Downstream)', fontsize=16)
    axes[0].legend(fontsize=12)
    axes[0].grid(True, alpha=0.3)
    
    # 2. Floating Potential
    axes[1].plot(x_norm, phi_f_arr, color='green', linewidth=2)
    axes[1].set_ylabel('Floating Potential $\phi_f$ [V]', fontsize=14)
    axes[1].set_title('Floating Potential Profile', fontsize=16)
    axes[1].grid(True, alpha=0.3)
    
    # 3. Currents
    # Use scientific notation for currents
    axes[2].plot(x_norm, Ie_mag_arr, label='$|I_e|$', color='blue', linestyle='--')
    axes[2].plot(x_norm, Ii_mag_arr, label='$|I_i|$', color='red')
    axes[2].set_ylabel('Current Magnitude [A]', fontsize=14)
    axes[2].set_title('Ion and Electron Current Magnitudes (at Equilibrium)', fontsize=16)
    axes[2].legend(fontsize=12)
    axes[2].grid(True, alpha=0.3)
    
    # 4. Charging Time Constant
    axes[3].plot(x_norm, tau_arr * 1e6, color='purple', linewidth=2) # Convert to microseconds
    axes[3].set_ylabel('Charging Time $\\tau_{ch}$ [$\mu s$]', fontsize=14)
    axes[3].set_xlabel('Position $(x - x_{up}) / \lambda_D$', fontsize=14)
    axes[3].set_title('Charging Time Constant', fontsize=16)
    axes[3].grid(True, alpha=0.3)
    
    # Add Markers for Vibration Range
    # Initial X = 70.0 (Left Edge)
    # Range = + 7.5 -> [70.0, 77.5]
    # Normalized: (X - X_UPSTREAM) / DEBYE_LENGTH
    # X_UPSTREAM = 64.0, DEBYE = 2.25
    
    x_init_norm = (70.0 - X_UPSTREAM) / DEBYE_LENGTH
    x_min_norm = x_init_norm # Start at initial
    x_max_norm = (70.0 + 7.5 - X_UPSTREAM) / DEBYE_LENGTH
    
    for ax in axes:
        # Initial Position
        ax.axvline(x_init_norm, color='black', linestyle='--', alpha=0.8, label='Initial Pos / Left Edge')
        # Vibration Range
        ax.axvspan(x_min_norm, x_max_norm, color='gray', alpha=0.2, label='Vibration Range (+7.5m)')
        
    # Re-legend to include range
    axes[0].legend(loc='upper right', fontsize=10)

    
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "currents_potential_profile.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
