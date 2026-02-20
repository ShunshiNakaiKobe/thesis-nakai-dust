
import numpy as np
import os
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

# Paths
RESULTS_DIR = "/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation/results"
FIELDS_PATH = "/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation/data/fields.npz"
SIM_FILENAME = "feedback_long_r5.00um_s0.npz"
PARTICLE_RADIUS = 5.0e-6

def calc_current_balance(phi, ne, ni):
    Ie = 0.0
    Ii = 0.0
    
    term_e = E_CHARGE * phi / kTe
    term_i = E_CHARGE * phi / kTi
    
    C_e = np.pi * E_CHARGE * ne * V_THE * (PARTICLE_RADIUS**2)
    C_i = np.pi * E_CHARGE * ni * V_THI * (PARTICLE_RADIUS**2)
    
    if phi < 0:
        Ie = - C_e * np.exp(term_e)
        Ii = C_i * (1.0 - term_i)
    else:
        Ie = - C_e * (1.0 + term_e)
        Ii = C_i * np.exp(-term_i)
    
    return Ie + Ii

def get_floating_potential(ne, ni):
    if ne <= 0 or ni <= 0: return np.nan
    
    low, high = -100.0, 0.0
    try:
        phi_f = brentq(calc_current_balance, low, high, args=(ne, ni))
    except ValueError:
        return np.nan
    return phi_f

def main():
    # 1. Load Simulation Result
    sim_path = os.path.join(RESULTS_DIR, SIM_FILENAME)
    print(f"Loading simulation result: {sim_path}")
    sim_data = np.load(sim_path)
    
    # Get t=0 values
    t0_idx = 0
    q_sim_initial = sim_data['q'][t0_idx] # Coulombs
    x_initial = sim_data['x'][t0_idx]
    z_initial = sim_data['z'][t0_idx]
    
    print(f"--- Simulation Initial State (t=0) ---")
    print(f"Position: x={x_initial:.4f}, z={z_initial:.4f}")
    print(f"Charge Q_sim: {q_sim_initial:.4e} C")
    print(f"Charge (in e): {q_sim_initial/E_CHARGE:.1f} e")

    # 2. Load Background Fields
    print(f"\nLoading background fields: {FIELDS_PATH}")
    field_data = np.load(FIELDS_PATH)
    ne_field = field_data['ne']
    ni_field = field_data['ni']
    x_grid = field_data['x_grid']
    z_grid = field_data['z_grid']
    
    # Find grid index for initial position
    ix = np.argmin(np.abs(x_grid - x_initial))
    iz = np.argmin(np.abs(z_grid - z_initial))
    
    ne_local = ne_field[iz, ix]
    ni_local = ni_field[iz, ix]
    
    print(f"--- Local Plasma Parameters at Initial Pos ---")
    print(f"Grid Index: ({iz}, {ix}) -> x={x_grid[ix]:.4f}, z={z_grid[iz]:.4f}")
    print(f"ne: {ne_local:.4e} m^-3")
    print(f"ni: {ni_local:.4e} m^-3")
    
    # 3. Calculate OML Equilibrium
    phi_f = get_floating_potential(ne_local, ni_local)
    
    # Q = C * V = (4 * pi * eps0 * r) * phi_f
    C_dust = 4.0 * np.pi * EPSILON_0 * PARTICLE_RADIUS
    q_oml = C_dust * phi_f
    
    print(f"\n--- OML Theoretical Prediction ---")
    print(f"Floating Potential phi_f: {phi_f:.4f} V")
    print(f"Equilibrium Charge Q_oml: {q_oml:.4e} C")
    print(f"Equilibrium Charge (in e): {q_oml/E_CHARGE:.1f} e")
    
    # 4. Comparison
    diff = q_sim_initial - q_oml
    ratio = q_sim_initial / q_oml
    print(f"\n--- Comparison ---")
    print(f"Difference (Sim - OML): {diff:.4e} C ({diff/E_CHARGE:.1f} e)")
    print(f"Ratio (Sim / OML): {ratio:.4f}")
    
    if abs(ratio - 1.0) > 0.05:
        print("\nCONCLUSION: There is a significant discrepancy.")
        print("The initial charge in simulation does NOT match the local OML equilibrium.")
    else:
        print("\nCONCLUSION: The values match well.")

if __name__ == "__main__":
    main()
