import numpy as np
import matplotlib.pyplot as plt
import os

# Physical Constants (MKS)
E_CHARGE = 1.60217663e-19
EPSILON_0 = 8.85418781e-12
K_BOLTZMANN = 1.380649e-23

# Simulation Parameters
M_ION = 6.63e-26  # Argon mass (kg)
V_FLOW = 2600.0   # Ion flow velocity (m/s) (M=3.0 approx) - Adjust if needed
LAMBDA_D = 40.0e-6 # Debye length (m) - Approx, will verify from data

# Potential Model (Linear Approx)
def wake_potential_1d(z, q_dust, Mach):
    # This is a simplified model. It's better to load the actual potential from simulation.
    # However, to mark the point on "field_superposed", we should likely use the data 
    # that generated the original plot if possible.
    # If not, we can calculate the derivative of the total potential.
    pass

def main():
    # Load a representative simulation file to get the field data
    # We will use 'long_run_z14.5.npz' or similar as a source of ion density/potential map
    # OR we can recalculate the theoretical field if that's what the user plot used.
    # Let's assume we want to reproduce 'field_superposed_1d.png' which likely used the 
    # ion wake potential + external trap potential.
    
    # Path to a high-res potential map if available, or just use one of the run files.
    # better to use 'vis_z13.5.npz' or similar which has the grid.
    
    fpath = "unified_simulation/data/fields.npz"
        
    if not os.path.exists(fpath):
        print(f"Error: Data file {fpath} not found.")
        return

    print(f"Loading data from {fpath}...")
    data = np.load(fpath)
    
    # Check keys
    print(f"Keys: {list(data.keys())}")
    
    if 'phi' not in data:
        print("No potential data found.")
        return

    phi_map = data['phi'] # (nz, nx)
    z_grid = data['z_grid'] 
    x_grid = data['x_grid']
    
    # Find center x index
    nx = len(x_grid)
    ix_center = nx // 2
    
    phi_axis = phi_map[:, ix_center]
    
    # Use provided Ez if available
    if 'ez' in data:
        ez_map = data['ez']
        E_wake = ez_map[:, ix_center]
        print("Using provided Ez from file.")
    else:
        # Calculate Wake Field E_wake = -dPhi/dz
        dz = z_grid[1] - z_grid[0]
        E_wake = -np.gradient(phi_axis, dz)
        print("Calculated Ez from Phi.")
    
    # Hypothesis: Use Z=15.5 as the equilibrium point which corresponds to ~105 um.
    # Scaling factor
    Z_EQ_SIM = 15.5
    Z_EQ_UM = 105.0
    SCALE = Z_EQ_UM / Z_EQ_SIM
    
    z_um = z_grid * SCALE
    print(f"Scaling Z with factor {SCALE:.4f} (assuming Z_sim={Z_EQ_SIM} -> {Z_EQ_UM}um)")
    
    # Calculate Force Equilibrium
    # At Z=Z_EQ_UM, Net Force = 0.
    # F_net = Q * E_wake + F_ext = 0
    # F_ext(105) = -Q * E_wake(105)
    # Assume F_ext is linear: F_ext = -k * z
    # -k * 105 = -Q * E_wake(105) -> k = Q * E_wake(105) / 105
    # Or F_ext is constant (Sheath).
    # Let's try Linear Trap model first (standard for confined particles).
    
    # Interpolate E_wake at Z_EQ_SIM
    e_wake_eq = np.interp(Z_EQ_SIM, z_grid, E_wake)
    print(f"E_wake at equilibrium ({Z_EQ_SIM}): {e_wake_eq:.4e}")
    
    # Define External Field (Effective E_ext = F_ext/Q)
    # E_net = E_wake + E_ext
    # E_ext(z) = - slope * z
    # E_net(105) = e_wake_eq + (-slope * 105) = 0
    # slope = e_wake_eq / 105
    
    slope = e_wake_eq / Z_EQ_UM
    E_ext = -slope * z_um
    E_net = E_wake + E_ext
    
    # Zero crossings of Net Field
    zero_crossings = []
    for i in range(len(E_net)-1):
        if E_net[i] * E_net[i+1] < 0:
            s = (E_net[i+1] - E_net[i]) / (z_um[i+1] - z_um[i])
            z_c = z_um[i] - E_net[i] / s
            zero_crossings.append(z_c)
            
    print(f"Net Field Zero Crossings: {zero_crossings}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(z_um, E_wake, 'b-', label='Wake Field ($E_{wake}$)', alpha=0.6)
    ax.plot(z_um, -E_ext, 'g--', label='Confinement Force ($-E_{ext}$)', alpha=0.6)
    ax.plot(z_um, E_net, 'k-', linewidth=2, label='Net Field ($E_{total}$)')
    
    ax.axhline(0, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(Z_EQ_UM, color='gray', linestyle=':', alpha=0.5)
    
    # Mark 105
    ax.plot(Z_EQ_UM, 0, 'ro', markersize=10, zorder=5)
    ax.annotate(f"Equilibrium\n~{Z_EQ_UM:.0f} $\mu m$\n(Attr. $\leftrightarrow$ Rep.)", 
                xy=(Z_EQ_UM, 0), xytext=(Z_EQ_UM+5, np.max(E_wake)*0.3),
                arrowprops=dict(facecolor='red', shrink=0.05),
                bbox=dict(boxstyle='round', fc='white', alpha=0.9))

    ax.set_xlabel('Position Z ($\mu m$)')
    ax.set_ylabel('Effective Field (Force/Q)')
    ax.set_title('Forces Acting on the Particle (1D Superposition)')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(80, 140)
    
    out_path = "unified_simulation/production/analysis/field_superposed_1d.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")
    ax.set_ylabel('Electric Field (V/m)')
    ax.set_title('Wake Field Profile & Equilibrium Points')
    ax.set_xlim(80, 130) # Zoom around area of interest
    ax.legend()
    ax.grid(True)
    
    plt.savefig("unified_simulation/production/analysis/field_equilibrium_check.png")
    print("Saved check plot.")

if __name__ == "__main__":
    main()
