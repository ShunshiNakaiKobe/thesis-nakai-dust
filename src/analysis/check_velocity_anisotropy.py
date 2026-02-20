
import numpy as np
import h5py
import os

# Constants
E_CHARGE = 1.60217663e-19
Me = 9.109e-31
Mi = 1.67e-27
Ti_eV = 1.0
kTi = Ti_eV * E_CHARGE
V_THI = np.sqrt(8.0 * kTi / (np.pi * Mi))

# Particle Position (Initial)
X_PARTICLE = 70.0
Z_PARTICLE = 15.5

DATA_DIR = "/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long"

def main():
    # Load HDF5 files
    # Note: h5py usage depends on file structure (dataset name)
    # usually 'Data' or similar.
    
    files = {
        'nd1p': 'nd1p00_0000.h5', # Ion Density * e ?? No, Number Density usually normalized
        'j1x': 'j1x00_0000.h5',   # Ion Current Density X
        'j1z': 'j1z00_0000.h5'    # Ion Current Density Z
    }
    
    data = {}
    
    try:
        for key, fname in files.items():
            path = os.path.join(DATA_DIR, fname)
            print(f"Loading {path}...")
            with h5py.File(path, 'r') as f:
                # Inspect keys
                keys = list(f.keys())
                print(f"  Keys: {keys}")
                ds_key = keys[0]
                print(f"  Using key: {ds_key}")
                
                ds = f[ds_key]
                print(f"  Type: {type(ds)}")
                if isinstance(ds, h5py.Group):
                    subkeys = sorted(list(ds.keys()))
                    # Use last step
                    last_key = subkeys[-1]
                    print(f"  Using last subkey: {last_key}")
                    ds = ds[last_key]
                
                raw_data = ds[()]
                print(f"  Shape: {raw_data.shape}")
                print(f"  Range: [{np.min(raw_data):.4e}, {np.max(raw_data):.4e}]")
                data[key] = np.mean(raw_data, axis=1) # Average Y


                
    except Exception as e:
        print(f"Error loading files: {e}")
        return

    # Dimensions
    # data is (Nz, Ny, Nx) based on (64, 2, 257)
    
    nz, nx = data['nd1p'].shape
    print(f"Grid shape: ({nz}, {nx})")
    
    # Slice Y (Assume 2D simulation, Y is dummy or periodic)
    # Take iy=0 or average?
    # If fields.npz was (64, 257), it likely took index 0 or 1.
    # Let's take average to be safe for 2D.
    
    
    # Grid info (from fields.npz for convenience, or assume from simulation params)
    # X range: 0 to 128 (sim box)
    # Z range: 0 to 32 (sim box)
    # Let's double check with fields.npz
    fields_path = os.path.join(DATA_DIR, "unified_simulation/data/fields.npz")
    try:
        fields = np.load(fields_path)
        x_grid = fields['x_grid']
        z_grid = fields['z_grid']
    except:
        print("Could not load fields.npz for grid. Making assumptions.")
        # If simulation box is X in [0, 128], Z in [0, 32]
        x_grid = np.linspace(0, 128, nx)
        z_grid = np.linspace(0, 32, nz)
        
    # Find index
    ix = np.argmin(np.abs(x_grid - X_PARTICLE))
    iz = np.argmin(np.abs(z_grid - Z_PARTICLE))
    
    print(f"Target Position: X={X_PARTICLE}, Z={Z_PARTICLE}")
    print(f"Grid Index: ({iz}, {ix}) -> X={x_grid[ix]:.2f}, Z={z_grid[iz]:.2f}")
    
    # Extract values
    n_val = data['nd1p'][iz, ix]
    jx_val = data['j1x'][iz, ix]
    jz_val = data['j1z'][iz, ix]
    
    # Calculate Velocity
    # Check if n is zero
    if n_val <= 1e-9:
        print("Density too low, cannot calculate velocity.")
        return
        
    # Assume Charge q = e (Singly ionized)
    # If units are physical (SI):
    # J [A/m^2], n [m^-3] -> V = J / (e n)
    
    # If standard EMSES output in output directory, it's often normalized or raw.
    # But let's look at magnitude.
    vx = jx_val / (n_val * E_CHARGE)
    vz = jz_val / (n_val * E_CHARGE)
    v_mag = np.sqrt(vx**2 + vz**2)
    
    print(f"\n--- Local Ion Flow Analysis ---")
    print(f"Density: {n_val:.4e}")
    print(f"Current Density J: (Jx={jx_val:.4e}, Jz={jz_val:.4e})")
    print(f"Flow Velocity V: (Vx={vx:.4e}, Vz={vz:.4e}) m/s")
    print(f"Flow Speed |V|: {v_mag:.4e} m/s")
    
    # Compare with Thermal Velocity
    print(f"Ion Thermal Velocity V_thi: {V_THI:.4e} m/s")
    
    mach_x = vx / V_THI
    mach_z = vz / V_THI
    mach_num = v_mag / V_THI
    
    print(f"Mach Number (Flow/Thermal): {mach_num:.4f}")
    print(f"  Maxh X: {mach_x:.4f}")
    print(f"  Mach Z: {mach_z:.4f}")
    
    if mach_num > 0.1:
        print("\nCONCLUSION: Significant Drift Flow Detected.")
        print("The ions have a directed flow velocity comparable to or exceeding thermal velocity.")
        print("This drift causes the distribution to be a 'Shifted Maxwellian', deviating from the stationary Maxwellian assumed in simple OML.")
        
        angle = np.degrees(np.arctan2(vz, vx))
        print(f"Flow Angle: {angle:.2f} degrees (relative to X-axis)")
    else:
        print("\nCONCLUSION: Flow is Subsonic/Negligible.")
        
    # Anisotropy Check (Proxy)
    # If Vz is significant compared to Vx, or if V in wake direction (X) is different.
    # Here X is flow direction?
    # Usually Flow is along X.
    # If X_PARTICLE=70 is downstream of X_UPSTREAM=64.
    
    # Check upstream flow (Reference)
    ix_up = np.argmin(np.abs(x_grid - 10.0)) # Far upstream
    n_up = data['nd1p'][iz, ix_up]
    jx_up = data['j1x'][iz, ix_up]
    jz_up = data['j1z'][iz, ix_up]
    
    vx_up = jx_up / (n_up * E_CHARGE)
    vz_up = jz_up / (n_up * E_CHARGE)
    
    print(f"\n--- Upstream Reference (X=10.0) ---")
    print(f"Flow Velocity V_up: (Vx={vx_up:.4e}, Vz={vz_up:.4e})")
    mach_up = np.sqrt(vx_up**2 + vz_up**2) / V_THI
    print(f"Upstream Mach: {mach_up:.4f}")
    
    print(f"\nComparison: Particle Local Flow vs Upstream Flow")
    print(f"Vx Change: {vx/vx_up:.2f}x")
    print(f"Vz Generated: {vz:.4e} (from {vz_up:.4e})")

if __name__ == "__main__":
    main()
