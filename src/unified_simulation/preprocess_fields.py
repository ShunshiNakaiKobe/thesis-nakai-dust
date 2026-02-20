import numpy as np
import os
import sys

# Import Constants
sys.path.append(os.path.dirname(__file__)) # Add current dir to path
from utils.constants import DX, FIXED_POS_GRID, CONVERSION_FACTOR

def main():
    # Path to original data (parent directory)
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    
    print(f"Loading EMSES data from {data_path}...")
    
    # Try importing emout
    try:
        import emout
    except ImportError:
        print("Error: 'emout' module not found. Ensure it is installed or in python path.")
        sys.exit(1)
        
    try:
        data = emout.Emout(data_path)
    except Exception as e:
        print(f"Error loading Emout data: {e}")
        # Try finding plasma.inp manually? No, rely on emout.
        sys.exit(1)
    
    # data.phisp is a GridDataSeries, doesn't support .shape directly
    # Skip check, assume data exists if Emout init succeeded


    print("Reading last time step...")
    # Load last step (-1)
    # Shape: (nz, 1, nx) -> squeeze -> (nz, nx)
    # Note: Emout arrays are usually (nt, nz, ny, nx) or similar.
    # high_response_sim used: self.data.phisp[-1, :, 0, :]
    
    raw_phi = data.phisp[-1, :, 0, :] 
    ne_map = np.array(data.nd1p[-1, :, 0, :])
    ni_map = np.array(data.nd2p[-1, :, 0, :])
    
    phi_plasma = np.array(raw_phi / CONVERSION_FACTOR)
    
    nz, nx = phi_plasma.shape
    print(f"Grid Size: {nx} x {nz} (DX={DX}m)")
    
    # Symmetrization
    center_idx = FIXED_POS_GRID[1]
    max_offset = min(center_idx, nz - 1 - center_idx)
    print(f"Symmetrizing background fields around Z-index {center_idx} (offset +/- {max_offset})")
    
    for i in range(1, max_offset + 1):
        upper, lower = center_idx + i, center_idx - i
        # Phi
        avg_phi = (phi_plasma[upper, :] + phi_plasma[lower, :]) / 2.0
        phi_plasma[upper, :] = avg_phi
        phi_plasma[lower, :] = avg_phi
        # Ne
        avg_ne = (ne_map[upper, :] + ne_map[lower, :]) / 2.0
        ne_map[upper, :] = avg_ne
        ne_map[lower, :] = avg_ne
        # Ni
        avg_ni = (ni_map[upper, :] + ni_map[lower, :]) / 2.0
        ni_map[upper, :] = avg_ni
        ni_map[lower, :] = avg_ni

    # Calculate Gradients (Electric Field)
    # E = -grad(Phi)
    # np.gradient returns (d/d0, d/d1...). d0 is Z (rows), d1 is X (cols)
    # Note: np.gradient handles edges.
    grad_z, grad_x = np.gradient(-phi_plasma, DX)
    Ex = grad_x
    Ez = grad_z
    
    # Save processed data
    output_dir = os.path.join(os.path.dirname(__file__), 'data')
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'fields.npz')
    
    # Grid coordinates
    x_grid = np.arange(nx) * DX
    z_grid = np.arange(nz) * DX
    
    np.savez(output_file, 
             phi=phi_plasma, 
             ne=ne_map, 
             ni=ni_map, 
             ex=Ex, 
             ez=Ez, 
             x_grid=x_grid, 
             z_grid=z_grid,
             dx=DX,
             parent_data_path=data_path
            )
            
    print(f"Saved symmetrized fields to {output_file}")
    
if __name__ == "__main__":
    main()
