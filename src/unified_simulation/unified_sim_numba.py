import numpy as np
import os
import sys
import argparse
import json
import time
from numba import njit, float64, int32

# Hardcode Constants for Numba (to avoid import complexity or object passing)
# From utils/constants.py
EPSILON_0 = 8.8541878e-12
E_CHARGE = 1.60217663e-19
Me = 9.109e-31
Mi = 1.67e-27
n0 = 1.0e8
Te_eV = 13.0
Ti_eV = 1.0
DX = 0.5
FIXED_CHARGE_DENSITY = -8.010884e-10 
FIXED_POS_M_X = 128 * 0.5 # 64.0
FIXED_POS_M_Z = 31 * 0.5  # 15.5

# Pre-calc Thermal velocities for standard optimization
kTe = Te_eV * E_CHARGE
kTi = Ti_eV * E_CHARGE
V_THE = np.sqrt(8.0 * kTe / (np.pi * Me))
V_THI = np.sqrt(8.0 * kTi / (np.pi * Mi))

@njit(fastmath=True)
def fast_interp_bilinear(z, x, data, x0, z0, dx, dz, max_idx_x, max_idx_z):
    """
    Bilinear interpolation on uniform grid.
    data shape is (nz, nx) -> (z, x)
    """
    # Grid Coords
    gx = (x - x0) / dx
    gz = (z - z0) / dz
    
    # Indices
    ix = int(gx)
    iz = int(gz)
    
    # Clamping (Nearest neighbor at boundaries or handle out of bounds?)
    # Scipy RegularGridInterpolator(bounds_error=False, fill_value=...)
    # We will clamp to edge for robustness, or checking bound. 
    # For speed, assuming particle is mostly inside. If outside, clamp.
    
    if ix < 0: ix = 0
    if ix >= max_idx_x - 1: ix = max_idx_x - 2
    if iz < 0: iz = 0
    if iz >= max_idx_z - 1: iz = max_idx_z - 2

    # Weights
    fx = gx - ix
    fz = gz - iz
    
    # Ensure weights are [0, 1] if clamped
    if fx < 0: fx = 0.0
    if fx > 1: fx = 1.0
    if fz < 0: fz = 0.0
    if fz > 1: fz = 1.0
    
    # Fetch 4 corners
    # Data is (nz, nx), so data[iz, ix]
    c00 = data[iz, ix]
    c10 = data[iz, ix+1]
    c01 = data[iz+1, ix]
    c11 = data[iz+1, ix+1]
    
    # Bilinear
    # Interpolate X first
    top = c00 * (1 - fx) + c10 * fx
    bot = c01 * (1 - fx) + c11 * fx
    
    # Interpolate Z
    val = top * (1 - fz) + bot * fz
    
    return val

@njit(fastmath=True)
def get_local_info_numba(x, z, ex_map, ez_map, phi_map, ne_map, ni_map, 
                         x0, z0, dx, dz, nx, nz, include_coulomb):
    
    ex_p = fast_interp_bilinear(z, x, ex_map, x0, z0, dx, dz, nx, nz)
    ez_p = fast_interp_bilinear(z, x, ez_map, x0, z0, dx, dz, nx, nz)
    phi_p = fast_interp_bilinear(z, x, phi_map, x0, z0, dx, dz, nx, nz)
    ne = fast_interp_bilinear(z, x, ne_map, x0, z0, dx, dz, nx, nz) * n0
    ni = fast_interp_bilinear(z, x, ni_map, x0, z0, dx, dz, nx, nz) * n0
    
    if ne < 1e-9: ne = 1e-9
    if ni < 1e-9: ni = 1e-9

    if include_coulomb:
        dx_s = x - FIXED_POS_M_X
        dz_s = z - FIXED_POS_M_Z
        r2 = dx_s*dx_s + dz_s*dz_s
        r = np.sqrt(r2)
        if r < 1e-6: r = 1e-6
        
        # E = lambda / (2 pi eps0 r)
        E_mag = FIXED_CHARGE_DENSITY / (2.0 * np.pi * EPSILON_0 * r)
        
        ex_total = ex_p + E_mag * (dx_s / r)
        ez_total = ez_p + E_mag * (dz_s / r)
        
        # Phi source = - (lambda / ...) * ln(r)
        phi_source = - (FIXED_CHARGE_DENSITY / (2.0 * np.pi * EPSILON_0)) * np.log(r)
        phi_total = phi_p + phi_source
    else:
        ex_total = ex_p
        ez_total = ez_p
        phi_total = phi_p

    return ex_total, ez_total, phi_total, ne, ni

@njit(fastmath=True)
def calc_oml_currents(q, ne, ni, r_d):
    cap = 4.0 * np.pi * EPSILON_0 * r_d
    delta_phi = (q / cap)
    
    # Constants pre-calc
    # kTe, kTi, V_THE, V_THI are global constants (inlined by Numba)
    
    if delta_phi < 0:
        term = E_CHARGE * delta_phi / kTe
        Ie = -np.pi * r_d**2 * E_CHARGE * ne * V_THE * np.exp(term)
        
        term_i = E_CHARGE * delta_phi / kTi
        Ii = np.pi * r_d**2 * E_CHARGE * ni * V_THI * (1.0 - term_i)
    else:
        term = E_CHARGE * delta_phi / kTe
        Ie = -np.pi * r_d**2 * E_CHARGE * ne * V_THE * (1.0 + term)
        
        term_i = -E_CHARGE * delta_phi / kTi
        Ii = np.pi * r_d**2 * E_CHARGE * ni * V_THI * np.exp(term_i)
        
    return Ie, Ii

@njit(fastmath=True)
def simulation_loop(n_steps, dt, x_init, z_init, vx_init, vz_init, q_init, mass, radius, 
                    ex_map, ez_map, phi_map, ne_map, ni_map, 
                    x0, z0, dx, dz, nx, nz, 
                    mode_flag, seed, skip, include_coulomb):
    
    # mode_flag: 0=fixed, 1=deterministic, 2=stochastic
    
    # Create output arrays
    est_size = n_steps // skip + 2
    t_out = np.empty(est_size, dtype=np.float64)
    x_out = np.empty(est_size, dtype=np.float64)
    z_out = np.empty(est_size, dtype=np.float64)
    vx_out = np.empty(est_size, dtype=np.float64)
    vz_out = np.empty(est_size, dtype=np.float64)
    q_out = np.empty(est_size, dtype=np.float64)
    ne_out = np.empty(est_size, dtype=np.float64)
    ni_out = np.empty(est_size, dtype=np.float64)
    ie_out = np.empty(est_size, dtype=np.float64)
    ii_out = np.empty(est_size, dtype=np.float64)

    # State vars
    x = x_init
    z = z_init
    vx = vx_init
    vz = vz_init
    q = q_init
    
    # Get Initial Fields
    Ex, Ez, phi, ne, ni = get_local_info_numba(x, z, ex_map, ez_map, phi_map, ne_map, ni_map, 
                                               x0, z0, dx, dz, nx, nz, include_coulomb)
    
    # Random State
    if mode_flag == 2:
        np.random.seed(seed)
    
    idx_out = 0
    escaped = False
    
    for step in range(n_steps):
        # Save output
        if step % skip == 0:
            time_now = step * dt
            # Calc currents for diagnostics
            curr_Ie, curr_Ii = calc_oml_currents(q, ne, ni, radius)
            
            t_out[idx_out] = time_now
            x_out[idx_out] = x
            z_out[idx_out] = z
            vx_out[idx_out] = vx
            vz_out[idx_out] = vz
            q_out[idx_out] = q
            ne_out[idx_out] = ne
            ni_out[idx_out] = ni
            ie_out[idx_out] = curr_Ie
            ii_out[idx_out] = curr_Ii
            idx_out += 1
            
        # Velocity Verlet
        # 1. v(t + 0.5dt)
        ax = (q / mass) * Ex
        az = (q / mass) * Ez 
        
        vx += 0.5 * ax * dt
        vz += 0.5 * az * dt
        
        # 2. x(t + dt)
        x += vx * dt
        z += vz * dt
        
        # Check Escape
        if x < 0 or x > 128.0 or z < 0 or z > 31.5:
            escaped = True
            break
            
        # 3. Update Forces
        Ex, Ez, phi, ne, ni = get_local_info_numba(x, z, ex_map, ez_map, phi_map, ne_map, ni_map, 
                                                   x0, z0, dx, dz, nx, nz, include_coulomb)
                                                   
        ax_new = (q / mass) * Ex
        az_new = (q / mass) * Ez
        
        # 4. v(t + dt)
        vx += 0.5 * ax_new * dt
        vz += 0.5 * az_new * dt
        
        # 5. Update Charge
        if mode_flag == 2: # Stochastic
            Ie, Ii = calc_oml_currents(q, ne, ni, radius)
            avg_e = (np.abs(Ie) / E_CHARGE) * dt
            avg_i = (np.abs(Ii) / E_CHARGE) * dt
            n_e = np.random.poisson(avg_e)
            n_i = np.random.poisson(avg_i)
            dq = (n_i - n_e) * E_CHARGE
            q += dq
            
        elif mode_flag == 1: # Deterministic
            Ie, Ii = calc_oml_currents(q, ne, ni, radius)
            q += (Ie + Ii) * dt
            
    # Save final step
    if not escaped and idx_out < est_size:
         curr_Ie, curr_Ii = calc_oml_currents(q, ne, ni, radius)
         t_out[idx_out] = n_steps * dt
         x_out[idx_out] = x
         z_out[idx_out] = z
         q_out[idx_out] = q
         ne_out[idx_out] = ne
         ni_out[idx_out] = ni
         ie_out[idx_out] = curr_Ie
         ii_out[idx_out] = curr_Ii
         idx_out += 1
         
    return t_out[:idx_out], x_out[:idx_out], z_out[:idx_out], vx_out[:idx_out], vz_out[:idx_out], q_out[:idx_out], ne_out[:idx_out], ni_out[:idx_out], ie_out[:idx_out], ii_out[:idx_out], escaped

# --- Main Wrapper ---
from scipy.optimize import brentq

# Helper for initial charge (Python side)
def current_balance_func_py(q, r_d, ne, v_the, ni, v_thi):
    kTe_J, kTi_J = Te_eV * E_CHARGE, Ti_eV * E_CHARGE
    cap = 4.0 * np.pi * EPSILON_0 * r_d
    delta_phi = (q / cap)
    
    if delta_phi < 0:
        Ie = -np.pi * r_d**2 * E_CHARGE * ne * v_the * np.exp(E_CHARGE * delta_phi / kTe_J)
        Ii = np.pi * r_d**2 * E_CHARGE * ni * v_thi * (1.0 - E_CHARGE * delta_phi / kTi_J)
    else:
        Ie = -np.pi * r_d**2 * E_CHARGE * ne * v_the * (1.0 + E_CHARGE * delta_phi / kTe_J)
        Ii = np.pi * r_d**2 * E_CHARGE * ni * v_thi * np.exp(-E_CHARGE * delta_phi / kTi_J)
    return Ie + Ii

def solve_equilibrium_charge(ne, ni, r_d):
    kTe_J, kTi_J = Te_eV * E_CHARGE, Ti_eV * E_CHARGE
    v_the = np.sqrt(8.0 * kTe_J / (np.pi * Me))
    v_thi = np.sqrt(8.0 * kTi_J / (np.pi * Mi))
    
    n_low = -1.0e6
    n_high = 100.0
    f = lambda n: current_balance_func_py(n * E_CHARGE, r_d, ne, v_the, ni, v_thi)
    try:
        if f(n_low) * f(n_high) > 0: return -2000.0 * E_CHARGE
        n_eq = brentq(f, n_low, n_high)
        return n_eq * E_CHARGE
    except:
        return -2000.0 * E_CHARGE

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file")
    args = parser.parse_args()
    
    with open(args.input_file, 'r') as f:
        config = json.load(f)
        
    p_conf = config['particle']
    s_conf = config['simulation']
    phys_conf = config.get('physics', {})

    # Load Fields
    field_path = "unified_simulation/data/fields.npz" 
    # Handle absolute path if calling from batch
    if not os.path.exists(field_path):
        field_path = "/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation/data/fields.npz"

    fdata = np.load(field_path)
    # Ensure C-contiguous for Numba
    ex_map = np.ascontiguousarray(fdata['ex'])
    ez_map = np.ascontiguousarray(fdata['ez'])
    phi_map = np.ascontiguousarray(fdata['phi'])
    ne_map = np.ascontiguousarray(fdata['ne'])
    ni_map = np.ascontiguousarray(fdata['ni'])
    x_grid = fdata['x_grid']
    z_grid = fdata['z_grid']
    
    x0, z0 = x_grid[0], z_grid[0]
    dx, dz = 0.5, 0.5 # Verified by check_grid.py
    nx, nz = len(x_grid), len(z_grid)
    
    # Params
    mass = p_conf['mass']
    radius = p_conf['radius']
    pos = np.array(p_conf['pos_init'])
    vel = np.array(p_conf['vel_init'])
    
    dt = s_conf['dt']
    if 'n_steps' in s_conf:
        n_steps = s_conf['n_steps']
    else:
        n_steps = int(s_conf['duration'] / dt)
        
    # Mode Map
    mode_str = s_conf['charge_mode']
    mode_map = {'fixed': 0, 'deterministic': 1, 'stochastic': 2}
    mode_flag = mode_map.get(mode_str, 0)
    
    seed = s_conf.get('seed', 0)
    skip = s_conf.get('output_skip', 1000)
    include_coulomb = phys_conf.get('include_coulomb', True)
    
    # Initial Charge
    # We call get_local_info_numba ONCE here to get ne, ni for Eq charge calc
    # But get_local_info_numba is compiled, calling from python might be slow first time (compile overhead).
    # That's fine.
    _, _, _, ne0, ni0 = get_local_info_numba(pos[0], pos[1], ex_map, ez_map, phi_map, ne_map, ni_map, 
                                             x0, z0, dx, dz, nx, nz, include_coulomb)
    
    if p_conf.get('q_init', 0.0) == "equilibrium":
        q_init = solve_equilibrium_charge(ne0, ni0, radius)
        print(f"Init Eq Charge: {q_init/E_CHARGE:.1f}e")
    else:
        q_init = float(p_conf.get('q_init', 0.0))
        
    start_t = time.time()
    
    # Run JIT Simulation
    t_out, x_out, z_out, vx_out, vz_out, q_out, ne_out, ni_out, ie_out, ii_out, escaped = \
        simulation_loop(n_steps, dt, pos[0], pos[1], vel[0], vel[1], q_init, mass, radius,
                        ex_map, ez_map, phi_map, ne_map, ni_map,
                        x0, z0, dx, dz, nx, nz,
                        mode_flag, seed, skip, include_coulomb)
                        
    end_t = time.time()
    print(f"Numba Simulation Finished in {end_t - start_t:.4f} s. Escaped: {escaped}")
    
    # Save Results
    case_name = os.path.splitext(os.path.basename(args.input_file))[0]
    output_path = os.path.join(os.path.dirname(os.path.dirname(args.input_file)), "results", f"{case_name}.npz")
    # Fix output path logic: usually we put in ../results relative to input?
    # Or strict path.
    # Production Inputs are in .../production/inputs_feedback/
    # Results should be .../production/results/ (Wait, results dir is peer of inputs? No)
    # unified_sim.py puts it in unified_simulation/results/
    # Let's enforce unified_simulation/results/
    
    res_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(args.input_file))), "results")
    # Actually, hardcode the known relative path to ensure consistency
    res_dir = "unified_simulation/results"
    if not os.path.exists(res_dir):
        # Maybe absolute
        res_dir = "/LARGE0/gr20001/b37588/ionwake_2D/M3.0/M3.0_1par_long/unified_simulation/results"
        
    save_path = os.path.join(res_dir, f"{case_name}.npz")
    
    np.savez(save_path, 
             time=t_out, x=x_out, z=z_out, v=np.sqrt(vx_out**2 + vz_out**2), q=q_out,
             ne=ne_out, ni=ni_out, Ie=ie_out, Ii=ii_out, escaped=escaped, params=config)
    print(f"Saved to {save_path}")

if __name__ == "__main__":
    main()
