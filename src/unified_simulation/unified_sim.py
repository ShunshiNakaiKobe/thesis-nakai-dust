import numpy as np
import os
import sys
import argparse
import json
import time
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq

# Init utils path
sys.path.append(os.path.dirname(__file__))
from utils.constants import *

def load_fields(filepath):
    """Load pre-processed field data (symmetrized)"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Field data not found at {filepath}")
    
    data = np.load(filepath)
    phi_plasma = data['phi']
    ne_map = data['ne']
    ni_map = data['ni']
    Ex = data['ex']
    Ez = data['ez']
    x_grid = data['x_grid']
    z_grid = data['z_grid']
    
    # Create Interpolators
    # RegularGridInterpolator expects (z_grid, x_grid) for data shape (nz, nx)
    interp_Ex = RegularGridInterpolator((z_grid, x_grid), Ex, bounds_error=False, fill_value=0.0)
    interp_Ez = RegularGridInterpolator((z_grid, x_grid), Ez, bounds_error=False, fill_value=0.0)
    interp_Phi = RegularGridInterpolator((z_grid, x_grid), phi_plasma, bounds_error=False, fill_value=0.0)
    interp_Ne = RegularGridInterpolator((z_grid, x_grid), ne_map, bounds_error=False, fill_value=1.0)
    interp_Ni = RegularGridInterpolator((z_grid, x_grid), ni_map, bounds_error=False, fill_value=1.0)
    
    return interp_Ex, interp_Ez, interp_Phi, interp_Ne, interp_Ni, x_grid[-1], z_grid[-1]

def get_local_info(x, z, interps, include_coulomb=True):
    # Unpack first 5, ignore grid limits
    # interps is (Ex, Ez, Phi, Ne, Ni, x_max, z_max)
    interp_Ex, interp_Ez, interp_Phi, interp_Ne, interp_Ni = interps[:5]
    
    pts = np.array([[z, x]])
    
    # Field Force (from Plasma Potential)
    ex_p = interp_Ex(pts)[0]
    ez_p = interp_Ez(pts)[0]
    phi_local = interp_Phi(pts)[0]
    ne = max(interp_Ne(pts)[0] * n0, 1e-9)
    ni = max(interp_Ni(pts)[0] * n0, 1e-9)
    
    # Coulomb Force (2D Line Charge Model)
    # E_source = K * Q_line / r
    # phi_source = - K * Q_line * ln(r)
    if include_coulomb:
        dx, dz = x - FIXED_POS_M[0], z - FIXED_POS_M[1]
        r = max(np.sqrt(dx**2 + dz**2), 1e-6)
        
        # FIXED_CHARGE_DENSITY is the linear charge density lambda
        E_mag = FIXED_CHARGE_DENSITY / (2.0 * np.pi * EPSILON_0 * r)
        phi_source = - (FIXED_CHARGE_DENSITY / (2.0 * np.pi * EPSILON_0)) * np.log(r)
        
        ex_total = ex_p + E_mag * (dx / r)
        ez_total = ez_p + E_mag * (dz / r)
        phi_total = phi_local + phi_source
    else:
        ex_total = ex_p
        ez_total = ez_p
        phi_total = phi_local
        
    return np.array([ex_total, ez_total]), phi_total, ne, ni

# --- OML Functions ---

def current_balance_func(q, r_d, ne, v_the, ni, v_thi):
    kTe, kTi = Te_eV * E_CHARGE, Ti_eV * E_CHARGE
    cap = 4.0 * np.pi * EPSILON_0 * r_d
    delta_phi = (q / cap)
    
    if delta_phi < 0:
        Ie = -np.pi * r_d**2 * E_CHARGE * ne * v_the * np.exp(E_CHARGE * delta_phi / kTe)
        Ii = np.pi * r_d**2 * E_CHARGE * ni * v_thi * (1.0 - E_CHARGE * delta_phi / kTi)
    else:
        Ie = -np.pi * r_d**2 * E_CHARGE * ne * v_the * (1.0 + E_CHARGE * delta_phi / kTe)
        Ii = np.pi * r_d**2 * E_CHARGE * ni * v_thi * np.exp(-E_CHARGE * delta_phi / kTi)
    return Ie + Ii

def solve_equilibrium_charge(phi_loc, ne, ni, r_d):
    kTe, kTi = Te_eV * E_CHARGE, Ti_eV * E_CHARGE
    v_the = np.sqrt(8.0 * kTe / (np.pi * Me))
    v_thi = np.sqrt(8.0 * kTi / (np.pi * Mi))
    
    # Solve for number of elementary charges (normalized) to allow brentq default tolerances to work
    n_low = -1.0e6
    n_high = 100.0
    
    # Wrapper for brentq
    # f needs to take n_q and return current (scaling doesn't matter for sign, but let's keep it physical)
    f = lambda n: current_balance_func(n * E_CHARGE, r_d, ne, v_the, ni, v_thi)
    
    try:
        f_low = f(n_low)
        f_high = f(n_high)
        if f_low * f_high > 0:
             # print(f"DEBUG: Bounds same sign: {f_low} {f_high}")
             return -2000.0 * E_CHARGE # Fallback
        
        n_eq = brentq(f, n_low, n_high)
        q_eq = n_eq * E_CHARGE
    except Exception as e:
        # print(f"DEBUG: EqSolver Exception: {e}")
        q_eq = -2000.0 * E_CHARGE
        
    return q_eq

def deterministic_update_charge(q, ne, ni, r_d, dt):
    kTe, kTi = Te_eV * E_CHARGE, Ti_eV * E_CHARGE
    cap = 4.0 * np.pi * EPSILON_0 * r_d
    delta_phi = (q / cap)
    
    v_the = np.sqrt(8.0 * kTe / (np.pi * Me))
    v_thi = np.sqrt(8.0 * kTi / (np.pi * Mi))
    
    if delta_phi < 0:
        Ie = -np.pi * r_d**2 * E_CHARGE * ne * v_the * np.exp(E_CHARGE * delta_phi / kTe)
        Ii = np.pi * r_d**2 * E_CHARGE * ni * v_thi * (1.0 - E_CHARGE * delta_phi / kTi)
    else:
        Ie = -np.pi * r_d**2 * E_CHARGE * ne * v_the * (1.0 + E_CHARGE * delta_phi / kTe)
        Ii = np.pi * r_d**2 * E_CHARGE * ni * v_thi * np.exp(-E_CHARGE * delta_phi / kTi)
        
    return q + (Ie + Ii) * dt

def monte_carlo_update_charge(q, ne, ni, r_d, dt):
    kTe, kTi = Te_eV * E_CHARGE, Ti_eV * E_CHARGE
    cap = 4.0 * np.pi * EPSILON_0 * r_d
    delta_phi = (q / cap)
    
    v_the = np.sqrt(8.0 * kTe / (np.pi * Me))
    v_thi = np.sqrt(8.0 * kTi / (np.pi * Mi))
    
    if delta_phi < 0:
        Ie_mag = np.pi * r_d**2 * E_CHARGE * ne * v_the * np.exp(E_CHARGE * delta_phi / kTe)
        Ii_mag = np.pi * r_d**2 * E_CHARGE * ni * v_thi * (1.0 - E_CHARGE * delta_phi / kTi)
    else:
        Ie_mag = np.pi * r_d**2 * E_CHARGE * ne * v_the * (1.0 + E_CHARGE * delta_phi / kTe)
        Ii_mag = np.pi * r_d**2 * E_CHARGE * ni * v_thi * np.exp(-E_CHARGE * delta_phi / kTi)

    avg_e = (Ie_mag / E_CHARGE) * dt
    avg_i = (Ii_mag / E_CHARGE) * dt
    
    n_e = np.random.poisson(avg_e)
    n_i = np.random.poisson(avg_i)
    
    return q - n_e * E_CHARGE + n_i * E_CHARGE


def run_simulation(config, interps, case_name):
    # Unpack config
    p_conf = config['particle']
    s_conf = config['simulation']
    phys_conf = config.get('physics', {})
    
    # Init Particle
    mass = p_conf['mass']
    radius = p_conf['radius']
    pos = np.array(p_conf['pos_init'])
    vel = np.array(p_conf['vel_init'])
    
    # Init Simulation
    dt = s_conf['dt']
    # If using steps:
    if 'n_steps' in s_conf:
        n_steps = s_conf['n_steps']
        duration = n_steps * dt
    else:
        duration = s_conf['duration']
        n_steps = int(duration / dt)
        
    mode = s_conf['charge_mode'] # 'fixed', 'deterministic', 'stochastic'
    seed = s_conf.get('seed', int(time.time()))
    np.random.seed(seed)
    
    include_coulomb = phys_conf.get('include_coulomb', True)
    
    # Init Charge
    E, phi_loc, ne, ni = get_local_info(pos[0], pos[1], interps, include_coulomb)
    
    q_init_val = p_conf.get('q_init', 0.0)
    
    if q_init_val == "equilibrium":
         charge = solve_equilibrium_charge(phi_loc, ne, ni, radius)
         print(f"Init: Calculated Eq Charge = {charge/E_CHARGE:.1f}e")
    else:
         charge = q_init_val
         
    # If explicit q_init was None and mode fixed, try calc (old logic compat)
    if mode == 'fixed' and q_init_val is None:
         charge = solve_equilibrium_charge(phi_loc, ne, ni, radius)
        
    # History
    t_hist, x_hist, z_hist, v_hist, q_hist, e_hist = [], [], [], [], [], []
    ke_hist, pe_hist = [], []
    # Diagnostics
    ne_hist, ni_hist = [], []
    Ie_hist, Ii_hist = [], []
    
    # Skip for saving
    skip = s_conf.get('output_skip', 1000)
    
    escaped = False
    
    grid_max_x = interps[5] # x_grid[-1]
    grid_max_z = interps[6] # z_grid[-1]
    
    start_t = time.time()
    
    # Helper to calc current strings for diagnostics
    def calc_currents(q, ne, ni, r_d):
        kTe, kTi = Te_eV * E_CHARGE, Ti_eV * E_CHARGE
        cap = 4.0 * np.pi * EPSILON_0 * r_d
        delta_phi = (q / cap)
        v_the = np.sqrt(8.0 * kTe / (np.pi * Me))
        v_thi = np.sqrt(8.0 * kTi / (np.pi * Mi))
        
        if delta_phi < 0:
            Ie = -np.pi * r_d**2 * E_CHARGE * ne * v_the * np.exp(E_CHARGE * delta_phi / kTe)
            Ii = np.pi * r_d**2 * E_CHARGE * ni * v_thi * (1.0 - E_CHARGE * delta_phi / kTi)
        else:
            Ie = -np.pi * r_d**2 * E_CHARGE * ne * v_the * (1.0 + E_CHARGE * delta_phi / kTe)
            Ii = np.pi * r_d**2 * E_CHARGE * ni * v_thi * np.exp(-E_CHARGE * delta_phi / kTi)
        return Ie, Ii

    for step in range(n_steps):
        # 1. Get Fields
        E, phi_loc, ne, ni = get_local_info(pos[0], pos[1], interps, include_coulomb)
        
        # 2. Output
        if step % skip == 0:
            vel_mag = np.linalg.norm(vel)
            ke = 0.5 * mass * vel_mag**2
            pe = charge * phi_loc
            
            # Calc currents for diagnostics
            curr_Ie, curr_Ii = calc_currents(charge, ne, ni, radius)
            
            t_hist.append(step * dt)
            x_hist.append(pos[0])
            z_hist.append(pos[1])
            v_hist.append(vel_mag)
            q_hist.append(charge)
            ke_hist.append(ke)
            pe_hist.append(pe)
            e_hist.append(ke + pe)
            
            ne_hist.append(ne)
            ni_hist.append(ni)
            Ie_hist.append(curr_Ie)
            Ii_hist.append(curr_Ii)
            
        # 3. Update Motion (Velocity Verlet)
        # v(t+0.5dt) = v(t) + 0.5 * a(t) * dt
        acc = (charge / mass) * E
        vel_half = vel + 0.5 * acc * dt
        
        # x(t+dt) = x(t) + v(t+0.5dt) * dt
        pos += vel_half * dt
        
        # 4. Check Boundary (before calculating new force)
        if not (0 <= pos[0] <= grid_max_x and 0 <= pos[1] <= grid_max_z):
            escaped = True
            break
            
        # Get Fields at new position (a(t+dt))
        E_new, phi_loc, ne, ni = get_local_info(pos[0], pos[1], interps, include_coulomb)
        
        # v(t+dt) = v(t+0.5dt) + 0.5 * a(t+dt) * dt
        acc_new = (charge / mass) * E_new
        vel = vel_half + 0.5 * acc_new * dt
        
        # Update E for next step (or charge update)
        E = E_new
        
        # 5. Update Charge
        if mode == 'stochastic':
            charge = monte_carlo_update_charge(charge, ne, ni, radius, dt)
        elif mode == 'deterministic':
            charge = deterministic_update_charge(charge, ne, ni, radius, dt)
        elif mode == 'fixed':
            pass
            
    end_t = time.time()
    print(f"Simulation {case_name} finished in {end_t - start_t:.2f}s. Escaped: {escaped}")
    
    # Return Dict
    return {
        'time': np.array(t_hist),
        'x': np.array(x_hist),
        'z': np.array(z_hist),
        'v': np.array(v_hist),
        'q': np.array(q_hist),
        'energy': np.array(e_hist),
        'ke': np.array(ke_hist),
        'pe': np.array(pe_hist),
        'ne': np.array(ne_hist),
        'ni': np.array(ni_hist),
        'Ie': np.array(Ie_hist),
        'Ii': np.array(Ii_hist),
        'escaped': escaped,
        'params': config
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", help="Path to input JSON file")
    args = parser.parse_args()
    
    # Load Input
    with open(args.input_file, 'r') as f:
        config = json.load(f)
        
    case_name = config.get('case_name', 'default_case')
    print(f"Running Case: {case_name}")
    
    # Load Fields
    field_file = os.path.join(os.path.dirname(__file__), 'data/fields.npz')
    print(f"Loading fields from {field_file}...")
    interps = load_fields(field_file)
    
    # Run
    result = run_simulation(config, interps, case_name)
    
    # Save
    output_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{case_name}.npz")
    
    np.savez(output_file, **result)
    print(f"Saved results to {output_file}")

if __name__ == "__main__":
    main()
