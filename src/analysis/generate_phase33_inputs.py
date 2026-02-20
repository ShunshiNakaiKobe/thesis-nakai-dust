
import json
import os
import numpy as np

OUTPUT_DIR = "inputs_phase33"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Constants
RHO_GLASS = 2000.0 # Standard density for glass/dust

def get_mass(radius, density):
    vol = (4.0/3.0) * np.pi * (radius**3)
    return vol * density

# Case Definitions
# Phase 33: Decoupled Inertia vs Size
# We want to compare:
# 1. r=10um (std mass) vs r=10um (heavy mass)
# 2. r=20um (std mass) vs r=20um (light mass)
# But user specifically asked for:
# A. r=10, mass of r=20 (Heavy)
# B. r=20, mass of r=10 (Light)

cases = [
    {
        "name": "decoupled_r10_m20",
        "radius": 10.0e-6,
        "mass_radius": 20.0e-6, # Calculate mass as if it were this size
        "description": "Radius 10um with Mass of 20um (High Inertia)"
    },
    {
        "name": "decoupled_r20_m10",
        "radius": 20.0e-6,
        "mass_radius": 10.0e-6, # Calculate mass as if it were this size
        "description": "Radius 20um with Mass of 10um (Low Inertia)"
    }
]

def generate():
    for case in cases:
        # Calculate Target Mass
        # Mass is determined by the "mass_radius" using standard density
        mass = get_mass(case['mass_radius'], RHO_GLASS)
        
        config = {
            "case_name": case['name'],
            "particle": {
                "radius": case['radius'],
                "mass": mass,
                "pos_init": [70.0, 15.5], # Start in the wake
                "vel_init": [0.0, 0.0],
                "q_init": "equilibrium", # Let sim calculate eq charge
            },
            "simulation": {
                "dt": 1e-4, # 0.1ms timestep
                "duration": 50000.0, # 50,000 seconds
                "charge_mode": "deterministic", # Use OML
                "output_interval": 10.0 # Save every 10s to keep file size manageable
            },
            "physics": {
                "include_coulomb": True 
            }
        }
        
        filepath = os.path.join(OUTPUT_DIR, f"{case['name']}.json")
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=4)
            
        print(f"Generated {filepath}")
        print(f"  Radius: {case['radius']*1e6:.1f} um")
        print(f"  Mass: {mass:.3e} kg (Equivalent to r={case['mass_radius']*1e6:.1f} um)")

if __name__ == "__main__":
    generate()
