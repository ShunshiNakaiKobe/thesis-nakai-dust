import json
import os
import argparse
import sys

# Import Constants to get defaults
sys.path.append(os.path.dirname(__file__))
from utils.constants import E_CHARGE, RADIUS as DEFAULT_RADIUS, MASS as DEFAULT_MASS

def create_input(filename, z_init=15.5, mode="deterministic", duration=200.0, dt=1.0e-4, seed=None):
    if seed is None:
        import time
        seed = int(time.time())

    # Mass scaling logic (same as before)
    # If using default 0.1um, mass is ~8e-21. 
    # If user wants 10um, we should adjust.
    # Here we assume defaults unless specified
    
    # Let's support custom radius/mass
    # For now, stick to the defaults used in 'monte_carlo_task.py' (0.1um)
    # Or should we use the 'high_response_sim.py' values (10um)?
    # The user said "one unified simulation". 
    # Usually we want flexibility.
    
    # We will use the constants from monte_carlo_task.py (0.1um) as default for now, 
    # but the JSON allows overriding.
    
    data = {
        "case_name": os.path.splitext(os.path.basename(filename))[0],
        "particle": {
            "mass": DEFAULT_MASS,
            "radius": DEFAULT_RADIUS,
            "q_init": 0.0,
            "pos_init": [70.0, z_init],
            "vel_init": [0.0, 0.0]
        },
        "simulation": {
            "dt": dt,
            "duration": duration,
            "charge_mode": mode,
            "seed": seed,
            "output_skip": 1000
        },
        "physics": {
            "include_coulomb": True
        }
    }
    
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"Created input file: {filename}")

def main():
    parser = argparse.ArgumentParser(description="Generate Input JSON")
    parser.add_argument("--filename", default="inputs/test_case.json", help="Output filename")
    parser.add_argument("--z", type=float, default=15.5, help="Z position")
    parser.add_argument("--mode", type=str, default="deterministic", choices=["fixed", "deterministic", "stochastic"], help="Charge mode")
    parser.add_argument("--duration", type=float, default=200.0, help="Duration")
    args = parser.parse_args()
    
    output_path = os.path.join(os.path.dirname(__file__), args.filename)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    create_input(output_path, z_init=args.z, mode=args.mode, duration=args.duration)

if __name__ == "__main__":
    main()
