import numpy as np
import matplotlib.pyplot as plt
import os
import sys

def load_results():
    results_dir = os.path.join(os.path.dirname(__file__), '../results')
    cases = {}
    
    # We expect Z=13.5, 14.5, 15.5, 16.5
    for z in [13.5, 14.5, 15.5, 16.5]:
        filename = f"long_run_z{z:.1f}.npz"
        path = os.path.join(results_dir, filename)
        if os.path.exists(path):
            cases[z] = np.load(path)
        else:
            print(f"Warning: {filename} not found.")
            
    return cases

def plot_trajectories(cases):
    plt.figure(figsize=(10, 6))
    
    for z, data in cases.items():
        x = data['x']
        z_pos = data['z']
        escaped = data['escaped']
        status = "Escaped" if escaped else "Trapped"
        
        plt.plot(x, z_pos, label=f"Z0={z}m ({status})", alpha=0.7)
        # Mark start
        plt.plot(x[0], z_pos[0], 'o', color='black', markersize=3)
        # Mark end
        plt.plot(x[-1], z_pos[-1], 'x', color='red', markersize=5)
        
    plt.xlabel("X Position [m]")
    plt.ylabel("Z Position [m]")
    plt.title("Particle Trajectories (10000s duration)")
    plt.axhline(15.5, color='gray', linestyle='--', alpha=0.5, label='Wake Center')
    plt.legend()
    plt.grid(True)
    
    out_path = os.path.join(os.path.dirname(__file__), "prod_trajectories.png")
    plt.savefig(out_path)
    print(f"Saved {out_path}")

def plot_time_history(cases):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    for z, data in cases.items():
        time = data['time']
        z_pos = data['z']
        q = data['q']
        
        ax1.plot(time, z_pos, label=f"Z0={z}m")
        ax2.plot(time, q, label=f"Z0={z}m")
        
    ax1.set_ylabel("Z Position [m]")
    ax1.axhline(15.5, color='gray', linestyle='--')
    ax1.grid(True)
    ax1.legend()
    ax1.set_title("Time Evolution")
    
    ax2.set_ylabel("Charge [C]")
    ax2.set_xlabel("Time [s]")
    ax2.grid(True)
    
    out_path = os.path.join(os.path.dirname(__file__), "prod_history.png")
    plt.savefig(out_path)
    print(f"Saved {out_path}")

def plot_phase_space(cases):
    plt.figure(figsize=(8, 6))
    
    for z, data in cases.items():
        z_pos = data['z']
        v = data['v']
        # We only recorded speed |v|, but let's assume primary motion is Z if X is slow?
        # Actually simulation recorded |v|. 'v' is vel_mag.
        # But wait, unified_sim saves v as magnitude?
        # "v_hist.append(vel_mag)"
        # This is a limitation for phase space (we lose sign).
        # We can reconstruct roughly if we assume Vz dominates?
        # Or better: just plot Z vs Kinetic Energy?
        
        ke = data['ke']
        plt.plot(z_pos, ke, '.', markersize=1, alpha=0.3, label=f"Z0={z}m")

    plt.xlabel("Z Position [m]")
    plt.ylabel("Kinetic Energy [J]")
    plt.title("Phase Space Approximation (Z vs KE)")
    plt.grid(True)
    plt.legend()
    
    out_path = os.path.join(os.path.dirname(__file__), "prod_phase_space.png")
    plt.savefig(out_path)
    print(f"Saved {out_path}")

def analyze_cases(cases):
    print("\n--- Quantitative Analysis ---")
    print(f"{'Case(Z0)':<10} | {'Status':<10} | {'Avg Q [e]':<12} | {'Std Q [e]':<12} | {'Period [s]':<10} | {'Amp [m]':<10}")
    print("-" * 80)
    
    from scipy.signal import find_peaks

    for z, data in cases.items():
        time = data['time']
        z_pos = data['z']
        q = data['q']
        escaped = data['escaped']
        status = "Escaped" if escaped else "Trapped"
        
        # Charge Stats (in elementary charge)
        q_e = q / 1.602e-19
        avg_q = np.mean(q_e)
        std_q = np.std(q_e)
        
        # Oscillation Metrics (only if trapped or long enough)
        period = np.nan
        amp = np.nan
        
        if not escaped or len(time) > 1000:
            # Simple peak finding for Z
            # Remove DC component for peak finding
            z_detrend = z_pos - np.mean(z_pos)
            peaks, _ = find_peaks(z_detrend, height=0)
            
            if len(peaks) > 1:
                # Average time diff between peaks
                peak_times = time[peaks]
                periods = np.diff(peak_times)
                period = np.mean(periods)
                
                # Amplitude (approx half range)
                amp = (np.max(z_pos) - np.min(z_pos)) / 2.0

        print(f"{z:<10} | {status:<10} | {avg_q:<12.1f} | {std_q:<12.1f} | {period:<10.3f} | {amp:<10.3f}")

def main():
    cases = load_results()
    if not cases:
        print("No cases loaded.")
        return
        
    analyze_cases(cases)
    plot_trajectories(cases)
    plot_time_history(cases)
    plot_phase_space(cases)

if __name__ == "__main__":
    main()
