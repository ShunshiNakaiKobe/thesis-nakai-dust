
# Physical Constants (SI Units)
EPSILON_0 = 8.8541878e-12
E_CHARGE = 1.60217663e-19
Me = 9.109e-31
Mi = 1.67e-27

# Plasma Parameters
n0 = 1.0e8          # [m^-3]
Te_eV = 13.0        # [eV]
Ti_eV = 1.0         # [eV]

# Simulation Grid (EMSES Original)
DX = 0.5            # [m]
CONVERSION_FACTOR = 1.956951 

# Source (Fixed Particle) Configuration
# Used for 2D Coulomb Force (Line Charge)
FIXED_CHARGE_DENSITY = -8.010884e-10 
FIXED_POS_GRID = (128, 31) 
FIXED_POS_M = (FIXED_POS_GRID[0] * DX, FIXED_POS_GRID[1] * DX)

# Default Particle Parameters (Standard case)
RADIUS = 0.1e-6
MASS = 8.38e-15 * (RADIUS / 10.0e-6)**3 
