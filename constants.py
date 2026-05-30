import numpy as np

# Physical constants
q = 1.6e-19
k = 1.38e-23
T = 300
epsilon0 = 8.854e-12

# Units
nm = 1e-9

# Material parameters
epsilon_si = 11.68 * epsilon0
epsilon_sio2 = 3.9 * epsilon0
Eg = 1.1
X_si = 4.05

sio2_bandgap = 9.0
sio2_si_conduction_band_offset = 3.1

# Geometry
tox = 5 * nm
L = 150 * nm
N = 1000

# Doping
Nd = 1e18 * 1e6
ni = 1.5e10 * 1e6

# Equilibrium carrier densities
n0 = Nd
p0 = ni**2 / Nd

# Work function
phi_b = (k*T/q) * np.log(Nd / ni)
Ef = phi_b
X_gate = X_si
phi_MS = X_gate - (X_si + Eg/2 - phi_b)
