"""Physical inputs: the measured SM parameters and the Planck mass (GeV).

Every calculation takes them from here: the defaults of running.boundary.SMInputs (which turns
them into the MS-bar couplings at μ = M_t) and of settings.Numerics.mu_max. A model file can
still override them for its runs ("sm_inputs", and "numerics": {"mu_max": ...}).
"""

# PDG 2026 central values: F. Takahashi et al. (Particle Data Group), Int. J. Mod. Phys. A 41,
# 2630011 (2026) (cut-off date Jan. 15, 2026)
MT = 172.60             # GeV, top-quark mass, direct measurements (172.60 ± 0.27); used as the pole mass
MH = 125.13             # GeV, Higgs-boson mass (125.13 ± 0.11)
ALPHA_S_MZ = 0.1180     # α_s(M_Z), MS-bar, 5 flavours (0.1180 ± 0.0009)
MW = 80.3625            # GeV, W-boson mass (80.3625 ± 0.0077; world average without CDF)

M_PLANCK = 1.22e19      # GeV, Planck mass (not the reduced one, 2.4e18 GeV): upper end of the running
