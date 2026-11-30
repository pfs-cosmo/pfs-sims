"""Plot the number density of FS2 PFS targets and [OII] ELGs against the observed PFS n(z)."""
import numpy as np
import matplotlib.pyplot as plt

import common


d = np.loadtxt(common.DATA_DIR / "number_density_model3.dat")
z, nz_elg, nz_tar = d[:, 0], d[:, 1], d[:, 2]
plt.plot(z, nz_tar, c="C0", label="PFS targets (FS2)")
plt.plot(z, nz_elg, c="C1", label="PFS [OII] ELG (FS2, model3)")

#d = np.loadtxt(common.DATA_DIR / "number_density_model1.dat")
#z, nz_elg, nz_tar = d[:, 0], d[:, 1], d[:, 2]
#plt.plot(z, nz_elg, c="C1", ls="--", label="PFS [OII] ELG (FS2, model1)")

d = np.loadtxt(common.DATA_DIR / "nz_pfs_main.dat")
zmid, nz_obs = d[:, 0], d[:, 1]
plt.plot(zmid[:4], nz_obs[:4], c="C2", label="Observed")
plt.plot(zmid[3:], nz_obs[3:], c="C2", ls="--")

plt.yscale('log')
plt.xlabel(r"$z$", fontsize=15)
plt.ylabel(r"$n(z) \ [(h^{-1} \mathrm{Mpc})^{-3}]$", fontsize=15)
plt.xlim(0.5, 2.5)

plt.grid()
plt.legend()
plt.tight_layout()

plt.show()
