"""Convert the PFS ETC emission-line S/N into the [OII] flux limit as a function of redshift.

Reads data/sensitivity/pfs_etc_snlin_1e-17.fits and writes sensitivity.dat
(redshift, flux limit [erg/s/cm^2]) and sensitivity.pdf next to it.
"""
import argparse

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

import common


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--target-sn", type=float, default=7.0,
                    help="S/N threshold to detect [OII] emitters (default: %(default)s)")
parser.add_argument("--etc", default=common.SENSITIVITY_DIR / "pfs_etc_snlin_1e-17.fits",
                    help="PFS ETC output (default: %(default)s)")
parser.add_argument("--show", action="store_true", help="show the figure in a window")
args = parser.parse_args()

targetSN = args.target_sn
lamb_OII = 372.75 # center of wavelength of [OII] doublets in [nm]

hdulist = fits.open(args.etc)
f0 = hdulist[1].header['EL_FLUX']  # input flux [erg/s/cm^2]

lamb, SN = hdulist[1].data['wavelength'], hdulist[1].data['snline_tot']
lamb, SN = lamb[SN > 0.0], SN[SN > 0.0]

hdulist.close()

plt.figure(figsize=(6.4*2.0, 4.8))

redshift = lamb/lamb_OII - 1.0
flux_limit = f0*targetSN/SN

np.savetxt(common.SENSITIVITY_FILE, np.c_[redshift, flux_limit])

plt.plot(redshift, 1e16*flux_limit, label="PFS ETC")
plt.xlabel(r"Redshift $z$", fontsize=13)
plt.ylabel(f"Flux limit (S/N $>$ {targetSN}) " + r"[$10^{-16} \, \mathrm{erg} \, \mathrm{s}^{-1} \, \mathrm{cm}^{-2}$]", fontsize=13)
plt.grid()

plt.xlim(0.0, 2.5)
plt.legend(fontsize=13)

plt.savefig(common.SENSITIVITY_DIR / "sensitivity.pdf")
if args.show:
    plt.show()
