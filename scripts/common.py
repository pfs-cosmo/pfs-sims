"""Shared configuration and helpers for the FS2 -> PFS mock ELG pipeline.

Scripts in this directory import it directly (``import common``); notebooks do

    import sys; sys.path.insert(0, "../scripts")
    import common
"""
import os
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from scipy.interpolate import splev, splrep


# ---------------------------------------------------------------- paths
REPO_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_DIR / "data"
OUTPUT_DIR = REPO_DIR / "output"
# Flagship 2 catalogues; override with the environment variable FS2_PFS_DIR
# (e.g. /lustre/work/osatokn/FS2_PFS on the cluster).
FS2_DIR = Path(os.environ.get("FS2_PFS_DIR", REPO_DIR / "catalogs"))

SENSITIVITY_DIR = DATA_DIR / "sensitivity"
SENSITIVITY_FILE = SENSITIVITY_DIR / "sensitivity.dat"

TARGETS_NAME = "FS2_PFS_Targets.fits"
HALOS_NAME = "FS2_DM_M200c1e11.fits"
CATALOGUE_NAME = "FS2_PFS_ELG_catalogue.fits"
RANDOM_NAME = "FS2_PFS_random_{:02d}.fits"

DEFAULT_CUTOUT = "30x30deg2_cutout"

# footprint of the PFS cosmology survey: HSC full-depth full-colour window (HEALPix, nside=1024)
FOOTPRINT_FILE = DATA_DIR / "fdfc_hp_window.fits"
# fiber-assignment runs (inputs, netflow outputs, merged results), one directory per run
FA_DIR = OUTPUT_DIR / "fa"
DEFAULT_FA_RUN = "fs2_fdfc"


def cutout_dir(cutout=DEFAULT_CUTOUT):
    """Directory holding the ELG catalogue and randoms of a cutout."""
    return FS2_DIR / cutout


def catalogue_path(cutout=DEFAULT_CUTOUT):
    return cutout_dir(cutout) / CATALOGUE_NAME


def random_path(cutout=DEFAULT_CUTOUT, ireal=0):
    return cutout_dir(cutout) / RANDOM_NAME.format(ireal)


def output_dir(cutout=DEFAULT_CUTOUT, create=False):
    """Directory for measurements (xi, pk) of a cutout; mirrors FS2_DIR/<cutout>."""
    path = OUTPUT_DIR / cutout
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------- survey configuration
# Flagship 2 cosmology
H = 0.67
OMEGA_M = 0.319
cosmo = FlatLambdaCDM(H0=100.0*H, Om0=OMEGA_M)
# further parameters, needed for the linear power spectrum
OMEGA_B = 0.049
SIGMA8 = 0.831
NS = 0.96

# redshift range of PFS [OII] ELGs and the bins used for clustering measurements
ZMIN, ZMAX = 0.6, 2.3
ZBIN_EDGES = [0.6, 0.9, 1.2, 1.5, 1.9, 2.3]
ZBINS = list(zip(ZBIN_EDGES[:-1], ZBIN_EDGES[1:]))

# footprint of the cutout [deg]; the full FS2 octant is RA 145-235, Dec 0-90
RA_RANGE = (145.0, 175.0)
DEC_RANGE = (0.0, 30.0)
FS2_RA_RANGE = (145.0, 235.0)
FS2_DEC_RANGE = (0.0, 90.0)

# Placement of the FS2 octant on the sky for the PFS fields. The PFS cosmology fields (HSC wide)
# straddle the equator, i.e. the edge of the octant, so the FS2 galaxies are rotated on the sky
# to put each field inside the octant. Clustering is not affected: only the angular positions
# rotate, the redshifts and hence the lines of sight stay as they are.
#   shift: rotation about the pole, sky RA = FS2 RA + shift on the equator [deg]
#   tilt:  then the Dec = 0 edge of the octant is tipped south by this angle at its midpoint [deg]
#   ra_range, dec_range: box containing the field on the sky (the RA range may wrap through 0)
# spring: the field is 97 deg long. Two directions inside an octant are at most 90 deg apart, so
#         no rotation fits it into the octant; it is covered by two rotations of about equal size
#         that join in the middle of the field, at RA = 177: "spring_west" and "spring_east".
#         The galaxy distributions on the two sides of the join are unrelated.
# autumn: one rotation covers it.
# The three placements use separate parts of the octant (FS2 declinations 2-9, 37-48 and 11-28
# deg), so no galaxy is used twice and the pieces are independent volumes.
FIELDS = {
    "spring_west": {"shift": -37.3, "tilt": 4.0, "ra_range": (100.0, 177.0), "dec_range": (-20.0, 20.0)},
    "spring_east": {"shift": 11.3, "tilt": 43.5, "ra_range": (177.0, 260.0), "dec_range": (-20.0, 20.0)},
    "autumn": {"shift": 175.0, "tilt": 22.0, "ra_range": (300.0, 60.0), "dec_range": (-20.0, 20.0)},
}
# sky regions of the survey for plots and summaries: RA range (may wrap through 0)
REGIONS = {"spring": (100.0, 260.0), "autumn": (300.0, 60.0)}

# PFS field of view on the sky: a hexagon with two vertices on the north-south line through the
# pointing centre (position angle 90 deg, as used by the cosmology survey). The circumradius is
# chosen such that the hexagon contains every fibre netflow assigned in a 20-pointing test run;
# the surface density of assigned fibres drops to zero between 0.700 and 0.705 deg.
FOV_RADIUS = 0.705
# Cells across the stacked focal-plane map of a fiber-assignment run: 0.024 deg each, about the fibre pitch.
FOCAL_PLANE_CELLS = 60
# Separate maps for the first, the second and the later pointings that cover a target.
FOCAL_PLANE_PASSES = 3
# individual weights of the targets with a fibre (fa_weights): a target without a fibre is shared among this many
# nearest targets with one. Four keep the weighted sample unbiased against the density of galaxies down to the
# 0.05 deg of the theta-cut, with a third of the weight scatter of single nearest-neighbour weights.
FA_WEIGHT_NEIGHBOURS = 4


# ---------------------------------------------------------------- geometry
def footprint_fsky(ra_range=RA_RANGE, dec_range=DEC_RANGE):
    """Sky fraction of a rectangular (RA, Dec) footprint given in degrees."""
    ra_min, ra_max = ra_range
    dec_min, dec_max = dec_range
    Omega = (np.radians(ra_max) - np.radians(ra_min)) * (np.sin(np.radians(dec_max)) - np.sin(np.radians(dec_min))) # steradian
    return Omega/(4.0*np.pi)


def shell_volumes(zbins, fsky=1.0):
    """Comoving volume [(Mpc/h)^3] of the redshift shells bounded by zbins."""
    x = cosmo.comoving_distance(zbins).value * H
    dV = 4.0/3.0 * np.pi * (x[1:]**3 - x[:-1]**3)
    return dV * fsky


def sky_to_cartesian(ra, dec, redshift):
    """(RA [deg], Dec [deg], z) -> comoving positions [Mpc/h], shape (N, 3)."""
    comoving_distance = cosmo.comoving_distance(redshift)
    coords = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, distance=comoving_distance)
    X = coords.cartesian.x.value * H
    Y = coords.cartesian.y.value * H
    Z = coords.cartesian.z.value * H
    return np.array([X, Y, Z]).T


# ---------------------------------------------------------------- placement of FS2 on the sky
def unit_vectors(ra, dec):
    """(RA, Dec) [deg] -> unit vectors, shape (N, 3)."""
    ra, dec = np.radians(np.atleast_1d(ra)), np.radians(np.atleast_1d(dec))
    return np.column_stack((np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)))


def vectors_to_radec(vec):
    """Unit vectors, shape (N, 3) -> (RA, Dec) [deg] with RA in [0, 360)."""
    return np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 360.0, np.degrees(np.arcsin(np.clip(vec[:, 2], -1.0, 1.0)))


def field_rotation(field):
    """Rotation matrix M of a field of FIELDS: sky vector = M @ FS2 vector."""
    shift, tilt = np.radians(FIELDS[field]["shift"]), np.radians(FIELDS[field]["tilt"])
    rot_z = np.array([[np.cos(shift), -np.sin(shift), 0.0], [np.sin(shift), np.cos(shift), 0.0], [0.0, 0.0, 1.0]])
    # axis on the equator, 90 deg west of the midpoint of the Dec = 0 edge; a rotation by -tilt
    # about it moves that midpoint south
    ra_axis = np.radians(0.5*(FS2_RA_RANGE[0] + FS2_RA_RANGE[1]) - 90.0) + shift
    a = np.array([np.cos(ra_axis), np.sin(ra_axis), 0.0])
    cross = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    rot_tilt = np.cos(tilt)*np.eye(3) - np.sin(tilt)*cross + (1.0 - np.cos(tilt))*np.outer(a, a)
    return rot_tilt @ rot_z


def fs2_to_sky(ra, dec, field):
    """Positions in the FS2 catalogue -> positions on the sky for a field of FIELDS [deg]."""
    return vectors_to_radec(unit_vectors(ra, dec) @ field_rotation(field).T)


def sky_to_fs2(ra, dec, field):
    """Inverse of fs2_to_sky."""
    return vectors_to_radec(unit_vectors(ra, dec) @ field_rotation(field))


def in_ra_range(ra, ra_range):
    """Boolean array: RA inside (min, max) [deg]; min > max means a range through RA = 0."""
    lo, hi = ra_range
    ra = np.asarray(ra) % 360.0
    return (ra > lo) & (ra < hi) if lo <= hi else (ra > lo) | (ra < hi)


def in_field(ra, dec, field):
    """Boolean array: is the sky position inside the box of a field of FIELDS?"""
    dec = np.asarray(dec)
    dec_min, dec_max = FIELDS[field]["dec_range"]
    return in_ra_range(ra, FIELDS[field]["ra_range"]) & (dec > dec_min) & (dec < dec_max)


def octant_depth(ra, dec):
    """Angular distance [deg] of FS2 positions from the nearest edge of the octant (negative outside)."""
    edges = unit_vectors([FS2_RA_RANGE[0], FS2_RA_RANGE[1], 0.0], [0.0, 0.0, 90.0])
    return np.degrees(np.arcsin(np.clip((unit_vectors(ra, dec) @ edges.T).min(axis=1), -1.0, 1.0)))


def in_placed_octant(ra, dec, margin=0.0):
    """Boolean array: does a sky position have FS2 galaxies, i.e. is it in the box of a field and
    at least margin [deg] inside the octant as placed for that field?"""
    ra, dec = np.atleast_1d(ra), np.atleast_1d(dec)
    inside = np.zeros(ra.shape, dtype=bool)
    for field in FIELDS:
        idx = np.flatnonzero(in_field(ra, dec, field))
        inside[idx] = octant_depth(*sky_to_fs2(ra[idx], dec[idx], field)) >= margin
    return inside


def disc_in_placed_octant(ra, dec, radius, npoints=36):
    """Boolean array: do FS2 galaxies cover the whole disc of the given radius [deg] around each
    sky position? Tested at the centre and at npoints positions on the rim; the disc may lie
    across the join of two placements."""
    centre = unit_vectors(ra, dec)
    east = np.cross([0.0, 0.0, 1.0], centre)
    east /= np.linalg.norm(east, axis=1)[:, None]
    north = np.cross(centre, east)
    covered = in_placed_octant(ra, dec)
    for phi in np.linspace(0.0, 2.0*np.pi, npoints, endpoint=False):
        rim = np.cos(np.radians(radius))*centre + np.sin(np.radians(radius))*(np.cos(phi)*north + np.sin(phi)*east)
        covered &= in_placed_octant(*vectors_to_radec(rim))
    return covered


# ---------------------------------------------------------------- survey footprint
class Footprint:
    """Boolean HEALPix map of the survey footprint (e.g. the HSC full-depth full-colour window)."""

    def __init__(self, path=FOOTPRINT_FILE):
        with fits.open(path) as hdulist:
            header = hdulist[1].header
            self.mask = np.asarray(hdulist[1].data.field(0)).ravel() > 0
        self.nside = int(header["NSIDE"])
        self.nest = header["ORDERING"].strip().upper().startswith("NEST")
        if self.mask.size != 12*self.nside**2:
            raise ValueError("{}: map size does not match NSIDE={}".format(path, self.nside))

    @property
    def pixel_area(self):
        """Pixel area [deg^2]."""
        import healpy as hp
        return hp.nside2pixarea(self.nside, degrees=True)

    def pixels(self, ra, dec):
        import healpy as hp
        return hp.ang2pix(self.nside, ra, dec, nest=self.nest, lonlat=True)

    def contains(self, ra, dec):
        """Boolean array: is (RA, Dec) [deg] inside the footprint?"""
        return self.mask[self.pixels(ra, dec)]

    def pixel_centres(self):
        """(RA, Dec) [deg] of the centres of all pixels of the map."""
        import healpy as hp
        return hp.pix2ang(self.nside, np.arange(self.mask.size), nest=self.nest, lonlat=True)

    def discs(self, ra, dec, radius):
        """Boolean map of the pixels whose centre lies within radius [deg] of any of the points."""
        import healpy as hp
        covered = np.zeros(self.mask.size, dtype=bool)
        for vec in hp.ang2vec(np.atleast_1d(ra), np.atleast_1d(dec), lonlat=True):
            covered[hp.query_disc(self.nside, vec, np.radians(radius), nest=self.nest)] = True
        return covered

    def sample(self, n, pixels=None, rng=np.random):
        """n points uniform on the sphere inside the given pixels (boolean map; default: the footprint).

        A pixel is drawn at random, then one of its sub-pixels at the finest HEALPix resolution
        (nside = 2^29, below a milliarcsecond); the point is the centre of that sub-pixel.
        """
        import healpy as hp
        pix = np.flatnonzero(self.mask if pixels is None else pixels)
        if not self.nest:
            pix = hp.ring2nest(self.nside, pix)
        nsub = np.int64(4)**(29 - int(np.log2(self.nside)))
        randint = getattr(rng, "integers", None) or rng.randint
        sub = rng.choice(pix, n).astype(np.int64)*nsub + randint(0, nsub, n, dtype=np.int64)
        return hp.pix2ang(2**29, sub, nest=True, lonlat=True)


def tangent_plane(ra, dec, ra0, dec0):
    """Gnomonic projection of (RA, Dec) about (ra0, dec0): offsets [deg] towards east and north."""
    ra, dec, ra0, dec0 = (np.radians(x) for x in (ra, dec, ra0, dec0))
    cosc = np.sin(dec0)*np.sin(dec) + np.cos(dec0)*np.cos(dec)*np.cos(ra - ra0)
    xi = np.cos(dec)*np.sin(ra - ra0)/cosc
    eta = (np.cos(dec0)*np.sin(dec) - np.sin(dec0)*np.cos(dec)*np.cos(ra - ra0))/cosc
    return np.degrees(xi), np.degrees(eta)


def in_fov(ra, dec, ra0, dec0, radius=FOV_RADIUS):
    """Boolean array: is (RA, Dec) inside the hexagonal PFS field of view centred on (ra0, dec0)?"""
    xi, eta = tangent_plane(ra, dec, ra0, dec0)
    apothem = 0.5*np.sqrt(3.0)*radius
    return (np.abs(xi) <= apothem) & (0.5*np.abs(xi) + 0.5*np.sqrt(3.0)*np.abs(eta) <= apothem)


def count_fov_coverage(ra, dec, ppc_ra, ppc_dec, radius=FOV_RADIUS):
    """Number of pointings whose hexagonal field of view contains each (RA, Dec)."""
    from scipy.spatial import cKDTree

    ra, dec = np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
    tree = cKDTree(unit_vectors(ra, dec))
    chord = 2.0*np.sin(0.5*np.radians(radius))
    ncover = np.zeros(ra.size, dtype=np.int16)
    for ra0, dec0, idx in zip(ppc_ra, ppc_dec, tree.query_ball_point(unit_vectors(ppc_ra, ppc_dec), chord)):
        idx = np.asarray(idx, dtype=np.int64)
        ncover[idx[in_fov(ra[idx], dec[idx], ra0, dec0, radius)]] += 1
    return ncover


def _covered_targets(ra, dec, ppc_ra, ppc_dec, radius):
    """For each pointing: indices of the positions inside its field of view and their focal-plane offsets [deg]."""
    from scipy.spatial import cKDTree

    tree = cKDTree(unit_vectors(ra, dec))
    chord = 2.0*np.sin(0.5*np.radians(radius))
    apothem = 0.5*np.sqrt(3.0)*radius
    for j, idx in enumerate(tree.query_ball_point(unit_vectors(ppc_ra, ppc_dec), chord)):
        idx = np.asarray(idx, dtype=np.int64)
        xi, eta = tangent_plane(ra[idx], dec[idx], ppc_ra[j], ppc_dec[j])
        inside = (np.abs(xi) <= apothem) & (0.5*np.abs(xi) + 0.5*np.sqrt(3.0)*np.abs(eta) <= apothem)
        yield j, idx[inside], xi[inside], eta[inside]


def stack_focal_plane(ra, dec, assigned_ppc, ppc_index, ppc_ra, ppc_dec, ncell=FOCAL_PLANE_CELLS, radius=FOV_RADIUS):
    """Fibre assignment as a function of position in the focal plane, summed over pointings.

    assigned_ppc is, per target, the index of the pointing that observed it (-1: none); ppc_index, ppc_ra,
    ppc_dec describe the pointings in the order in which they were assigned (netflow does one pointing after
    the other and leaves out targets that already have a fibre). Returns the cell edges [deg] (offsets east and
    north of the pointing centre) and two stacks of FOCAL_PLANE_PASSES maps: the number of targets in the field
    of view that had no fibre yet, and the number of them that this pointing gave one. The maps are separate
    for the first, the second and the later pointings that cover a target. Their ratio is the chance of a
    target to get a fibre in that pass; it shows the gaps and dead positions of the focal plane, which are the
    same in every pointing."""
    ra, dec = np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
    if np.any(np.diff(ppc_index) <= 0):
        raise ValueError("pointings must be given in the order of assignment")
    edges = np.linspace(-1.02*radius, 1.02*radius, ncell + 1)
    n_free, n_got = np.zeros((FOCAL_PLANE_PASSES, ncell, ncell)), np.zeros((FOCAL_PLANE_PASSES, ncell, ncell))
    passes = np.zeros(ra.size, dtype=np.int16)          # pointings that have covered each target so far
    for j, idx, xi, eta in _covered_targets(ra, dec, ppc_ra, ppc_dec, radius):
        free = (assigned_ppc[idx] < 0) | (assigned_ppc[idx] >= ppc_index[j])
        got = assigned_ppc[idx] == ppc_index[j]
        rank = np.minimum(passes[idx], FOCAL_PLANE_PASSES - 1)
        for k in range(FOCAL_PLANE_PASSES):
            n_free[k] += np.histogram2d(xi[free & (rank == k)], eta[free & (rank == k)], bins=[edges, edges])[0]
            n_got[k] += np.histogram2d(xi[got & (rank == k)], eta[got & (rank == k)], bins=[edges, edges])[0]
        passes[idx] += 1
    return edges, n_free, n_got


def fa_probability_path(run=DEFAULT_FA_RUN):
    """Table with the number of netflow realisations that gave each target a fibre (written by fa_probability.py)."""
    return FA_DIR / run / "fa_probability.fits"


def fa_reach_path(run=DEFAULT_FA_RUN):
    """Stacked focal-plane maps of where a target can get a fibre at all (written by fa_probability.py)."""
    return FA_DIR / run / "fa_reach.npz"


def load_reach(run=DEFAULT_FA_RUN, min_targets=50):
    """Cell edges [deg] and the fraction of targets that a pointing can give a fibre at all, across the focal
    plane: of the targets at a position in the field of view, the fraction that this pointing gave a fibre in at
    least one of the netflow realisations. It is below one in the gaps between the spectrograph sectors, at dead
    positions and at the rim. Cells with fewer than min_targets take the value of the nearest cell that has enough.
    The map has a leading axis of length one, so that expected_completeness(ra, dec, ppc_ra, ppc_dec, *load_reach())
    returns the chance that at least one of the pointings covering a position can reach it."""
    from scipy.ndimage import distance_transform_edt

    f = np.load(fa_reach_path(run))
    good = f["n_cover"] >= min_targets
    reach = np.where(good, f["n_reach"]/np.maximum(f["n_cover"], 1.0), 0.0)
    reach = reach[tuple(distance_transform_edt(~good, return_distances=False, return_indices=True))]
    return f["edges"], reach[None]


def reach_calibration(model, ncover, reached, nbins=20, min_per_bin=5000):
    """Calibration of the reachable fraction from the focal-plane maps on the targets: for each number of covering
    pointings, the fraction of targets that got a fibre in at least one realisation (reached) in quantile bins
    of the value from the maps (model). Returns the coverage levels and, per level, the bin means of the model
    and the fractions, padded to nbins by repeating the last bin."""
    levels = np.unique(ncover[ncover > 0])
    x, y = np.zeros((len(levels), nbins)), np.zeros((len(levels), nbins))
    for i, n in enumerate(levels):
        s = ncover == n
        nb = int(np.clip(s.sum()//min_per_bin, 1, nbins))
        q = np.quantile(model[s], np.linspace(0.0, 1.0, nb + 1))
        b = np.clip(np.searchsorted(q, model[s], side="right") - 1, 0, nb - 1)
        count = np.bincount(b, minlength=nb)
        xs = np.bincount(b, weights=model[s], minlength=nb)[count > 0]/count[count > 0]
        ys = np.bincount(b, weights=reached[s].astype(np.float64), minlength=nb)[count > 0]/count[count > 0]
        x[i], y[i] = np.pad(xs, (0, nbins - len(xs)), mode="edge"), np.pad(ys, (0, nbins - len(ys)), mode="edge")
    return levels, x, y


def reachability(ra, dec, ppc_ra, ppc_dec, run=DEFAULT_FA_RUN):
    """Chance that a target at (RA, Dec) can get a fibre at all, and the number of pointings covering it.

    One minus the product, over the covering pointings, of the chance that a pointing cannot reach its position
    in the focal plane (load_reach), calibrated per number of covering pointings on the fraction of targets that
    got a fibre in at least one netflow realisation (fa_probability.py). This is what the randoms of a sample
    with inverse-probability weights have to follow: the weights restore every target that can get a fibre,
    and no weight restores the others."""
    model, ncover = expected_completeness(ra, dec, ppc_ra, ppc_dec, *load_reach(run))
    f = np.load(fa_reach_path(run))
    levels, out = f["cal_levels"], np.zeros(model.shape)
    for n in np.unique(ncover[ncover > 0]):
        # a coverage without calibration: as the highest one below it
        i = max(np.searchsorted(levels, n, side="right") - 1, 0)
        s = ncover == n
        out[s] = np.interp(model[s], f["cal_x"][i], f["cal_y"][i])
    return out, ncover


def fa_focal_plane_path(run=DEFAULT_FA_RUN, seed=0):
    """Stacked focal-plane maps of a fiber-assignment run (written by merge_fa.py)."""
    return FA_DIR / run / "fa_focal_plane_v{}.npz".format(seed)


def load_focal_plane(run=DEFAULT_FA_RUN, seed=0, min_targets=200):
    """Cell edges [deg] and, for the first, second and later pass over a target, the chance across the focal
    plane that a target without a fibre gets one.

    A given pass does not populate the whole focal plane: where neighbouring pointings overlap by half a
    field of view, one half of the field always sees targets for the first time and the other half for the
    second. Cells with fewer than min_targets in a pass take the map of all passes together, scaled to the
    level of that pass; cells with too few targets in all passes (outside the hexagon, or cut by its edge)
    take the value of the nearest cell that has enough."""
    from scipy.ndimage import distance_transform_edt

    f = np.load(fa_focal_plane_path(run, seed))
    n_free, n_got = f["n_free"], f["n_got"]
    all_free, all_got = n_free.sum(axis=0), n_got.sum(axis=0)
    good = all_free >= min_targets
    pooled = np.where(good, all_got/np.maximum(all_free, 1.0), 0.0)
    pooled = pooled[tuple(distance_transform_edt(~good, return_distances=False, return_indices=True))]
    chance = np.zeros(n_free.shape)
    for k in range(len(n_free)):
        good = n_free[k] >= min_targets
        # level of this pass relative to all passes, over the targets of this pass
        scale = n_got[k].sum()/max(np.sum(n_free[k]*pooled), 1.0)
        chance[k] = np.clip(np.where(good, n_got[k]/np.maximum(n_free[k], 1.0), scale*pooled), 0.0, 1.0)
    return f["edges"], chance


def expected_completeness(ra, dec, ppc_ra, ppc_dec, edges, chance, radius=FOV_RADIUS):
    """Chance of a target at (RA, Dec) to get a fibre, as fixed by the pointings alone: one minus the product,
    over the pointings that cover it in their order of assignment, of the chance to be left without a fibre at
    its position in the focal plane of that pointing (load_focal_plane). Also returns the number of covering
    pointings. This is the density of the fibre-assigned sample relative to all targets that a random catalogue
    should follow; it does not contain the dependence of the completeness on the local density of targets."""
    ra, dec = np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
    left, passes = np.ones(ra.size), np.zeros(ra.size, dtype=np.int16)
    ncell = len(edges) - 1
    for j, idx, xi, eta in _covered_targets(ra, dec, ppc_ra, ppc_dec, radius):
        ix = np.clip(np.searchsorted(edges, xi, side="right") - 1, 0, ncell - 1)
        iy = np.clip(np.searchsorted(edges, eta, side="right") - 1, 0, ncell - 1)
        left[idx] *= 1.0 - chance[np.minimum(passes[idx], len(chance) - 1), ix, iy]
        passes[idx] += 1
    return 1.0 - left, passes


def fa_weights(ra, dec, assigned, expected, neighbours=FA_WEIGHT_NEIGHBOURS):
    """Weights of the targets with a fibre that make them represent all targets (zero for those without).

    Every target stands for its expected completeness from the pointings (expected_completeness). A target
    with a fibre keeps its own value; one without shares its value equally among the nearest targets with a
    fibre on the sky (`neighbours` of them). The sum of the weights over any region much larger than the
    distance to these neighbours (0.01-0.02 deg) then equals the sum of `expected` over all targets in it,
    whatever the local density of targets did to the chance of getting a fibre. Fibre assignment does not
    know the redshifts, so the same holds on average for the targets of any redshift bin: the weighted
    sample follows randoms weighted by `expected`."""
    from scipy.spatial import cKDTree
    ra, dec = np.radians(np.asarray(ra, dtype=np.float64)), np.radians(np.asarray(dec, dtype=np.float64))
    assigned, expected = np.asarray(assigned, dtype=bool), np.asarray(expected, dtype=np.float64)
    pos = np.column_stack([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)])
    index = np.flatnonzero(assigned)
    weight = np.where(assigned, expected, 0.0)
    _, nearest = cKDTree(pos[index]).query(pos[~assigned], k=neighbours, workers=-1)
    nearest = nearest.reshape(len(nearest), -1)
    for column in nearest.T:
        np.add.at(weight, index[column], expected[~assigned]/neighbours)
    return weight


def fa_result_path(run=DEFAULT_FA_RUN, seed=0):
    """Table of science targets with the fiber-assignment result (written by merge_fa.py)."""
    return FA_DIR / run / "fa_result_v{}.fits".format(seed)


def load_fa_pointings(run=DEFAULT_FA_RUN):
    """(RA, Dec) [deg] of the pointing centres of a fiber-assignment run."""
    from astropy.table import Table
    ppc = Table.read(FA_DIR / run / "data_raw" / "ppcList.ecsv", format="ascii.ecsv")
    return np.array(ppc["ppc_ra"], dtype=np.float64), np.array(ppc["ppc_dec"], dtype=np.float64)


class Survey:
    """Region of the sky of a mock PFS survey: the footprint map, where FS2 galaxies have been
    placed (FIELDS), optionally cut to an (RA, Dec) range and to the fields of view of pointings.

    footprint: Footprint; pointings: (RA, Dec) [deg] of pointing centres, or None;
    ra_range (may wrap through 0), dec_range: (min, max) [deg], or None.
    """

    def __init__(self, footprint, pointings=None, ra_range=None, dec_range=None):
        self.footprint = footprint
        self.pointings = pointings
        self.ra_range = ra_range
        self.dec_range = dec_range

    def contains(self, ra, dec):
        """Boolean array: is the sky position (RA, Dec) [deg] inside the survey?"""
        ra, dec = np.atleast_1d(ra), np.atleast_1d(dec)
        inside = self.footprint.contains(ra, dec)
        if self.ra_range is not None:
            inside &= in_ra_range(ra, self.ra_range)
        if self.dec_range is not None:
            inside &= (dec > self.dec_range[0]) & (dec < self.dec_range[1])
        idx = np.flatnonzero(inside)
        inside[idx] = in_placed_octant(ra[idx], dec[idx])
        if self.pointings is not None:
            idx = np.flatnonzero(inside)
            inside[idx] = count_fov_coverage(ra[idx], dec[idx], *self.pointings) > 0
        return inside

    def from_fs2(self, ra, dec):
        """Place FS2 galaxies on the sky. Returns (RA, Dec, inside): sky positions [deg] and
        whether the galaxy is inside the survey. Positions of galaxies outside are meaningless."""
        ra, dec = np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
        sky_ra, sky_dec = np.zeros(ra.size), np.zeros(ra.size)
        inside = np.zeros(ra.size, dtype=bool)
        for field in FIELDS:
            field_ra, field_dec = fs2_to_sky(ra, dec, field)
            idx = np.flatnonzero(in_field(field_ra, field_dec, field))
            idx = idx[self.contains(field_ra[idx], field_dec[idx])]
            if inside[idx].any():
                raise ValueError("FS2 galaxies are used in more than one field; change FIELDS.")
            sky_ra[idx], sky_dec[idx], inside[idx] = field_ra[idx], field_dec[idx], True
        return sky_ra, sky_dec, inside

    def uniform(self, n, rng=np.random):
        """n points uniform on the sphere inside the survey: (RA, Dec) [deg]."""
        ra_out, dec_out, n_out, fraction = [], [], 0, 0.8
        while n_out < n:
            ra, dec = self.footprint.sample(int(1.05*(n - n_out)/fraction) + 1000, rng=rng)
            inside = self.contains(ra, dec)
            fraction = max(inside.mean(), 1e-3)
            ra_out.append(ra[inside])
            dec_out.append(dec[inside])
            n_out += int(inside.sum())
        return np.concatenate(ra_out)[:n], np.concatenate(dec_out)[:n]

    def fsky(self, n=4_000_000, seed=1):
        """Sky fraction of the survey: Monte Carlo estimate with n points (error about 1/sqrt(n))."""
        ra, dec = self.footprint.sample(n, rng=np.random.default_rng(seed))
        return self.footprint.mask.mean()*self.contains(ra, dec).mean()


def make_survey(ra_range=None, dec_range=None, footprint_path=None, fa_run=None):
    """Survey region for the footprint options shared by make_catalogue.py and make_random.py,
    or None for a plain rectangular cutout in FS2 coordinates (no footprint map, no
    fiber-assignment run). A fiber-assignment run implies the default footprint map."""
    if footprint_path is None and fa_run is None:
        return None
    footprint = Footprint(FOOTPRINT_FILE if footprint_path is None else footprint_path)
    pointings = load_fa_pointings(fa_run) if fa_run is not None else None
    return Survey(footprint, pointings, ra_range, dec_range)


# ---------------------------------------------------------------- ELG selection
def load_flux_limit(path=SENSITIVITY_FILE):
    """Spline (tck) of the log10 [OII] flux limit [erg/s/cm^2] as a function of redshift."""
    d = np.loadtxt(path)
    zs, logflux_lim = d[:, 0], np.log10(d[:, 1])
    return splrep(zs, logflux_lim)


def select_elg(z, logflux_o2, logflux_lim_interp):
    """Boolean mask of galaxies whose log10 [OII] flux exceeds the limit at their redshift."""
    logflux_lim = splev(z, logflux_lim_interp)
    return logflux_o2 > logflux_lim


# ---------------------------------------------------------------- catalogue I/O
def load_positions(path, zmin, zmax):
    """Comoving positions [Mpc/h] of the objects of a catalogue/random file with zmin < Z < zmax."""
    with fits.open(path) as hdulist:
        data = hdulist[1].data
        ra = data['RA']
        dec = data['DEC']
        redshift = data['Z']

        z_mask = (redshift > zmin) & (redshift < zmax)
        ra = ra[z_mask]
        dec = dec[z_mask]
        redshift = redshift[z_mask]
    return sky_to_cartesian(ra, dec, redshift)
