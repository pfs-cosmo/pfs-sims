# PFS Flagship Mocks

PFS Flagship Mocks are based on Euclid Flagship2 ([Euclid Collaboration](https://arxiv.org/abs/2405.13495)).

## Description
The catalogues are in FITS binary table format. All data files are placed under `data/`:

```
data/
├── FS2_PFS_Targets.fits              Parent target catalogue (octant)
├── FS2_DM_M200c1e11.fits             Dark matter halo catalogue (octant)
├── 30x30deg2_cutout/                 30×30 deg² cutout (145 < RA < 175), with RSD
│   ├── FS2_PFS_ELG_catalogue.fits
│   └── FS2_PFS_random_00.fits ... FS2_PFS_random_49.fits
├── 30x30deg2_cutout_noRSD/           30×30 deg² cutout (145 < RA < 175), without RSD
│   ├── FS2_PFS_ELG_catalogue.fits
│   └── FS2_PFS_random_00.fits ... FS2_PFS_random_49.fits
└── 30x30deg2_cutout2/                30×30 deg² cutout (175 < RA < 205), with RSD
    ├── FS2_PFS_ELG_catalogue.fits
    └── FS2_PFS_random_00.fits ... FS2_PFS_random_49.fits
```

- `FS2_PFS_Targets.fits` (4.3 GB): Parent target catalogue (~28.7M galaxies) from the [Euclid FS2 simulation on CosmoHub](https://cosmohub.pic.es/catalogs/353) before selection cuts.
- `FS2_DM_M200c1e11.fits` (105 GB): Dark matter halo catalogue of the Euclid FS2 octant lightcone (1,146,481,739 haloes) with `m200c` > 10<sup>11</sup> M<sub>☉</sub>/h.
- `FS2_PFS_ELG_catalogue.fits` (76 MB): ELG target catalogue (~3.2M galaxies) after colour/magnitude and [OII] flux selection, cut out to a 30×30 deg² region.
- `FS2_PFS_random_NN.fits` (50 files, 50 MB each): Random catalogues matching the geometry and redshift distribution of the ELG catalogue.

The three cutout directories provide the same selection. `30x30deg2_cutout/` and `30x30deg2_cutout_noRSD/` cover the same region with and without redshift-space distortions, and `30x30deg2_cutout2/` covers the adjacent region in RA. All cutouts span 0 < DEC < 30.

| Directory | RA range [deg] | Redshift `Z` |
|-----------|----------------|--------------|
| `30x30deg2_cutout/` | 145 < RA < 175 | Observed redshift, i.e. peculiar-velocity RSD **included** |
| `30x30deg2_cutout_noRSD/` | 145 < RA < 175 | True redshift, i.e. real space, RSD **not applied** |
| `30x30deg2_cutout2/` | 175 < RA < 205 | Observed redshift, i.e. peculiar-velocity RSD **included** |

## Notes
The catalogues contain galaxies which pass colour/magnitude/flux cuts. The current threshold of [OII] flux is S/N > 7.

The halo catalogue is a single ~105 GB file; a resumable download client (e.g. `wget -c` or `curl -C -`) is recommended.

## Data columns

### ELG catalogue and random catalogues

| Column | Type | Description |
|--------|------|-------------|
| `RA` | float32 | Right Ascension [deg] |
| `DEC` | float32 | Declination [deg] |
| `Z` | float32 | Redshift (observed in `30x30deg2_cutout/` and `30x30deg2_cutout2/`, true in `30x30deg2_cutout_noRSD/`) |
| `NZ` | float32 | Galaxy number density n(z) |
| `ID` | int64 | Halo ID, corresponding to `halo_id` in the parent catalogue (ELG catalogue only) |

`ID` is not unique, because galaxies in the same halo share it. To match individual galaxies to the parent catalogue, use `ID` together with `RA` and `DEC`.

### Parent catalogue (`FS2_PFS_Targets.fits`)

| Column | Type | Description |
|--------|------|-------------|
| `halo_id` | int64 | Halo ID |
| `galaxy_id` | int64 | Galaxy ID |
| `kind` | int8 | Galaxy type [0=CENTRAL; 1=SATELLITE; 2=QSO; 3=HIGH REDSHIFT] |
| `ra_gal` | float32 | Right Ascension [deg] |
| `dec_gal` | float32 | Declination [deg] |
| `true_redshift_gal` | float32 | True redshift |
| `observed_redshift_gal` | float32 | Observed redshift |
| `x_gal` | float32 | Comoving x-coordinate [Mpc/h] |
| `y_gal` | float32 | Comoving y-coordinate [Mpc/h] |
| `z_gal` | float32 | Comoving z-coordinate [Mpc/h] |
| `vx_gal` | float32 | Peculiar velocity x-component [km/s] |
| `vy_gal` | float32 | Peculiar velocity y-component [km/s] |
| `vz_gal` | float32 | Peculiar velocity z-component [km/s] |
| `r_gal` | float32 | Distance from halo centre [Mpc/h] |
| `vlos_gal_in_halo` | float32 | Line-of-sight velocity within halo [km/s] |
| `log_stellar_mass` | float32 | log10(M★/M☉) |
| `log_sfr` | float32 | log10(SFR / [M☉ yr⁻¹]) |
| `logf_o2_model1` | float32 | log10([OII] flux, model 1, intrinsic) [erg/s/cm²] |
| `logf_o2_model1_ext` | float32 | log10([OII] flux, model 1, dust-extincted) [erg/s/cm²] |
| `logf_o2_model3` | float32 | log10([OII] flux, model 3, intrinsic) [erg/s/cm²] |
| `logf_o2_model3_ext` | float32 | log10([OII] flux, model 3, dust-extincted) [erg/s/cm²] |
| `subaru_hsc_i2_el_model3_ext` | float32 | HSC i2-band flux density (model 3, with extinction) [erg/s/cm²/Hz] |
| `subaru_hsc_g_el_model3_ext` | float32 | HSC g-band flux density (model 3, with extinction) [erg/s/cm²/Hz] |
| `subaru_hsc_r2_el_model3_ext` | float32 | HSC r2-band flux density (model 3, with extinction) [erg/s/cm²/Hz] |
| `subaru_hsc_y_el_model3_ext` | float32 | HSC y-band flux density (model 3, with extinction) [erg/s/cm²/Hz] |
| `subaru_hsc_z_el_model3_ext` | float32 | HSC z-band flux density (model 3, with extinction) [erg/s/cm²/Hz] |
| `mag_i2` | float64 | HSC i2-band AB magnitude |
| `mag_g` | float64 | HSC g-band AB magnitude |
| `mag_r2` | float64 | HSC r2-band AB magnitude |
| `mag_z` | float64 | HSC z-band AB magnitude |
| `mag_y` | float64 | HSC y-band AB magnitude |

### Dark matter halo catalogue (`FS2_DM_M200c1e11.fits`)

Extracted from the CosmoHub table `euclid_fs2_halo_dr_v1_0` with `m200c > 1e11`.
Positions are comoving Cartesian coordinates of the octant lightcone (all coordinates positive).

| Column | Type | Description |
|--------|------|-------------|
| `halo_id` | int64 | Halo ID |
| `pid` | int64 | ID of the parent halo (−1 for distinct haloes) |
| `mvir` | float32 | Virial mass [M☉/h] |
| `rvir` | float32 | Virial radius [kpc/h] |
| `vmax` | float32 | Maximum circular velocity [km/s] |
| `rvmax` | float32 | Radius at which the circular velocity peaks [kpc/h] |
| `vrms` | float32 | Velocity dispersion [km/s] |
| `x` | float32 | Comoving x-coordinate [Mpc/h] |
| `y` | float32 | Comoving y-coordinate [Mpc/h] |
| `z` | float32 | Comoving z-coordinate [Mpc/h] |
| `vx` | float32 | Peculiar velocity x-component [km/s] |
| `vy` | float32 | Peculiar velocity y-component [km/s] |
| `vz` | float32 | Peculiar velocity z-component [km/s] |
| `m200c` | float32 | Mass within 200× critical density [M☉/h] |
| `m200b` | float32 | Mass within 200× background density [M☉/h] |
| `m500c` | float32 | Mass within 500× critical density [M☉/h] |
| `m2500c` | float32 | Mass within 2500× critical density [M☉/h] |
| `rs` | float32 | NFW scale radius [kpc/h] |
| `jx` | float32 | Angular momentum x-component [(M☉/h)(Mpc/h)(km/s)] |
| `jy` | float32 | Angular momentum y-component [(M☉/h)(Mpc/h)(km/s)] |
| `jz` | float32 | Angular momentum z-component [(M☉/h)(Mpc/h)(km/s)] |

Note that `m500c` and `m2500c` are zero for haloes where the corresponding overdensity radius is not resolved. The FITS file carries no `TUNIT` keywords; the units above follow the Rockstar convention adopted by the Euclid FS2 halo data release.

## Change log
- `v0.5` (02/11/2026): Added the `30x30deg2_cutout2/` cutout catalogues (175 < RA < 205) and the `ID` column in the ELG catalogues.
- `v0.4` (30/07/2026): Added the dark matter halo catalogue and the no-RSD cutout catalogues. All data files are reorganised under `data/`.
- `v0.3.1` (25/06/2026): The target selection and the [OII] flux cut is updated.
- `v0.3` (16/06/2026): The parent catalogue is switched to Euclid FS2
- `v0.2` (19/08/2025): Added selection flag and galaxy type with refined colour and flux cuts
- `v0.1` (16/06/2025): Initial release

## Contact
Ken Osato (`ken.osato@chiba-u.jp`)
