# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Run SOCRATES for the MLS stratospheric water vapour
#
# Adapted from `work/TongaWV/indicators.py` in the SOCRATES repository (https://github.com/MetOffice/socrates).
#
# For each month 2004-2025 this replaces the ERA5 climatological specific humidity in the stratosphere with the MLS water vapour from `../output/MLS_H2O.nc` (notebook 08), then runs the SOCRATES shortwave and longwave solvers (`Cl_run_cdf`) on the 2014 ERA5 monthly climatology (notebook 09). Fluxes and heating rates are written to `../output/socrates_work/results/indicators`.
#
# **Before starting Jupyter**, SOCRATES must be compiled (see README) and its environment loaded in the same shell:
#
# ```
# source /path/to/socrates/set_rad_env
# jupyter lab
# ```
#
# so that `$RAD_DIR` is set. The calculation runs many solver calls in series and takes a long time. Running the settings cell **deletes any existing `results` folder** so that old and new runs cannot be mixed. SOCRATES's own output goes to `../output/socrates_work/socrates.log`; progress is shown with a progress bar.

# %%
import sys
import os

if 'RAD_DIR' not in os.environ:
    raise RuntimeError('RAD_DIR is not set: source socrates/set_rad_env before starting Jupyter')
RAD_DIR = os.environ['RAD_DIR']
sys.path.append(os.path.join(RAD_DIR, 'python'))
from nctools import ncout_surf, ncout2d, ncout3d

# %%
from shutil import copy
from glob import glob
import os
import numpy as np
from netCDF4 import Dataset
import warnings
import subprocess
import shutil
from tqdm.auto import tqdm
from scipy.interpolate import interp1d
import cftime
from climateforcing.solar.solar_position import modified_julian_date, cos_mean_solar_zenith_angle

import iris
import iris.coords
version = iris.__version__
if int(version.split('.')[0]) < 2:
    iris.FUTURE.clip_latitudes=True

warnings.simplefilter('ignore') # as do all the others

# %%
# input files (made absolute because we change directory below)
ERA5_DIR = os.path.abspath('../data/ERA5')
MLS_FILE = os.path.abspath('../output/MLS_H2O.nc')
ZENITH_FILE = os.path.abspath('../data/socrates/zenith2022.nc')

# SOCRATES writes to relative directories (es, base_q, results), so work in a scratch directory
WORK_DIR = os.path.abspath('../output/socrates_work')

# delete any previous results first, so that old and new runs can never be mixed
# (es and base_q are rewritten for every month, so are not cleared)
shutil.rmtree(os.path.join(WORK_DIR, 'results'), ignore_errors=True)

for sub in ['es', 'base_q', 'results']:
    os.makedirs(os.path.join(WORK_DIR, sub), exist_ok=True)
os.chdir(WORK_DIR)
LOG_FILE = os.path.join(WORK_DIR, 'socrates.log')
open(LOG_FILE, 'w').close()  # start a fresh log

# %%
def load_era5(filename, var):
    """Load one ERA5 variable from ERA5_DIR.

    Files from the current CDS carry a string-valued 'expver' auxiliary
    coordinate, which iris cannot slice, so it is removed on load. Pressure
    levels are also put in increasing order (top of atmosphere first), and
    latitudes are put in increasing order (south to north) to match the MLS
    water vapour and the zenith angle file.
    """
    cube = iris.load_cube(os.path.join(ERA5_DIR, filename), var)
    if cube.coords('expver'):
        cube.remove_coord('expver')
    # Current CDS files list pressure levels from the surface upwards
    # (1000 -> 1 hPa); the code below expects them top-down (1 -> 1000 hPa).
    if cube.coords('air_pressure'):
        dim, = cube.coord_dims('air_pressure')
        if cube.coord('air_pressure').points[0] > cube.coord('air_pressure').points[-1]:
            index = [slice(None)] * cube.ndim
            index[dim] = slice(None, None, -1)
            cube = cube[tuple(index)]
    # CDS files list latitudes north to south (88 -> -88); the MLS file and the
    # zenith/insolation file are south to north.
    dim, = cube.coord_dims('latitude')
    if cube.coord('latitude').points[0] > cube.coord('latitude').points[-1]:
        index = [slice(None)] * cube.ndim
        index[dim] = slice(None, None, -1)
        cube = cube[tuple(index)]
    return cube

# %%
def make_climatology():
    for it, month in enumerate(['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']):
        cube_era5 = {}
    
        var_names = {
            'Skin temperature'       : 'tstar',
            'Ozone mass mixing ratio': 'o3',
            'specific_humidity'      : 'q',
            'air_temperature'        : 't'
        }
    
        units = {
            'Skin temperature'       : 'K',
            'Ozone mass mixing ratio': '1',
            'specific_humidity'      : '1',
            'air_temperature'        : 'K'
        }

        var = 'Skin temperature'
        cube_era5[var] = load_era5('ts_2014_monthly_mlsgrid.nc', var)[it,:,:]
        cube_era5[var].coord('longitude').guess_bounds()
        cube_era5[var].coord('latitude').guess_bounds()
        nx = len(cube_era5[var].coord('longitude').points)
        ny = len(cube_era5[var].coord('latitude').points)
        pstar_coord = iris.coords.DimCoord(
            [101325], 
            standard_name='air_pressure',
            var_name='pressure_level'
        )
        tstar = cube_era5[var].data.reshape((1,ny,nx))
        ncout3d(
            'es/%s.tstar' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            pstar_coord.points,
            tstar,
            longname='surface_temperature',
            units='K'
        )
        ncout3d(
            'es/%s.pstar' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            pstar_coord.points,
            pstar_coord.points * np.ones((1, ny, nx))
        )
    
        for var in ['Ozone mass mixing ratio', 'specific_humidity', 'air_temperature']:
            cube_era5[var] = load_era5('t_q_o3_2014_monthly_mlsgrid.nc', var)[it,:,:,:]
            cube_era5[var].coord('air_pressure').convert_units('Pa')
            ncout3d(
                'es/%s.%s' % (month, var_names[var]),
                cube_era5[var].coord('longitude').points,
                cube_era5[var].coord('latitude').points,
                cube_era5[var].coord('air_pressure').points,
                cube_era5[var].data,
                longname=var,
                units=units[var]
            )


        ncout3d(
            'es/%s.p' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            cube_era5[var].coord('air_pressure').points,
            cube_era5[var].coord('air_pressure').points[:, None, None] * np.ones((37, ny, nx))
        )
    
        ncout3d(
            'es/%s.co2' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            cube_era5[var].coord('air_pressure').points,
            np.ones((37, ny, nx)) * 397.12*44/28.97*1e-6,
        )
    
        ncout3d(
            'es/%s.ch4' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            cube_era5[var].coord('air_pressure').points,
            np.ones((37, ny, nx)) * 1.8229*16/28.97*1e-6,
    )
    
        ncout3d(
            'es/%s.n2o' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            cube_era5[var].coord('air_pressure').points,
            np.ones((37, ny, nx)) * 0.32735*44/28.97*1e-6,
        )
    
        ncout3d(
            'es/%s.o2' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            cube_era5[var].coord('air_pressure').points,
            np.ones((37, ny, nx)) * 0.2095,
        )
    
        ncout3d(
            'es/%s.re' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            cube_era5[var].coord('air_pressure').points,
            np.ones((37, ny, nx)) * 10e-6,
        )
    
        ncout3d(
            'es/%s.ire' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            cube_era5[var].coord('air_pressure').points,
            np.ones((37, ny, nx)) * 30e-6,
        )
    
        pl_ref = np.concatenate(([0], 0.5*(cube_era5[var].coord('air_pressure').points[1:] + cube_era5[var].coord('air_pressure').points[:-1]), [101325]))
        pl_coord = iris.coords.DimCoord(
            pl_ref,
            long_name='air_pressure',
            standard_name='air_pressure',
            var_name='air_pressure',
            units='Pa',
        )


        tl_points = np.concatenate((tstar, 0.5*(cube_era5['air_temperature'][1:,:,:].data + cube_era5['air_temperature'][:-1,:,:].data), cube_era5['air_temperature'][-1:,...].data), axis=0)
        #pl_points = cube_era5[var].coord('pressure_level').points * np.ones_like(tl_points)
        ncout3d(
            'es/%s.tl' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            pl_ref,
            tl_points,
        )
    
        ncout3d(
            'es/%s.pl' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            pl_ref,
            pl_ref[:, None, None] * np.ones((38, ny, nx)),
        )

        var_names = {
            'Specific cloud liquid water content': 'lwm',
            'Specific cloud ice water content': 'iwm',
            'Fraction of cloud cover': 'clfr',
        }
    
        units = {
            'Specific cloud liquid water content': 1,
            'Specific cloud ice water content': 1,
            'Fraction of cloud cover': 1,
        }
        for var in ['Specific cloud liquid water content', 'Specific cloud ice water content', 'Fraction of cloud cover']:
            cube_era5[var] = load_era5('cc_ciwc_clwc_2014_monthly_mlsgrid.nc', var)[it,:,:,:]
            cube_era5[var].coord('air_pressure').convert_units('Pa')
            ncout3d(
                'es/%s.%s' % (month, var_names[var]),
                cube_era5[var].coord('longitude').points,
                cube_era5[var].coord('latitude').points,
                cube_era5[var].coord('air_pressure').points,
                cube_era5[var].data,
                longname=var,
                units=units[var]
            )
        copy('es/%s.q' % month, 'base_q/%s.q' % month)
    return

# %%
def make_es_cmd(year,month,expt,spec,izen=None):
#    target_lw = '$resdir/%s/lw/%02d%s.nc' % (expt, year, month)
#    target_sw = '$resdir/%s/sw/%02d%s.nc' % (expt, year, month)
    if spec=='sw':
        solver = '-s $RAD_DIR/data/spectra/hadgem2/sp_sw_hadgem1_5o_rlfx -R 1 6 -S -t 16 -g 5 -C 2 -K 1 -v 11 +R -r -c -d 5 -i 8 -x zsw'
        target = '$resdir/%s/sw/%02d%s_%d' % (expt, year, month, izen)
    elif spec=='lw':
        solver = '-s $RAD_DIR/data/spectra/hadgem2/sp_lw_hadgem1_5C -R 1 9 -I -t 12 -q -g 5 -C 2 -K 1 -v 9 +R -c -d 5 -i 8 -x zlw'
        target = '$resdir/%s/lw/%02d%s' % (expt, year, month)
    else:
        raise ValueError('spec must be sw or lw')
    script=""". $RAD_DIR/set_rad_env
base=es/%s
resdir=results
mkdir -p $resdir/%s/%s
resrm $base
Cl_run_cdf -B $base %s
cp $base.nflx %s.nflx
cp $base.uflx %s.uflx
if [ %s == sw ]; then
  cp $base.vflx %s.vflx
fi
cp $base.hrts %s.hrts
resrm $base""" % (month, expt, spec, solver, target, target, spec, target, target)
    return script

# %%
def run_es_cmd(cmd):
    f = open('script.sh', 'w')
    f.write(cmd)
    f.close()
    # SOCRATES is very verbose: send its output to a log file rather than the screen
    with open(LOG_FILE, 'a') as log:
        subprocess.call(['bash', 'script.sh'], stdout=log, stderr=subprocess.STDOUT)
    return

# %%
def gauss_wgt(outfile, lit, weight):
    """This multiplies the SW fluxes by the scaling for daylight hours
    and Gaussian quadrature and combines all of the outputs into one file."""
    nzen = len(weight)
    nc = Dataset(outfile+'_0.nflx')
    flx = nc.variables['nflx'][:] * lit * weight[0]
    plev = nc.variables['plev'][:]
    lat  = nc.variables['lat'][:]
    lon  = nc.variables['lon'][:]
    nz, ny, nx = flx.shape
    nc.close()
    nflx = np.zeros((nzen, nz, ny, nx))
    uflx = np.zeros((nzen, nz, ny, nx))
    vflx = np.zeros((nzen, nz, ny, nx))
    hrts = np.zeros((nzen, nz-1, ny, nx))
    nflx[0, ...] = flx
    for izen in range(1,nzen):
        nc = Dataset(outfile+'_%d.nflx' % izen)
        flx = nc.variables['nflx'][:] * lit * weight[izen]
        nflx[izen, ...] = flx
        nc.close()
    for izen in range(0,nzen):
        nc = Dataset(outfile+'_%d.uflx' % izen)
        flx = nc.variables['uflx'][:] * lit * weight[izen]
        uflx[izen, ...] = flx
        nc.close()
        nc = Dataset(outfile+'_%d.vflx' % izen)
        flx = nc.variables['vflx'][:] * lit * weight[izen]
        vflx[izen, ...] = flx
        nc.close()
        nc = Dataset(outfile+'_%d.hrts' % izen)
        flx = nc.variables['hrts'][:] * lit * weight[izen]
        hrts[izen, ...] = flx
        plevhrts = nc.variables['plev'][:]
        nc.close()
    nflx = np.sum(nflx, axis=0)
    uflx = np.sum(uflx, axis=0)
    vflx = np.sum(vflx, axis=0)
    hrts = np.sum(hrts, axis=0)
    fluxdict = {'nflx':nflx,'uflx':uflx,'vflx':vflx,'hrts':hrts}
    layers   = {'nflx':nz,'uflx':nz,'vflx':nz,'hrts':nz-1}
    pressures= {'nflx':plev,'uflx':plev,'vflx':plev,'hrts':plevhrts}
    for fluxtype in fluxdict.keys():
        ncout = Dataset(outfile+'.'+fluxtype, 'w')
        ncout.createDimension('plev', layers[fluxtype])
        ncout.createDimension('lat', ny)
        ncout.createDimension('lon', nx)
        zvar = ncout.createVariable('plev', 'f4', ('plev',))
        yvar = ncout.createVariable('lat','f4',('lat',))
        xvar = ncout.createVariable('lon','f4',('lon',))
        fvar = ncout.createVariable(fluxtype,'f4',('plev','lat','lon'))
        zvar[:] = pressures[fluxtype]
        yvar[:] = lat
        xvar[:] = lon
        fvar[:] = fluxdict[fluxtype]
        # close explicitly: otherwise the file stays open until garbage collection and is unreadable by other processes
        ncout.close()
        tidy(outfile+'_?.%s' % fluxtype)
    return

# %%
def tidy(regex):
    for fn in glob(regex):
        os.remove(fn)
    return

# %%
make_climatology()

# %%
mls_nc = Dataset(MLS_FILE)
h2o_mmr = mls_nc.variables["h2o_mmr"][:]
mls_lat = mls_nc.variables["lat"][:]
mls_lon = mls_nc.variables["lon"][:]
mls_nc.close()

# %%
def regrid_lon(data, lon_in, lon_out):
    """Linear (periodic) interpolation along the last axis from lon_in to lon_out."""
    lon_in = np.asarray(lon_in) % 360
    order = np.argsort(lon_in)
    x = lon_in[order]
    d = data[..., order]
    x_ext = np.concatenate(([x[-1] - 360], x, [x[0] + 360]))
    d_ext = np.ma.concatenate((d[..., -1:], d, d[..., :1]), axis=-1)
    target = np.asarray(lon_out) % 360
    idx = np.clip(np.searchsorted(x_ext, target, side='right') - 1, 0, len(x_ext) - 2)
    w = (target - x_ext[idx]) / (x_ext[idx + 1] - x_ext[idx])
    return d_ext[..., idx] * (1 - w) + d_ext[..., idx + 1] * w

# %%
# MLS is on cell centres at -177.5 ... 177.5 degrees longitude, south to north; the ERA5 files
# are on 0, 5, ... 355 degrees longitude (and now south to north too, via load_era5).
# Check the latitudes agree and move MLS onto the ERA5 longitudes.
nc_in = Dataset('base_q/jan.q')
era5_lat = nc_in.variables['lat'][:]
era5_lon = nc_in.variables['lon'][:]
nc_in.close()
assert np.allclose(mls_lat, era5_lat), 'MLS and ERA5 latitudes differ'
h2o_mmr = regrid_lon(h2o_mmr, mls_lon, era5_lon)

# %%
expt='indicators'
pbar = tqdm(total=22*12, desc='SOCRATES (months)')
for year in range(2004, 2026):
    for it, month in enumerate(['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']):
        pbar.set_postfix_str(f'{year} {month}')

        im = it + 12*(year-2004)
        if np.ma.count(h2o_mmr[im, ...]) == 0:
            # all NaN in the MLS data: skip
            pbar.update(1)
            continue

        nc_in = Dataset('base_q/%s.q' % month)
        q = nc_in.variables['q'][:]
        lon = nc_in.variables['lon'][:]
        lat = nc_in.variables['lat'][:]
        plev = nc_in.variables['plev'][:]
        nc_in.close() 

        # replace specific humidity from ERA5 with that from MLS
        q[:11, 2:-2, :] = h2o_mmr[im, ::-1, 2:-2, :]
        ncout3d(
            'es/%s.q' % (month),
            lon,
            lat,
            plev,
            q,
        )
        var = 'Forecast albedo'
        cube_era5 = {}
        cube_era5[var] = load_era5('fal_2014_monthly_mlsgrid.nc', var)[it,:,:]
        ny = len(cube_era5[var].coord('latitude').points)
        nx = len(cube_era5[var].coord('longitude').points)
        # Shortwave
        # TODO: SOOOOO hacky. I can't find the zenith generating code, but need
        # answer quickly - use GISS and mean of adjacent points
        nc_zen = Dataset(ZENITH_FILE)
        zen = nc_zen.variables['zenith'][it,:,:]
        zen = 0.5 * (zen[0::2, ...] + zen[1::2, ...])
        lit = nc_zen.variables['lit'][it,:][:,None]
        lit = 0.5 * (lit[0::2, ...] + lit[1::2, ...]) * np.ones((ny, nx))
        weight = nc_zen.variables['weight'][:]
        scs = nc_zen.variables['scs'][it] * np.ones((ny, nx))        
        nc_zen.close()
    
        ncout2d(
            'es/%s.stoa' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            1361 * scs,
        )
        ncout2d(
            'es/%s.sazim' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            np.zeros((ny, nx)),
        ) 
        basis = 1
        ncout_surf(
            'es/%s.surf' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points,
            basis,
            cube_era5[var].data
        )
        
        for izen in range(5):
            ncout2d(
                'es/%s.szen' % month,
                cube_era5[var].coord('longitude').points,
                cube_era5[var].coord('latitude').points,
                zen[:,izen:izen+1] * np.ones((ny, nx)),
            )
            script = make_es_cmd(year,month,expt,'sw',izen)
            run_es_cmd(script)
        outfiles = 'results/%s/sw/%4d%s' % (expt, year, month)
        gauss_wgt(outfiles, lit, weight)

        # longwave
        basis = 1
        ncout_surf(
            'es/%s.surf' % month,
            cube_era5[var].coord('longitude').points,
            cube_era5[var].coord('latitude').points, 
            basis, 
            np.zeros((1, len(cube_era5[var].coord('latitude').points), len(cube_era5[var].coord('longitude').points)))
        )
        script = make_es_cmd(year,month,expt,'lw')
        run_es_cmd(script)
        pbar.update(1)
pbar.close()

# %%
