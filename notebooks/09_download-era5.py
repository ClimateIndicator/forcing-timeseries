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
# # Download ERA5 background atmosphere for the SOCRATES stratospheric water vapour calculation
#
# Downloads the ERA5 2014 monthly climatology read by `indicators.py` (in `socrates/work/TongaWV`), saving four files to `../data/ERA5` with the names that script expects:
#
# | file | contents |
# |---|---|
# | `ts_2014_monthly_mlsgrid.nc` | skin temperature (single levels) |
# | `fal_2014_monthly_mlsgrid.nc` | forecast albedo (single levels) |
# | `t_q_o3_2014_monthly_mlsgrid.nc` | temperature, specific humidity, ozone mass mixing ratio on 37 pressure levels |
# | `cc_ciwc_clwc_2014_monthly_mlsgrid.nc` | cloud fraction, cloud ice and liquid water content on 37 pressure levels |
#
# "mlsgrid" means ERA5 is regridded server-side by the CDS to the MLS H2O grid (4° latitude x 5° longitude). Latitude is left in the CDS default order (north to south).
#
# Requires a Copernicus CDS account with the ERA5 licences accepted, and credentials in `~/.cdsapirc` (see https://cds.climate.copernicus.eu/how-to-api). Requests are queued by ECMWF and can take minutes to hours.

# %%
from pathlib import Path

import cdsapi

# %%
year = 2014
force = False  # set True to re-download files that already exist
outdir = Path('../data/ERA5')
grid = '5.0/4.0'  # MLS grid: 4 degrees latitude x 5 degrees longitude

# %%
outdir.mkdir(parents=True, exist_ok=True)

# %%
months = [f'{m:02d}' for m in range(1, 13)]

# The 37 standard ERA5 pressure levels (hPa); indicators.py hard-codes 37.
pressure_levels = [
    '1', '2', '3', '5', '7', '10', '20', '30', '50', '70', '100', '125',
    '150', '175', '200', '225', '250', '300', '350', '400', '450', '500',
    '550', '600', '650', '700', '750', '775', '800', '825', '850', '875',
    '900', '925', '950', '975', '1000',
]

single_levels = 'reanalysis-era5-single-levels-monthly-means'
pressure_levels_dataset = 'reanalysis-era5-pressure-levels-monthly-means'


# %%
def request(variables, levels=None):
    req = {
        'product_type': ['monthly_averaged_reanalysis'],
        'variable': variables,
        'year': [str(year)],
        'month': months,
        'time': ['00:00'],
        'data_format': 'netcdf',
        'download_format': 'unarchived',
        'grid': grid,
    }
    if levels is not None:
        req['pressure_level'] = levels
    return req


# %%
jobs = [
    (f'ts_{year}_monthly_mlsgrid.nc', single_levels,
     request(['skin_temperature'])),
    (f'fal_{year}_monthly_mlsgrid.nc', single_levels,
     request(['forecast_albedo'])),
    (f't_q_o3_{year}_monthly_mlsgrid.nc', pressure_levels_dataset,
     request(['temperature', 'specific_humidity', 'ozone_mass_mixing_ratio'], pressure_levels)),
    (f'cc_ciwc_clwc_{year}_monthly_mlsgrid.nc', pressure_levels_dataset,
     request(['fraction_of_cloud_cover', 'specific_cloud_ice_water_content',
              'specific_cloud_liquid_water_content'], pressure_levels)),
]

# %%
client = cdsapi.Client()
for fname, dataset, req in jobs:
    target = outdir / fname
    if target.exists() and not force:
        print(f'{target} exists; skipping (set force = True to re-download)')
        continue
    print(f'Requesting {dataset} -> {target}')
    client.retrieve(dataset, req, str(target))
print('Done.')
