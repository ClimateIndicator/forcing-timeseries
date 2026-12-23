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
# # Analyse SOCRATES output: net flux at the tropopause
#
# Adapted from `work/TongaWV/indicators_analysis.py` in the SOCRATES repository (https://github.com/MetOffice/socrates).
#
# Reads the monthly shortwave and longwave net fluxes written by notebook 10 (`../output/socrates_work/results/indicators`), takes the level corresponding to the (latitude-dependent) tropopause, global-means it, and writes the monthly time series 2004-2025 to `../output/indicators_stwv_irf_hansen_tp.csv`. That file is read by notebook 12 (volcanic forcing) to get the stratospheric water vapour forcing.
#
# Months that SOCRATES did not run (e.g. missing MLS data) are left as NaN.

# %%
import os

import numpy as np
import pandas as pd
from climateforcing.geometry import global_mean
from netCDF4 import Dataset

# %%
results_dir = '../output/socrates_work/results/indicators'
outfile = '../output/indicators_stwv_irf_hansen_tp.csv'

first_year = 2004
last_year = 2025  # inclusive
months = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
nmonths = (last_year - first_year + 1) * 12

# %%
lw_control = np.ones(nmonths) * np.nan
sw_control = np.ones(nmonths) * np.nan

# 4 degree latitude bands, centres -88 to 86 (45 bands, matching the MLS grid)
lat = np.arange(-88, 90, 4)

# Level index of the tropopause in each latitude band (hard-coded from the original script, which noted 175 hPa).
tpl = np.zeros(45, dtype=int)
tpl[0:10] = 10
tpl[10:13] = 9
tpl[13:15] = 8
tpl[15:30] = 7
tpl[30:32] = 8
tpl[32:35] = 9
tpl[35:45] = 10

# %%
for iy, year in enumerate(range(first_year, last_year + 1)):
    for im, month in enumerate(months):
        lw_file = f'{results_dir}/lw/{year:4d}{month}.nflx'
        sw_file = f'{results_dir}/sw/{year:4d}{month}.nflx'
        if os.path.exists(lw_file) and os.path.exists(sw_file):
            nc = Dataset(lw_file)
            flx = nc.variables['nflx'][:][tpl, np.arange(len(tpl)), :]  # level tpl[k] at latitude k -> (lat, lon)
            nc.close()
            lw_control[iy * 12 + im] = global_mean(flx, lat, axis=0)
            nc = Dataset(sw_file)
            flx = nc.variables['nflx'][:][tpl, np.arange(len(tpl)), :]  # level tpl[k] at latitude k -> (lat, lon)
            nc.close()
            sw_control[iy * 12 + im] = global_mean(flx, lat, axis=0)

# %%
net = sw_control + lw_control

# %%
df = pd.DataFrame(
    {
        'tropopause_net': net,
    },
    index=np.arange(first_year + 1/24, last_year + 1, 1/12)
)
df.to_csv(outfile)
df.tail(24)
