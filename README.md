# Effective radiative forcing time series

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10706344.svg)](https://doi.org/10.5281/zenodo.10706344)

This repository generates the following data and plots from the Climate Indicator Project:

- Greenhouse gas concentrations 1750-2025
- Effective radiative forcing 1750-2025

As part of the ERF time series, emissions are processed from CEDS and GFED.

**Please note that 2025 data is preliminary; in many cases it is based on extrapolations and estimates. The data will not be final until IGCC 2025 is published in early summer 2026.**

![Bar plot of effective radiative forcing 1750-2025](plots/ERF.png)

![Line plot of time series of effective radiative forcing 1750-2025](plots/ERF_timeseries.png)

The code also provides a probabilistic ensemble of 1000 forcing time series for the detection and attribution of climate change.

Code also caculates decadal rates of ERF change and human induced warming change (for 2025 we are still waiting on the final temperature assessment)
![Line plot of time series of decadal rates of change in effective radiative forcing and human induced warming 1970-2023](plots/decadal_trends.png)

## Reproducibility

Create a conda environment. From the top directory of the repository run

```
conda env create -f environment.yml
```

The code is a series of notebooks in the `notebooks` folder. Run the notebooks in numerical order to reproduce.

All ancillary data is provided in the repository or downloaded by the code except for six volcanic, contrails, and SLCFs datasets that either require registration or are not in the public domain. See the notes in the `volcanic-forcing.ipynb`, `mls-data.ipynb`, `biomass_emissions.ipynb`, `cams-slcf.ipynb` and `contrails.ipynb` notebooks for how to obtain the data and where to download it to. Additionally, the Hunga Tonga stratospheric water vapour calculation uses offline radiative transfer simulations that are not part of the repository (but the results are included in the data). To reproduce these, follow the SOCRATES instructions below.

## Running SOCRATES for the stratospheric water vapour forcing (notebooks 08-10)

The Hunga Tonga stratospheric water vapour forcing is calculated by running the MLS H2O output (from `08_mls-data.py`) through the [SOCRATES](https://github.com/MetOffice/socrates) radiative transfer code (Met Office). SOCRATES is not included in this repository and must be obtained and compiled separately. It needs a Fortran compiler and the netCDF4 Fortran library.

### 1. Obtain the code

```
wget https://github.com/MetOffice/socrates/releases/download/2026.11.1/socrates_2612.tar.xz  # or download manually and place in repo root
tar xf socrates_2612.xz
cd socrates_2612
```

### 2. Compile

You need `gfortran` (or another supported Fortran compiler) and `netcdf-fortran` built with netCDF4 support. These are packaged with the conda environment.

There are two changes you need to make to the file in `make/Mk_cmd`, to point the compiler to your local netcdf paths. With `conda` on MacOS for me, this looks like:

```
INCCDF_PATH     = /opt/miniconda3/envs/forcing-timeseries/include
LIBCDF_PATH     = /opt/miniconda3/envs/forcing-timeseries/lib
```

Then, from the `socrates_2612` directory:

```
./build_code
source ./set_rad_env
```

`set_rad_env` sets `$RAD_DIR`, `$RAD_BIN` and `$RAD_SCRIPT`, and **must be sourced in every new shell** before running SOCRATES (or add it to your shell profile). Compilation takes several minutes. Check that it worked with `ls $RAD_BIN`, which should now contain the compiled executables (e.g. `Cl_run_cdl`).

### 3. Obtain additional ERA5 data from ECMWF

SOCRATES needs a background atmosphere (temperature, humidity, ozone profiles and surface properties) in addition to the MLS water vapour. This comes from ERA5, downloaded from the Copernicus Climate Data Store (CDS) using `cdsapi` (already in `environment.yml`).

1. Register for a free account at https://cds.climate.copernicus.eu and accept the licence for the ERA5 datasets (on the dataset's *Download* tab, under "Terms of use").
2. From your CDS profile page, copy your personal access token and create `~/.cdsapirc`:

   ```
   url: https://cds.climate.copernicus.eu/api
   key: <your-personal-access-token>
   ```

3. Run the notebook `notebooks/09_download-era5.py` (open it in Jupyter via jupytext like the other notebooks, and run all cells). It retrieves the four ERA5 2014 monthly climatology files that `indicators.py` (in `socrates/work/TongaWV`) reads, regridded server-side to the MLS grid (4° x 5°), and saves them to `data/ERA5` (not committed to the repository).

   The files are skin temperature (`ts_2014_monthly_mlsgrid.nc`), forecast albedo (`fal_...`), temperature, specific humidity and ozone on 37 pressure levels (`t_q_o3_...`), and cloud fraction, cloud ice and liquid water content on 37 pressure levels (`cc_ciwc_clwc_...`). Existing files are skipped unless `--force` is given. Copy or link the four files into the `ERA5` folder of your `socrates/work/TongaWV` directory.

   Requests are queued by ECMWF, so large downloads may take from minutes to hours; the CDS web interface shows the request status.

### 4. Run script 10

This should work (make sure you still have the radiation env vars set).

## Other

The Decadal trend plot uses data generated by the athropogenic warming repository.
