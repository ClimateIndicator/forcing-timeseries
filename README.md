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

The Hunga Tonga stratospheric water vapour forcing is calculated by running the MLS H2O output (from `08_mls-data.py`) through the [SOCRATES](https://github.com/MetOffice/socrates) radiative transfer code (Met Office). SOCRATES is not included in this repository and must be obtained and compiled separately. It needs a Fortran compiler and the netCDF4 Fortran library. Keep the code outside the repository (e.g. `~/socrates`), or in a git-ignored folder.

### 1. Obtain the code

```
git clone https://github.com/MetOffice/socrates.git ~/socrates
cd ~/socrates
```

### 2. Compile

You need `gfortran` (or another supported Fortran compiler) and `netcdf-fortran` built with netCDF4 support. These can be installed into the conda environment:

```
conda activate forcing-timeseries
conda install -c conda-forge gfortran netcdf-fortran make
```

(On macOS, `brew install gcc netcdf-fortran` is an alternative.) Check that `nf-config --version` and `nf-config --has-nc4` (should print `yes`) work. Then, from the SOCRATES directory:

```
cd ~/socrates
./configure
source ./set_rad_env
./build_code
```

`configure` detects the compiler and netCDF library using `nf-config`; if it picks the wrong ones, set `FC` and `NETCDF_ROOT` before running it, or edit the generated `make/Mk_cmd`. `set_rad_env` sets `$RAD_DIR`, `$RAD_BIN` and `$RAD_SCRIPT`, and **must be sourced in every new shell** before running SOCRATES (or add it to your shell profile). Compilation takes several minutes. Check that it worked with `ls $RAD_BIN`, which should now contain the compiled executables (e.g. `Cl_run_cdl`). For reproducibility, note the SOCRATES commit used (`git -C ~/socrates rev-parse HEAD`).

### 3. Obtain additional ERA5 data from ECMWF

SOCRATES needs a background atmosphere (temperature, humidity, ozone profiles and surface properties) in addition to the MLS water vapour. This comes from ERA5, downloaded from the Copernicus Climate Data Store (CDS) using `cdsapi` (already in `environment.yml`).

1. Register for a free account at https://cds.climate.copernicus.eu and accept the licence for the ERA5 datasets (on the dataset's *Download* tab, under "Terms of use").
2. From your CDS profile page, copy your personal access token and create `~/.cdsapirc`:

   ```
   url: https://cds.climate.copernicus.eu/api
   key: <your-personal-access-token>
   ```

3. Download the data to `data/era5` (not committed to the repository). The following example retrieves monthly-mean ERA5 on pressure levels for temperature, specific humidity and ozone mass mixing ratio; adjust the years, levels, and variables to match what the SOCRATES notebook requires:

   ```python
   import cdsapi

   c = cdsapi.Client()
   c.retrieve(
       "reanalysis-era5-pressure-levels-monthly-means",
       {
           "product_type": "monthly_averaged_reanalysis",
           "variable": ["temperature", "specific_humidity", "ozone_mass_mixing_ratio"],
           "pressure_level": ["1", "2", "3", "5", "7", "10", "20", "30", "50", "70",
                              "100", "125", "150", "175", "200", "225", "250", "300",
                              "350", "400", "450", "500", "550", "600", "650", "700",
                              "750", "775", "800", "825", "850", "875", "900", "925",
                              "950", "975", "1000"],
           "year": [str(y) for y in range(2004, 2026)],
           "month": [f"{m:02d}" for m in range(1, 13)],
           "time": "00:00",
           "data_format": "netcdf",
           "download_format": "unarchived",
       },
       "data/era5/era5_pressure_levels_monthly.nc",
   )
   ```

   Surface fields (e.g. surface pressure, skin temperature, surface albedo) come from the `reanalysis-era5-single-levels-monthly-means` dataset using the same call pattern. Requests are queued by ECMWF, so large downloads may take from minutes to hours; the CDS web interface shows the request status.

The Decadal trend plot uses data generated by the athropogenic warming repository.
