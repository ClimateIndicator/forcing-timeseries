"""Download the ERA5 2014 monthly climatology used by the SOCRATES stratospheric
water vapour calculation (indicators.py in socrates/work/TongaWV).

Writes four files to ../data/ERA5 (relative to this script), with the names
that indicators.py expects:

    ts_2014_monthly_mlsgrid.nc            skin temperature (single levels)
    fal_2014_monthly_mlsgrid.nc           forecast albedo (single levels)
    t_q_o3_2014_monthly_mlsgrid.nc        T, q, O3 mmr on 37 pressure levels
    cc_ciwc_clwc_2014_monthly_mlsgrid.nc  cloud fraction, ice and liquid water
                                          content on 37 pressure levels

"mlsgrid" means ERA5 regridded server-side by the CDS to the MLS H2O grid
(4 deg latitude x 5 deg longitude). Latitude is left in CDS default order
(north to south).

Requires a CDS account with the ERA5 licences accepted and credentials in
~/.cdsapirc (https://cds.climate.copernicus.eu/how-to-api).

Usage (from anywhere):
    python 09_download-era5.py [--year 2014] [--force]
"""
import argparse
from pathlib import Path

import cdsapi

HERE = Path(__file__).resolve().parent
MONTHS = [f"{m:02d}" for m in range(1, 13)]

# The 37 standard ERA5 pressure levels (hPa); indicators.py hard-codes 37.
PRESSURE_LEVELS = [
    "1", "2", "3", "5", "7", "10", "20", "30", "50", "70", "100", "125",
    "150", "175", "200", "225", "250", "300", "350", "400", "450", "500",
    "550", "600", "650", "700", "750", "775", "800", "825", "850", "875",
    "900", "925", "950", "975", "1000",
]

SINGLE = "reanalysis-era5-single-levels-monthly-means"
PRESSURE = "reanalysis-era5-pressure-levels-monthly-means"


def request(year, variables, grid, pressure_levels=None):
    req = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": variables,
        "year": [str(year)],
        "month": MONTHS,
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "grid": grid,
    }
    if pressure_levels is not None:
        req["pressure_level"] = pressure_levels
    return req


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--year", type=int, default=2014)
    p.add_argument("--outdir", type=Path, default=HERE.parent / "data" / "ERA5")
    p.add_argument("--force", action="store_true", help="re-download existing files")
    args = p.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    y = args.year
    grid = "4.0/5.0"  # MLS grid: 4 deg lat x 5 deg lon

    jobs = [
        (f"ts_{y}_monthly_mlsgrid.nc", SINGLE,
         request(y, ["skin_temperature"], grid)),
        (f"fal_{y}_monthly_mlsgrid.nc", SINGLE,
         request(y, ["forecast_albedo"], grid)),
        (f"t_q_o3_{y}_monthly_mlsgrid.nc", PRESSURE,
         request(y, ["temperature", "specific_humidity", "ozone_mass_mixing_ratio"],
                 grid, PRESSURE_LEVELS)),
        (f"cc_ciwc_clwc_{y}_monthly_mlsgrid.nc", PRESSURE,
         request(y, ["fraction_of_cloud_cover", "specific_cloud_ice_water_content",
                     "specific_cloud_liquid_water_content"],
                 grid, PRESSURE_LEVELS)),
    ]

    client = cdsapi.Client()
    for fname, dataset, req in jobs:
        target = args.outdir / fname
        if target.exists() and not args.force:
            print(f"{target} exists; skipping (use --force to re-download)")
            continue
        print(f"Requesting {dataset} -> {target}")
        client.retrieve(dataset, req, str(target))
    print("Done.")


if __name__ == "__main__":
    main()
