from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask as mask_raster

PROJECT = Path(__file__).resolve().parents[1]
SOIL_DIR = PROJECT / "data" / "raw" / "soil"
BOUNDARIES = PROJECT / "data" / "raw" / "boundaries" / "ap_districts_13.geojson"
OUTPUT = PROJECT / "data" / "processed" / "soil_district_features.csv"

PROPERTIES = ["phh2o", "soc", "clay", "sand", "silt"]
DEPTHS = ["0-5cm", "5-15cm", "15-30cm"]

if not BOUNDARIES.exists():
    raise FileNotFoundError(f"District boundary file not found: {BOUNDARIES}")

rasters = sorted(SOIL_DIR.glob("soilgrids_*_mean.tif"))
expected_rasters = len(PROPERTIES) * len(DEPTHS)

if len(rasters) != expected_rasters:
    raise ValueError(
        f"Expected {expected_rasters} SoilGrids rasters; found {len(rasters)}"
    )

districts = gpd.read_file(BOUNDARIES)
if "district" not in districts.columns:
    raise ValueError(
        f"Boundary file has no 'district' column. Columns: {districts.columns.tolist()}"
    )

if districts["district"].nunique() != 13:
    raise ValueError(
        f"Expected 13 unique districts; found {districts['district'].nunique()}"
    )

# The rasters share the same Interrupted Goode Homolosine projection.
# Reproject the district polygons once into that raster CRS.
with rasterio.open(rasters[0]) as reference:
    raster_crs = reference.crs

districts = districts.to_crs(raster_crs)

results = {
    row["district"]: {"district": row["district"]}
    for _, row in districts.iterrows()
}
valid_pixel_counts = []

for raster_path in rasters:
    parts = raster_path.name.removeprefix("soilgrids_").removesuffix("_mean.tif")
    property_name, depth = parts.split("_", 1)

    if property_name == "phh2o":
        output_column = f"phh2o_{depth.replace('-', '_')}_ph"
    elif property_name == "soc":
        output_column = f"soc_{depth.replace('-', '_')}_g_kg"
    else:
        output_column = f"{property_name}_{depth.replace('-', '_')}_pct"

    with rasterio.open(raster_path) as src:
        for _, district in districts.iterrows():
            district_name = district["district"]

            cropped, _ = mask_raster(
                src,
                [district.geometry],
                crop=True,
                filled=False,
                all_touched=False,
            )

            # The rasters have no NoData tag. They share 119,858 zero pixels inside
# the districts; SOC has 93 additional zero pixels. Exclude zero values
# from all soil averages so fill values are not treated as soil readings.
            pixels = np.ma.asarray(cropped[0]).compressed()
            pixels = pixels[np.isfinite(pixels) & (pixels > 0)]

            if pixels.size == 0:
                raise ValueError(
                    f"No valid pixels for {district_name} in {raster_path.name}"
                )

            raw_mean = float(pixels.mean())

            # Convert mapped SoilGrids values to conventional units.
            if property_name in {"phh2o", "soc", "clay", "sand", "silt"}:
                value = raw_mean / 10.0
            else:
                value = raw_mean

            results[district_name][output_column] = value
            valid_pixel_counts.append(pixels.size)

    print(f"Processed: {raster_path.name}")

soil_data = pd.DataFrame.from_records(list(results.values()))

expected_columns = 1 + expected_rasters
if soil_data.shape != (13, expected_columns):
    raise ValueError(
        f"Unexpected output shape {soil_data.shape}; "
        f"expected (13, {expected_columns})"
    )

# Check that clay + sand + silt are approximately 100% at each depth.
print("\nTexture percentage sum by depth:")
for depth in DEPTHS:
    depth_tag = depth.replace("-", "_")
    texture_sum = (
        soil_data[f"clay_{depth_tag}_pct"]
        + soil_data[f"sand_{depth_tag}_pct"]
        + soil_data[f"silt_{depth_tag}_pct"]
    )
    print(
        f"{depth}: min={texture_sum.min():.2f}%, "
        f"max={texture_sum.max():.2f}%"
    )

soil_data.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print(f"\nSaved: {OUTPUT}")
print(f"District rows: {len(soil_data)}")
print(f"Soil feature columns: {len(soil_data.columns) - 1}")
print(
    "Valid pixels used per district-raster average: "
    f"min={min(valid_pixel_counts)}, max={max(valid_pixel_counts)}"
)