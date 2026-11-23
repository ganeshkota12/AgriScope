import json
import time
from pathlib import Path

import requests
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BOUNDARY_FILE = PROJECT_ROOT / "data" / "raw" / "boundaries" / "ap_districts_13.geojson"
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "soil"

# SoilGrids uses this custom Interrupted Goode Homolosine projection.
SOIL_PROJ = "+proj=igh +datum=WGS84 +no_defs +type=crs"
SOIL_CRS_URL = "http://www.opengis.net/def/crs/EPSG/0/152160"

PROPERTIES = ("phh2o", "soc", "clay", "sand", "silt")
DEPTHS = ("0-5cm", "5-15cm", "15-30cm")
WCS_URL = "https://maps.isric.org/mapserv"


def main():
    if not BOUNDARY_FILE.exists():
        raise FileNotFoundError(f"Boundary file not found: {BOUNDARY_FILE}")

    with BOUNDARY_FILE.open("r", encoding="utf-8") as file:
        boundary_data = json.load(file)

    features = boundary_data.get("features", [])
    if len(features) != 13:
        raise ValueError(
            f"Expected 13 historical district boundaries, found {len(features)}."
        )

    # Convert the full 13-district boundary extent into SoilGrids' map coordinates.
    project = Transformer.from_crs(
        "EPSG:4326", SOIL_PROJ, always_xy=True
    ).transform

    projected_districts = [
        transform(project, shape(feature["geometry"]))
        for feature in features
    ]

    bounds = [geometry.bounds for geometry in projected_districts]
    min_x = min(item[0] for item in bounds) - 1000
    min_y = min(item[1] for item in bounds) - 1000
    max_x = max(item[2] for item in bounds) + 1000
    max_y = max(item[3] for item in bounds) + 1000

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    total = len(PROPERTIES) * len(DEPTHS)
    completed = 0

    with requests.Session() as session:
        for property_name in PROPERTIES:
            for depth in DEPTHS:
                completed += 1
                coverage_id = f"{property_name}_{depth}_mean"
                output_file = OUTPUT_DIR / f"soilgrids_{coverage_id}.tif"

                print(f"[{completed}/{total}] Downloading {coverage_id}...")

                params = [
                    ("map", f"/map/{property_name}.map"),
                    ("SERVICE", "WCS"),
                    ("VERSION", "2.0.1"),
                    ("REQUEST", "GetCoverage"),
                    ("COVERAGEID", coverage_id),
                    ("FORMAT", "GEOTIFF_INT16"),
                    ("SUBSET", f"X({min_x:.2f},{max_x:.2f})"),
                    ("SUBSET", f"Y({min_y:.2f},{max_y:.2f})"),
                    ("SUBSETTINGCRS", SOIL_CRS_URL),
                    ("OUTPUTCRS", SOIL_CRS_URL),
                ]

                response = session.get(
                    WCS_URL,
                    params=params,
                    timeout=300,
                )
                response.raise_for_status()

                # Catch a WCS error returned as XML instead of a GeoTIFF.
                if not response.content.startswith((b"II*\x00", b"MM\x00*")):
                    message = response.text[:1000]
                    raise RuntimeError(
                        f"SoilGrids did not return a GeoTIFF for {coverage_id}.\n"
                        f"Server response:\n{message}"
                    )

                output_file.write_bytes(response.content)
                print(f"Saved {output_file.name} ({len(response.content):,} bytes)")
                time.sleep(1)

    print(f"\nFinished. Soil raster files are in:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()