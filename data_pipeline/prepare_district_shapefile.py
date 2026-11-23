from pathlib import Path
import zipfile

import geopandas as gpd


ROOT = Path(__file__).resolve().parents[1]
BOUNDARY_DIR = ROOT / "data" / "raw" / "boundaries"
SOURCE = BOUNDARY_DIR / "ap_districts_13.geojson"
OUTPUT_DIR = BOUNDARY_DIR / "ap_districts_13_gee_upload"
SHAPEFILE = OUTPUT_DIR / "ap_districts_13.shp"
ZIP_FILE = BOUNDARY_DIR / "ap_districts_13_gee_upload.zip"

if not SOURCE.is_file():
    raise FileNotFoundError(f"Boundary GeoJSON not found: {SOURCE}")

districts = gpd.read_file(SOURCE)

if len(districts) != 13:
    raise ValueError(f"Expected 13 district polygons, found {len(districts)}.")

# GeoJSON coordinates use WGS84 longitude and latitude.
if districts.crs is None:
    districts = districts.set_crs("EPSG:4326")

districts = districts.to_crs("EPSG:4326")

if districts.geometry.isna().any() or districts.geometry.is_empty.any():
    raise ValueError("The boundary file contains an empty district geometry.")
districts = districts[["district", "district_code_2011", "geometry"]].rename(
    columns={"district_code_2011": "dist_code"}
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
districts.to_file(SHAPEFILE, driver="ESRI Shapefile", encoding="UTF-8")

shapefile_parts = [
    path
    for path in OUTPUT_DIR.glob("ap_districts_13.*")
    if path.suffix.lower() in {".shp", ".shx", ".dbf", ".prj", ".cpg"}
]

required_parts = {".shp", ".shx", ".dbf"}
found_parts = {path.suffix.lower() for path in shapefile_parts}
if not required_parts.issubset(found_parts):
    raise RuntimeError(f"Shapefile is missing required parts. Found: {found_parts}")

with zipfile.ZipFile(ZIP_FILE, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in shapefile_parts:
        archive.write(path, arcname=path.name)

print(f"District features: {len(districts)}")
print(f"CRS: {districts.crs}")
print(f"Attribute fields: {list(districts.columns)}")
print(f"Shapefile folder: {OUTPUT_DIR}")
print(f"Earth Engine upload file: {ZIP_FILE}")