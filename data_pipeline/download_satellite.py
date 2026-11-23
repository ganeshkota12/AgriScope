import getpass
import json
import time
from pathlib import Path, PurePosixPath

import requests


API = "https://appeears.earthdatacloud.nasa.gov/api/"

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY_FILE = ROOT / "data" / "raw" / "boundaries" / "ap_districts_13.geojson"
OUTPUT_DIR = ROOT / "data" / "raw" / "satellite" / "modis_2000_2023"

DATE_RANGES = [
    ("2000_2002", "02-18-2000", "12-31-2002"),
    ("2003_2005", "01-01-2003", "12-31-2005"),
    ("2006_2008", "01-01-2006", "12-31-2008"),
    ("2009_2011", "01-01-2009", "12-31-2011"),
    ("2012_2014", "01-01-2012", "12-31-2014"),
    ("2015_2017", "01-01-2015", "12-31-2017"),
    ("2018_2020", "01-01-2018", "12-31-2020"),
    ("2021_2023", "01-01-2021", "06-30-2023"),
]


LAYERS = [
    {"product": "MOD13Q1.061", "layer": "_250m_16_days_NDVI"},
    {"product": "MOD13Q1.061", "layer": "_250m_16_days_EVI"},
    {"product": "MOD09A1.061", "layer": "sur_refl_b02"},
    {"product": "MOD09A1.061", "layer": "sur_refl_b06"},
]


def submit_and_download(session, headers, districts, label, start_date, end_date):
    task = {
        "task_type": "area",
        "task_name": f"AgriScope_MODIS_AP13_{label}",
        "params": {
            "dates": [{"startDate": start_date, "endDate": end_date}],
            "layers": LAYERS,
            "output": {
                "format": {"type": "netcdf4"},
                "projection": "sinu_modis",
            },
            "geo": districts,
        },
    }

    print(f"\nSubmitting {label}: {start_date} to {end_date}")
    response = session.post(
        f"{API}task",
        json=task,
        headers=headers,
        timeout=120,
    )

    if not response.ok:
        raise RuntimeError(
            f"AppEEARS rejected range {label} "
            f"(HTTP {response.status_code}):\n{response.text}"
        )

    task_info = response.json()
    task_id = task_info.get("task_id")
    if not task_id:
        raise RuntimeError(f"No task ID returned for {label}: {task_info}")

    print(f"Task ID: {task_id}")
    print("Waiting for processing...")

    while True:
        status_response = session.get(
            f"{API}task/{task_id}",
            headers=headers,
            timeout=60,
        )
        status_response.raise_for_status()
        status_info = status_response.json()
        status = str(status_info.get("status", "")).lower()

        print(f"{label} status: {status or 'unknown'}")

        if status in {"done", "complete", "completed"}:
            break

        if status in {"error", "failed"}:
            raise RuntimeError(
                f"AppEEARS task {label} failed:\n"
                + json.dumps(status_info, indent=2)
            )

        time.sleep(60)

    bundle_response = session.get(
        f"{API}bundle/{task_id}",
        headers=headers,
        timeout=120,
    )
    bundle_response.raise_for_status()
    files = bundle_response.json().get("files", [])

    if not files:
        raise RuntimeError(f"No output files found for task {label}.")

    range_folder = OUTPUT_DIR / label
    range_folder.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {len(files)} files for {label}...")

    for index, item in enumerate(files, start=1):
        file_id = item["file_id"]
        relative_name = PurePosixPath(item["file_name"])

        if ".." in relative_name.parts:
            raise ValueError(f"Unsafe output filename: {relative_name}")

        destination = range_folder.joinpath(*relative_name.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)

        expected_size = item.get("file_size")
        if destination.is_file() and expected_size == destination.stat().st_size:
            print(f"[{index}/{len(files)}] Already saved: {relative_name}")
            continue

        download = session.get(
            f"{API}bundle/{task_id}/{file_id}",
            headers=headers,
            stream=True,
            allow_redirects=True,
            timeout=180,
        )
        download.raise_for_status()

        with destination.open("wb") as output_file:
            for chunk in download.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output_file.write(chunk)

        print(f"[{index}/{len(files)}] Saved: {relative_name}")

    print(f"Finished range {label}: {range_folder}")


def main():
    if not BOUNDARY_FILE.is_file():
        raise FileNotFoundError(f"District GeoJSON not found: {BOUNDARY_FILE}")

    with BOUNDARY_FILE.open("r", encoding="utf-8") as file:
        districts = json.load(file)

    if districts.get("type") != "FeatureCollection":
        raise ValueError("The district file must be a GeoJSON FeatureCollection.")

    features = districts.get("features", [])
    if len(features) != 13:
        raise ValueError(f"Expected 13 district polygons; found {len(features)}.")

    print(f"Using {len(features)} district polygons.")
    print(f"Satellite output folder: {OUTPUT_DIR}")
    print("Enter your NASA Earthdata login. Your password will not be shown or saved.")

    username = input("Earthdata username: ").strip()
    password = getpass.getpass("Earthdata password: ")

    session = requests.Session()
    login_response = session.post(
        f"{API}login",
        auth=(username, password),
        timeout=60,
    )
    login_response.raise_for_status()
    token = login_response.json().get("token")

    if not token:
        raise RuntimeError("Login succeeded, but AppEEARS returned no token.")

    headers = {"Authorization": f"Bearer {token}"}

    for label, start_date, end_date in DATE_RANGES:
        submit_and_download(
            session,
            headers,
            districts,
            label,
            start_date,
            end_date,
        )

    print("\nAll satellite date ranges finished.")
    print(f"Files are under: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()