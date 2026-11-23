import csv
import json
import time
from pathlib import Path

import requests
from shapely.geometry import shape


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BOUNDARY_FILE = PROJECT_ROOT / "data" / "raw" / "boundaries" / "ap_districts_13.geojson"
OUTPUT_FILE = PROJECT_ROOT / "data" / "raw" / "weather" / "nasa_power_ap13_daily_1997_2023.csv"

NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMETERS = [
    "PRECTOTCORR",
    "T2M",
    "T2M_MIN",
    "T2M_MAX",
    "ALLSKY_SFC_SW_DWN",
]

START_DATE = "19970101"
END_DATE = "20230630"


def district_name(properties):
    """Find the district-name attribute in the downloaded boundary file."""
    preferred = ("districtname", "distname", "district", "dist", "dtname")

    for wanted in preferred:
        for key, value in properties.items():
            normalized_key = "".join(ch for ch in key.lower() if ch.isalnum())
            if normalized_key == wanted and isinstance(value, str) and value.strip():
                return value.strip()

    for key, value in properties.items():
        normalized_key = key.lower()
        if "dist" in normalized_key and "code" not in normalized_key:
            if isinstance(value, str) and value.strip():
                return value.strip()

    raise ValueError(
        "Could not find the district-name field. "
        f"Boundary fields are: {list(properties.keys())}"
    )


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

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output_rows = []

    for index, feature in enumerate(features, start=1):
        properties = feature.get("properties", {})
        name = district_name(properties)

        # Choose a point guaranteed to lie inside the district polygon.
        point = shape(feature["geometry"]).representative_point()
        latitude = point.y
        longitude = point.x

        print(f"[{index}/13] Downloading weather for {name}...")

        response = requests.get(
            NASA_URL,
            params={
                "parameters": ",".join(PARAMETERS),
                "community": "AG",
                "longitude": longitude,
                "latitude": latitude,
                "start": START_DATE,
                "end": END_DATE,
                "format": "JSON",
                "time-standard": "LST",
            },
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()

        parameter_data = result.get("properties", {}).get("parameter", {})
        missing = [parameter for parameter in PARAMETERS if parameter not in parameter_data]
        if missing:
            raise RuntimeError(
                f"NASA POWER did not return {missing} for {name}. "
                f"Response message: {result.get('messages', 'No message')}"
            )

        dates = sorted(
            set().union(*(parameter_data[parameter].keys() for parameter in PARAMETERS))
        )

        for date in dates:
            output_rows.append({
                "district_name": name,
                "latitude": latitude,
                "longitude": longitude,
                "date": f"{date[:4]}-{date[4:6]}-{date[6:8]}",
                **{
                    parameter: parameter_data[parameter].get(date, "")
                    for parameter in PARAMETERS
                },
            })

        # Keep requests sequential and gentle on NASA's service.
        time.sleep(1)

    fieldnames = [
        "district_name",
        "latitude",
        "longitude",
        "date",
        *PARAMETERS,
    ]

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"\nSaved {len(output_rows):,} daily records to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()