import json
import requests

API = "https://appeears.earthdatacloud.nasa.gov/api/"
PRODUCTS_TO_CHECK = ["MOD13Q1.061", "MOD09A1.061"]

for product_id in PRODUCTS_TO_CHECK:
    print(f"\n=== {product_id} ===")
    response = requests.get(f"{API}product/{product_id}", timeout=30)
    print("HTTP status:", response.status_code)
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2))