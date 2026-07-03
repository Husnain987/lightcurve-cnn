"""Download the KOI cumulative catalog from the NASA Exoplanet Archive TAP API."""

from pathlib import Path

import requests

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

QUERY = """
SELECT kepid, kepoi_name, koi_disposition, koi_period, koi_time0bk, koi_duration
FROM cumulative
WHERE koi_disposition IN ('CONFIRMED', 'FALSE POSITIVE')
  AND koi_period IS NOT NULL
  AND koi_time0bk IS NOT NULL
"""

OUT_PATH = Path("data/raw/koi_catalog.csv")


def main():
    params = {"query": " ".join(QUERY.split()), "format": "csv"}
    print("Requesting KOI catalog from NASA Exoplanet Archive...")
    response = requests.get(TAP_URL, params=params, timeout=120)
    response.raise_for_status()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(response.text)

    n_rows = response.text.count("\n") - 1
    print(f"Saved {n_rows} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()