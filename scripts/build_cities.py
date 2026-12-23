"""Build data/cities/<city>_<n>.json from OpenStreetMap (Overpass). Needs network.

    python scripts/build_cities.py [city ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from skyroute.osm import city_instance

OUT = Path(__file__).resolve().parents[1] / "data" / "cities"

# name, centre (lat, lon), customers, seed
CITIES = [
    ("san_diego", (32.7157, -117.1611), 50, 101),  # downtown
    ("san_francisco", (37.7793, -122.4193), 50, 102),  # Civic Center
    ("new_york", (40.7549, -73.9840), 50, 103),  # Midtown Manhattan
    ("chicago", (41.8819, -87.6278), 50, 104),  # the Loop
    ("seattle", (47.6062, -122.3321), 50, 105),  # downtown
    ("san_diego", (32.7157, -117.1611), 100, 106),
]


def main(argv: list[str]) -> None:
    rows = []
    for city, centre, n, seed in CITIES:
        if argv and city not in argv:
            continue
        name = f"{city}_{n}"
        try:
            info: dict = {}
            inst = city_instance(name, centre, size_km=10.0, n_customers=n, seed=seed, info=info)
        except Exception as exc:  # report and continue with the other cities
            print(f"{name}: FAILED ({type(exc).__name__}: {exc})")
            continue
        inst.save(OUT / f"{name}.json")
        t = inst.routing.time[0, 1:]
        rows.append((name, len(inst.zones), inst.n, float(t.mean()), inst.n_drones,
                     float(np.linalg.norm(inst.wind)), info.get("zones_dropped_at_depot", 0)))
    print(f"{'instance':<18}{'zones':>6}{'cust':>6}{'mean direct min':>17}{'drones':>7}"
          f"{'wind km/min':>13}{'dropped@depot':>15}")
    for r in rows:
        print(f"{r[0]:<18}{r[1]:>6}{r[2]:>6}{r[3]:>17.2f}{r[4]:>7}{r[5]:>13.3f}{r[6]:>15}")


if __name__ == "__main__":
    main(sys.argv[1:])
