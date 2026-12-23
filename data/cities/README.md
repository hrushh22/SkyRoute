# Real-city instances

Instances built from OpenStreetMap for the drone-routing benchmark. Each file is an
`Instance` JSON (`Instance.load(path)`), with `origin` set to the (lat, lon) of the local
frame's (0, 0). Local frame: kilometres, x east, y north (equirectangular projection).

| file | area | customers | drones |
|---|---|---|---|
| `san_diego_50.json` | downtown San Diego, 10 x 10 km | 50 | 5 |
| `san_diego_100.json` | same area, different seed | 100 | 10 |
| `san_francisco_50.json` | Civic Center, San Francisco | 50 | 5 |
| `new_york_50.json` | Midtown Manhattan | 50 | 5 |
| `chicago_50.json` | the Loop, Chicago | 50 | 5 |
| `seattle_50.json` | downtown Seattle | 50 | 5 |

The depot is at the centre of each box (the origin). Customers are sampled (seeded) from
building centroids (`building=house|residential|apartments|yes`). Demands, time windows and
the drone model follow `skyroute.generator`: every customer can be served by a direct sortie
from the depot (payload, battery, window and horizon), so infeasibility only comes from
routing and fleet decisions.

## How zones are approximated (simplifications)

Zones are **not** real FAA/EASA airspace. They are a convex, simplified stand-in built from OSM
features inside the box plus a 2 km margin:

- `aeroway=aerodrome`: circle (circumscribed 16-gon) around the centre of the feature's convex
  hull, radius max(hull radius, 1.5 km). Real controlled airspace is layered and far larger.
- `aeroway=heliport`, `amenity=hospital`: circle of radius max(hull radius, 0.3 km).
- `amenity=prison`, `landuse=military`, `leisure=stadium`: convex hull of the feature grown by
  0.1 km. Non-convex sites are therefore over-covered.
- Overlapping zones are replaced by the convex hull of their union, unless that hull would be
  more than 2.5x the combined area (then both stay, overlapping).
- Zones covering the depot (within 0.1 km) are dropped. Nodes/ways missing or mis-tagged in OSM
  are missing here. Temporary flight restrictions, altitude, and Part 107 rules are ignored.

## Other simplifications

- Customer pool: the box is split into a 4 x 4 grid and each cell contributes at most 600
  buildings (Overpass `out center 600`, id order) to keep downloads small. Sampling is
  therefore roughly uniform over the area, not proportional to real building density.
- Wind is a constant vector per city: an approximate annual mean speed and prevailing
  direction (rounded from NOAA NCEI climate normals of each city's main airport station:
  San Diego 3.5 m/s, San Francisco 4.7, New York 4.7, Chicago 4.9, Seattle 3.9; directions
  are rough prevailing values). It is capped at 0.3 of the airspeed (1 km/min), i.e. 5 m/s.
- The depot is the box centre, not a real warehouse.

## Attribution

Map data (c) OpenStreetMap contributors, available under the Open Database Licence (ODbL),
https://www.openstreetmap.org/copyright. These files are derived databases and carry the same
licence terms (attribution, share-alike).

## Rebuild

Needs network access to the public Overpass API (queries are small, sequential and cached in
`$SKYROUTE_OSM_CACHE`, default `/Volumes/Expansion/devenv-drone/tmp/osm_cache`):

    python scripts/build_cities.py            # all cities
    python scripts/build_cities.py seattle    # one city

Seeds are fixed in the script, but OSM changes over time, so a rebuild can differ from the
committed files.
