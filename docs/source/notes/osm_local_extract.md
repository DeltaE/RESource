# Design note: OSM from a local extract (`infrastructure.OSM.source: pbf`)

Date: 2026-12-05. Status: implemented (`src/RESource/osm_pbf.py`, `src/RESource/osm.py`).

## Problem

`OSMData` fetched every tag query from the Overpass API (`osmnx.features_from_place`).
For Bangladesh BD-02 (Chittagong) Overpass returned a non-JSON error page after about
60 s on the aeroway query, twice (2026-11-22, 2026-12-05), so the run failed with
`JSONDecodeError`. Overpass results also change over time, so regions run on
different days use different OSM states.

## Options

1. Retry/back off on Overpass. Still online, still not a single snapshot.
2. Local extract read with the GDAL OSM driver through `pyogrio` (already locked).
3. Local extract read with `pyrosm` or `osmium`. Neither is in `uv.lock`; would add
   a compiled dependency.

Chosen: option 2. No new dependency.

## Configuration

```yaml
infrastructure:
  OSM:
    root: data/downloaded_data/OSM
    source: pbf            # overpass (default) | pbf
    pbf_path: data/downloaded_data/OSM/geofabrik/bangladesh-latest.osm.pbf
    data_keys: {...}       # unchanged
```

`source` defaults to `overpass`, so CAN and WB6 configs behave exactly as before
and keep their existing cache files. `validate_osm_config` rejects an unknown source
or `pbf` without `pbf_path`; `resource --validate-only` also checks that the file exists,
together with every custom land layer that the run cannot download or build.

## Tag mapping

Each `data_keys.<key>.tags` list means "OSM key `<key>` with one of these values",
as before. For each GDAL OSM layer (`points`→node, `lines`→way,
`multilinestrings`→relation, `multipolygons`→way or relation) an OGR SQL filter is
built: the key's own column if the layer has one (e.g. `aeroway` on
`multipolygons`), otherwise `other_tags LIKE '%"key"=>"value"%'`. The result is
post-filtered exactly on the parsed tag value, limited to the region bounding box,
and kept if it intersects the GADM region boundary (the Overpass rule; no clipping).
Output columns: `element, id, <key>, name, geometry` (EPSG:4326), which is what
downstream code (`power_nodes`, `lands`) reads.

## Caching

Layers are cached as GeoJSON under `<root>/pbf/<stem>_<sha256[:12]>/<region>_<key>.geojson`.
A new extract gets a new folder, so layers from different snapshots never mix, and
the Overpass caches in `<root>/` are not reused for `pbf` runs.

## Failure behaviour

- Missing or unreadable extract: `OSMSourceError` with the path and the config key.
- No matching features: a warning is logged and an empty layer is returned; it is
  **not** written to the cache. `lands` already skips an empty aeroway layer with an alert.

## Equivalence check

CAN/WB6 code path is unchanged (default `overpass`). The pbf path is covered by
`tests/test_osm_pbf.py` with a tiny `.osm` XML fixture (the GDAL driver reads both
formats), and by the BD-02 smoke run.
