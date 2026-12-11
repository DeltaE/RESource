"""Existing power plants: a region's list of built plants, kept in its store.

The list is reference evidence for maps and checks, for example whether existing
wind farms sit in a region's cheapest cost bands. RESource does not use it to
size, cost or cluster anything.

Input is a CSV with one row per plant. Column names are matched without regard
to case:

============  ================  ========
column        also accepted     required
============  ================  ========
technology    tech              yes
latitude      lat               yes
longitude     lon, lng          yes
name                            no
capacity_MW   capacity          no
status                          no
coord_source                    no
source                          no
============  ================  ========

Coordinates are decimal degrees on WGS 84 (EPSG:4326). Empty cells stay empty:
nothing is filled in. Other columns are kept as text. The table index is the
plant's data row in the CSV (0 = first row after the header).

The plants of one region are written to the store table ``existing_plants``
(point geometry, EPSG:4326), replacing any earlier copy; the table records the
CSV path and its SHA-256 as attributes. A region with no listed plant gets no
table. The dash draws the plants when the table is present.

Usage::

    python -m RESource.existing_plants PLANTS_CSV STORE [STORE ...] [--region-column COLUMN]

The region code of a store is taken from its file name
(``resources_<country>_<region>_<scenario>_<year>_<date>.h5``) unless
``--region`` is given. With ``--region-column`` a store receives the plants whose
code in that column matches its region; without it, the plants whose point lies
inside the store's ``boundary`` table. A store's table is rewritten on every run,
so rerun this after the workflow rebuilds a store.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import warnings
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import h5py
import pandas as pd
import pyproj
from shapely.geometry.base import BaseGeometry

from RESource.hdf5_handler import DataHandler

STORE_KEY = "existing_plants"
CRS = "EPSG:4326"
COLUMNS = (
    "technology",
    "name",
    "capacity_MW",
    "status",
    "latitude",
    "longitude",
    "coord_source",
    "source",
)
REQUIRED = ("technology", "latitude", "longitude")
ALIASES = {
    "technology": ("technology", "tech"),
    "latitude": ("latitude", "lat"),
    "longitude": ("longitude", "lon", "lng"),
    "name": ("name",),
    "capacity_MW": ("capacity_mw", "capacity"),
    "status": ("status",),
    "coord_source": ("coord_source",),
    "source": ("source",),
}
STORE_NAME = re.compile(r"^resources_([^_]+)_([^_]+)_(.+)_(\d{4})_(\d{8})\.h5$")


def _lines(mask: pd.Series) -> str:
    """CSV line numbers (header = line 1) of the rows flagged in *mask*."""
    return ", ".join(str(i + 2) for i in mask[mask].index)


def read_plants(path: str | Path) -> gpd.GeoDataFrame:
    """Read a plant list and check it; raise ValueError naming the CSV lines at fault."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    raw.columns = [str(c).strip() for c in raw.columns]
    lower = {c.lower(): c for c in raw.columns}
    rename = {}
    for column, names in ALIASES.items():
        found = next((lower[n] for n in names if n in lower), None)
        if found is not None:
            rename[found] = column
    missing = [c for c in REQUIRED if c not in rename.values()]
    if missing:
        raise ValueError(f"{path}: missing column(s): {', '.join(missing)}")
    df = raw.rename(columns=rename).apply(lambda s: s.str.strip())

    df["technology"] = df["technology"].str.lower()
    empty = df["technology"] == ""
    if empty.any():
        raise ValueError(f"{path}: no technology on line(s) {_lines(empty)}")
    for column, low, high in (("latitude", -90, 90), ("longitude", -180, 180)):
        values = pd.to_numeric(df[column], errors="coerce")
        bad = values.isna() | ~values.between(low, high)
        if bad.any():
            raise ValueError(
                f"{path}: {column} missing or outside [{low}, {high}] on line(s) {_lines(bad)}"
            )
        df[column] = values
    if "capacity_MW" in df:
        values = pd.to_numeric(df["capacity_MW"], errors="coerce")
        bad = (values.isna() & (df["capacity_MW"] != "")) | (values < 0)
        if bad.any():
            raise ValueError(f"{path}: capacity_MW is not a number >= 0 on line(s) {_lines(bad)}")
        df["capacity_MW"] = values
    else:
        df["capacity_MW"] = float("nan")
    for column in COLUMNS:
        if column not in df:
            df[column] = ""
    df = df[list(COLUMNS) + [c for c in df.columns if c not in COLUMNS]]
    df.index.name = "csv_row"
    return gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]), crs=CRS
    )


def store_region(store: str | Path) -> str:
    """Region code from a store file name ``resources_<country>_<region>_<...>.h5``."""
    match = STORE_NAME.match(Path(store).name)
    if not match:
        raise ValueError(
            f"{store}: the file name does not follow "
            "resources_<country>_<region>_<scenario>_<year>_<date>.h5; give the region explicitly"
        )
    return match.group(2)


def store_boundary(store: str | Path) -> BaseGeometry | None:
    """Union of the store's ``boundary`` table in EPSG:4326, or None without one."""
    with pd.HDFStore(store, "r") as h5:
        if "/boundary" not in h5.keys():
            return None
    boundary = DataHandler(store).from_store("boundary")
    if boundary is None or not len(boundary):
        return None
    return boundary.to_crs(CRS).geometry.union_all()


def select_region(
    plants: gpd.GeoDataFrame,
    *,
    region: str | None = None,
    region_column: str | None = None,
    boundary: BaseGeometry | None = None,
) -> gpd.GeoDataFrame:
    """The plants of one region: by code in *region_column*, else by *boundary*.

    Plants on the boundary line count as inside.
    """
    if region_column is not None:
        if region_column not in plants:
            raise ValueError(f"no column {region_column!r} in the plant list")
        if region is None:
            raise ValueError("a region code is needed with region_column")
        return plants[plants[region_column] == region]
    if boundary is None:
        raise ValueError("give region_column and region, or a boundary")
    return plants[plants.geometry.covered_by(boundary)]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _one_text_block(frame: pd.DataFrame) -> pd.DataFrame:
    """*frame* with all its text columns in one object block, columns in the same order.

    pandas' fixed HDF5 format writes each block of text as its own array with a 1 MiB
    minimum, and every string-dtype column is a block of its own: eight text columns
    took 8 MiB for a few plants. One object block takes one array.
    """
    text = [c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
    merged = pd.DataFrame(
        frame[text].to_numpy(dtype=object), index=frame.index, columns=text, dtype=object
    )
    return pd.concat([merged, frame.drop(columns=text)], axis=1)[list(frame.columns)]


def write_plants(
    store: str | Path, plants: gpd.GeoDataFrame, *, source: str | Path | None = None
) -> None:
    """Replace the store's ``existing_plants`` table with *plants*.

    Records the source CSV (path and SHA-256), the row count and the write time
    as attributes of the table. An empty selection removes the table instead, so a
    store never keeps plants from an earlier list (pandas stores a zero-row table as
    placeholders that the dash's browser reader does not rebuild).
    """
    if plants.empty:
        with pd.HDFStore(store, "a") as h5:
            if f"/{STORE_KEY}" in h5.keys():
                h5.remove(STORE_KEY)
        return
    # Geometry goes in as WKT text with the CRS beside it, as DataHandler stores other
    # tables; done here so that an empty selection is written the same way.
    frame = pd.DataFrame(plants.drop(columns=plants.geometry.name))
    frame["geometry"] = plants.geometry.to_wkt().astype(object)
    frame = _one_text_block(frame)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)  # text columns
        DataHandler(store).to_store(frame, STORE_KEY, force_update=True)
    with pd.HDFStore(store, "a") as h5:
        h5.get_storer(STORE_KEY).attrs.resource_crs_wkt = pyproj.CRS(plants.crs or CRS).to_wkt()
    attrs = {
        "resource_rows": len(plants),
        "resource_written_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if source is not None:
        attrs["resource_source_file"] = str(source)
        attrs["resource_source_sha256"] = _sha256(Path(source))
    with h5py.File(store, "a") as h5:
        for key, value in attrs.items():
            h5[STORE_KEY].attrs[key] = value


def load_plants(store: str | Path) -> gpd.GeoDataFrame | None:
    """The store's existing plants, or None when the store has no such table."""
    with pd.HDFStore(store, "r") as h5:
        if f"/{STORE_KEY}" not in h5.keys():
            return None
    return DataHandler(store).from_store(STORE_KEY)


def _label(row: pd.Series) -> str:
    name = row["name"] or "unnamed"
    return f"{name} ({row['technology']}, {row['latitude']:.4f}, {row['longitude']:.4f})"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m RESource.existing_plants",
        description="Write a list of existing plants into RESource regional stores.",
    )
    parser.add_argument("plants_csv", type=Path, help="CSV with one row per plant")
    parser.add_argument("stores", nargs="+", type=Path, help="regional store(s) (.h5)")
    parser.add_argument(
        "--region-column",
        help="column holding each plant's region code; without it, plants are "
        "selected by the store's boundary",
    )
    parser.add_argument(
        "--region", help="region code to use instead of the store's file name (one store only)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="report what would be written; change nothing"
    )
    args = parser.parse_args(argv)
    if args.region and len(args.stores) > 1:
        parser.error("--region works with one store only")

    plants = read_plants(args.plants_csv)
    taken = pd.Series(0, index=plants.index)
    for store in args.stores:
        region = args.region or store_region(store)
        boundary = store_boundary(store)
        if args.region_column is None and boundary is None:
            print(f"{store}: no boundary table; use --region-column", file=sys.stderr)
            return 1
        chosen = select_region(
            plants, region=region, region_column=args.region_column, boundary=boundary
        )
        counts = ", ".join(f"{t} {n}" for t, n in chosen["technology"].value_counts().items())
        action = "would write" if args.dry_run else "wrote"
        print(f"{region}: {action} {len(chosen)} plants ({counts or 'none'}) to {store}")
        if boundary is not None:
            for _, row in chosen[~chosen.geometry.covered_by(boundary)].iterrows():
                print(f"  outside the store boundary: {_label(row)}")
        if not args.dry_run:
            write_plants(store, chosen, source=args.plants_csv)
        taken[chosen.index] += 1
    for count, what in ((0, "in no store"), (2, "in more than one store")):
        rows = plants[taken == count] if count == 0 else plants[taken >= count]
        if len(rows):
            print(f"{len(rows)} plant(s) {what}:")
            for _, row in rows.iterrows():
                print(f"  {_label(row)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
