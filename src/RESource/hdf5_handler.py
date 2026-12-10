import json
import warnings
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np
import pandas as pd
import pyproj
from affine import Affine
from colorama import Fore, Style
from rasterio.crs import CRS
from shapely.geometry.base import BaseGeometry
from shapely.wkt import dumps, loads

import RESource.utility as utils


class DataHandler:
    """HDF5-based data storage manager for geospatial renewable energy datasets.

    Provides efficient storage and retrieval of large DataFrame and GeoDataFrame
    datasets using HDF5 format. Handles geometry serialization for spatial data
    and implements caching mechanisms for workflow optimization.

    Parameters
    ----------
    hdf_file_path : Path
        Path to the HDF5 storage file
    silent_initiation : bool, default True
        Suppress initialization messages
    show_structure : bool, default False
        Display HDF5 file structure on initialization

    Attributes
    ----------
    store : Path
        Path to the HDF5 storage file
    geom_columns : list
        Column names containing geometry data for special handling
    """

    def __init__(
        self,
        hdf_file_path: Path = None,
        silent_initiation: bool | None = True,
        show_structure: bool | None = False,
    ):
        """Initialize HDF5 data handler.

        Args:
            hdf_file_path: Path to HDF5 storage file
            silent_initiation: Suppress initialization messages
            show_structure: Display file structure after initialization
        """
        try:
            if hdf_file_path is None:
                warnings.warn(
                    "Store path not set during initialization. Define store path when calling methods.",
                    stacklevel=2,
                )
            else:
                self.store = Path(hdf_file_path)
                self.geom_columns = ["geometry", "nearest_connection_point", "centroid"]
                if not silent_initiation:
                    utils.print_update(level=2, message=f"Store initialized: {hdf_file_path}")
                if show_structure:
                    self.show_tree(self.store)

        except Exception as e:
            warnings.warn(f"Error initializing data handler: {e}", stacklevel=2)

    def to_store(
        self, data: pd.DataFrame, key: str, hdf_file_path: Path = None, force_update: bool = False
    ):
        """Save DataFrame or GeoDataFrame to HDF5 storage.

        Handles geometry serialization for spatial data and implements
        intelligent updates to avoid data duplication.

        Args:
            data: DataFrame or GeoDataFrame to store
            key: Storage key identifier
            hdf_file_path: Optional override for storage file path
            force_update: Force overwrite of existing data

        Raises:
            TypeError: If data is not a DataFrame or GeoDataFrame
        """

        if hdf_file_path is not None:
            self.store = Path(hdf_file_path)

        if isinstance(data, (pd.DataFrame, gpd.GeoDataFrame)):
            self.data_new = data.copy()
        # Proceed with saving to HDF5
        else:
            raise TypeError(
                f"{__name__}| ❌ to be stored 'data' must be a DataFrame or GeoDataFrame."
            )

        crs = data.crs if isinstance(data, gpd.GeoDataFrame) else None
        self._serialise_geometries(self.data_new)

        with pd.HDFStore(self.store, mode="a") as store:
            if key in store and not force_update:
                # Merge into the existing table. The new values win wherever both define
                # a cell; rows and columns that exist on only one side are kept. Before
                # this change existing columns were silently left at their old values.
                existing = store.get(key)
                if crs is None:
                    crs = self._stored_crs(store, key)
                new_rows = self.data_new.index.difference(existing.index, sort=False)
                merged = existing.reindex(existing.index.append(new_rows))
                for column in self.data_new.columns:
                    if column in merged.columns:
                        merged.loc[self.data_new.index, column] = self.data_new[column]
                    else:
                        merged[column] = self.data_new[column].reindex(merged.index)
                self.updated_data = merged
                action = "Updated"
            else:
                self.updated_data = self.data_new
                action = "Saved"

            store.put(key, self.updated_data)
            if crs is not None:
                store.get_storer(key).attrs.resource_crs_wkt = pyproj.CRS(crs).to_wkt()

        utils.print_update(
            level=3,
            message=f"{__name__}| 💾 {action} '{key}' in {self.store}",
        )

    def _serialise_geometries(self, frame: pd.DataFrame) -> None:
        """Convert shapely geometry columns to WKT text in place (HDF5 stores text)."""
        for geom_col in self.geom_columns:
            if geom_col in frame.columns and not frame.empty:
                if (
                    frame[geom_col].map(lambda g: isinstance(g, BaseGeometry)).any()
                ):  # not just row 0: it may be missing
                    # Missing values (None/NaN, e.g. a cell with no grid node in range) stay missing;
                    # the reader only parses strings, so they round-trip unchanged.
                    frame[geom_col] = frame[geom_col].apply(
                        lambda g: dumps(g) if isinstance(g, BaseGeometry) else None
                    )

    @staticmethod
    def _stored_crs(store: pd.HDFStore, key: str) -> pyproj.CRS | None:
        """CRS saved with *key*, or None for tables written before CRS was recorded."""
        wkt = getattr(store.get_storer(key).attrs, "resource_crs_wkt", None)
        return pyproj.CRS.from_wkt(str(wkt)) if wkt else None

    def from_store(self, key: str):
        """Load data from HDF5 storage with geometry reconstruction.

        Automatically handles geometry deserialization for spatial datasets
        and returns appropriate DataFrame or GeoDataFrame objects.

        Args:
            key: Storage key identifier

        Returns:
            DataFrame or GeoDataFrame with reconstructed geometry columns

        Raises:
            KeyError: If storage key is not found
        """
        try:
            with pd.HDFStore(self.store, "r") as store:
                if key not in store:
                    utils.print_update(
                        level=3,
                        message=f"{__name__}| ❌ Error: Key '{key}' not found in {self.store}",
                    )
                    return None

                self.data = store.get(key)
                stored_crs = self._stored_crs(store, key)

                # Rebuild every WKT geometry column, not just the first one found.
                for geom_col in self.geom_columns:
                    if geom_col in self.data.columns:
                        self.data[geom_col] = self.data[geom_col].apply(
                            lambda v: loads(v) if isinstance(v, str) else v
                        )

                if "geometry" in self.data.columns:
                    # Tables written before CRS was recorded were always EPSG:4326.
                    return gpd.GeoDataFrame(
                        self.data, geometry="geometry", crs=stored_crs or "EPSG:4326"
                    )

                if key == "timeseries":
                    utils.print_info(
                        f"{__name__}| 'timeseries' key access suggestions: use '.solar' to "
                        "access Solar-timeseries and '.wind' for Wind-timeseries."
                    )

                return self.data
        except Exception as e:
            utils.print_update(
                level=3, message=f"{__name__}| ❌ Error loading data from store: {e}"
            )
            return None

    def refresh(self):
        """
        Initialize a new DataHandler instance with the current store path.
        This method is useful for reloading the DataHandler with the same store path without needing to reinitialize the entire class.

        Parameters:
            None

        Returns:
            DataHandler: A new instance of DataHandler with the same store path.
        """
        return DataHandler(self.store, silent_initiation=True, show_structure=False)

    @staticmethod
    def show_tree(store_path, show_dataset: bool = False):
        """
        This method provides a structured view of the keys and datasets within the HDF5 file, allowing users to understand its organization.

        parameters:
            store_path (Path): Path to the HDF5 file.
            show_dataset (bool): If True, also show datasets within the groups.
        Raises:
            Exception: If there is an error reading the file.
        Returns:
            None: This method prints the structure to the console.

        """

        def print_structure(name, obj, indent=""):
            """Helper function to recursively print the structure."""
            if isinstance(obj, h5py.Group):
                print(
                    f"{indent}{Fore.LIGHTBLUE_EX}[key]{Style.RESET_ALL} {Fore.LIGHTGREEN_EX}{name}{Style.RESET_ALL}"
                )
                # Iterate through the group's keys and call recursively
                for sub_key in obj.keys():
                    print_structure(f"{name}/{sub_key}", obj[sub_key], indent + "  └─ ")
            elif show_dataset and isinstance(obj, h5py.Dataset):
                print(f"{indent}[Dataset] {name} - Shape: {obj.shape}, Type: {obj.dtype}")

        try:
            with h5py.File(store_path, "r") as f:
                utils.print_module_title(f"{__name__}|🗄️ Structure of HDF5 file: {store_path}")
                for key in f.keys():
                    print_structure(key, f[key])
                print("\n")
                utils.print_update(level=1, message="To access the data : ")
                utils.print_update(level=2, message="<datahandler instance>.from_store('<key>')")
        except Exception as e:
            utils.print_update(message=f"{__name__}|  ❌ Error reading file: {e}", alert=True)

    def set_metadata(self, metadata: dict, group: str = "_meta") -> None:
        """Attach standalone metadata (config, provenance, runtime info, ...) to the store.

        Each top-level key in *metadata* is written as an HDF5 attribute on
        *group*, JSON-encoded unless it is already an HDF5-native scalar
        string. Existing attrs under *group* are preserved and merged with
        the new ones, so repeated calls (e.g. once per pipeline step) don't
        clobber unrelated keys. A ``_meta_updated_at`` attr is refreshed on
        every call.

        Args:
            metadata: Mapping of metadata keys to JSON-serialisable values.
            group: HDF5 group under which attrs are stored (default ``_meta``).
        """
        with h5py.File(self.store, "a") as hdf_file:
            meta_group = hdf_file.require_group(group)
            for key, value in metadata.items():
                meta_group.attrs[key] = (
                    value if isinstance(value, str) else json.dumps(value, default=str)
                )
            meta_group.attrs["_meta_updated_at"] = datetime.now(UTC).isoformat()
        utils.print_update(
            level=3,
            message=f"{__name__}| 💾 Metadata ({list(metadata)}) written to '{group}' in {self.store}",
        )

    def get_metadata(self, key: str | None = None, group: str = "_meta") -> dict | object | None:
        """Read metadata previously written with :meth:`set_metadata`.

        Args:
            key: Specific metadata attribute to fetch. Returns the full dict when None.
            group: HDF5 group metadata was stored under.

        Returns:
            The decoded value for *key*, or a dict of all decoded attrs under *group*.
        """
        with h5py.File(self.store, "r") as hdf_file:
            if group not in hdf_file:
                return None if key else {}
            attrs = dict(hdf_file[group].attrs)

        def _decode(value):
            if isinstance(value, str):
                try:
                    return json.loads(value)
                except json.JSONDecodeError:
                    return value
            return value

        if key is not None:
            return _decode(attrs[key]) if key in attrs else None
        return {k: _decode(v) for k, v in attrs.items()}

    def save_image(
        self,
        image: Path | bytes,
        key: str,
        group: str = "LandAnalytics/images",
        content_type: str = "image/png",
        **attrs,
    ) -> None:
        """Embed a rendered figure (e.g. a ``plt.savefig`` PNG) into the store.

        Complex spatial layers that aren't worth round-tripping as vector/
        raster data (e.g. multi-layer exclusion maps) can instead be saved as
        the already-rendered image, so a downstream dashboard can display them
        straight from the store without re-plotting.

        Args:
            image: Path to an image file on disk, or raw image bytes.
            key: Dataset name under *group* (e.g. ``'CLC_class_distribution'``).
            group: HDF5 group to nest the image dataset under.
            content_type: MIME type recorded as a dataset attr for the reader.
            **attrs: Extra scalar attrs stored alongside the image (e.g. ``title=``, ``source=``).
        """
        data = Path(image).read_bytes() if isinstance(image, (str, Path)) else bytes(image)
        full_key = f"{group}/{key}"
        with h5py.File(self.store, "a") as hdf_file:
            if full_key in hdf_file:
                del hdf_file[full_key]
            dataset = hdf_file.create_dataset(full_key, data=np.frombuffer(data, dtype="uint8"))
            dataset.attrs["content_type"] = content_type
            dataset.attrs["created_at"] = datetime.now(UTC).isoformat()
            for attr_key, attr_value in attrs.items():
                dataset.attrs[attr_key] = (
                    attr_value
                    if isinstance(attr_value, str)
                    else json.dumps(attr_value, default=str)
                )
        utils.print_update(
            level=3, message=f"{__name__}| 🖼️ Image saved to '{full_key}' in {self.store}"
        )

    def load_image(self, key: str, group: str = "LandAnalytics/images") -> bytes | None:
        """Retrieve image bytes previously written with :meth:`save_image`."""
        full_key = f"{group}/{key}"
        with h5py.File(self.store, "r") as hdf_file:
            if full_key not in hdf_file:
                return None
            return hdf_file[full_key][()].tobytes()

    def save_raster(
        self,
        data: np.ndarray,
        key: str,
        *,
        crs: CRS | str,
        transform: Affine,
        nodata: float | None,
        units: str,
        provenance: dict,
        group: str = "LandAnalytics/rasters",
    ) -> None:
        """Store a single-band raster and its spatial metadata without overwriting.

        Args:
            data: Two-dimensional raster values, including nodata.
            key: Dataset name under the raster group.
            crs: Raster coordinate reference system.
            transform: Affine transform mapping pixel coordinates to the CRS.
            nodata: Raster nodata value, or None when not defined.
            units: Units of the raster values.
            provenance: JSON-serializable source and processing details.
            group: HDF5 group containing the raster dataset.

        Raises:
            ValueError: If the raster is not two-dimensional or lacks a CRS.
            FileExistsError: If the raster dataset already exists.
        """
        if data.ndim != 2:
            raise ValueError("Raster data must be a two-dimensional array")
        if not crs:
            raise ValueError("Raster CRS is required")
        crs_wkt = CRS.from_user_input(crs).to_wkt()
        provenance_json = json.dumps(provenance)
        full_key = f"{group}/{key}"
        with h5py.File(self.store, "a") as hdf_file:
            if full_key in hdf_file:
                raise FileExistsError(f"Raster already exists in store: {full_key}")
            dataset = hdf_file.create_dataset(full_key, data=data, compression="gzip")
            dataset.attrs["crs_wkt"] = crs_wkt
            dataset.attrs["transform"] = tuple(transform)[:6]
            dataset.attrs["units"] = units
            dataset.attrs["provenance"] = provenance_json
            if nodata is not None:
                dataset.attrs["nodata"] = nodata

    def load_raster(
        self, key: str, group: str = "LandAnalytics/rasters"
    ) -> tuple[np.ndarray, dict]:
        """Load a raster and the CRS, transform, nodata, units and provenance."""
        full_key = f"{group}/{key}"
        with h5py.File(self.store, "r") as hdf_file:
            dataset = hdf_file[full_key]
            data = dataset[()]
            metadata = {
                "crs": CRS.from_wkt(dataset.attrs["crs_wkt"]),
                "transform": Affine(*dataset.attrs["transform"]),
                "nodata": dataset.attrs.get("nodata"),
                "units": dataset.attrs["units"],
                "provenance": json.loads(dataset.attrs["provenance"]),
            }
        return data, metadata

    def list_group(self, group: str = "LandAnalytics") -> list[str]:
        """List dataset/sub-group names nested under *group* (for dash discovery)."""
        with h5py.File(self.store, "r") as hdf_file:
            if group not in hdf_file:
                return []
            return list(hdf_file[group].keys())

    def clean_store(self):
        """
        Cleans the HDF5 store by removing all keys and datasets.

        Parameters:
            None
        """
        # Remove all keys and datasets from the HDF5 store
        with h5py.File(self.store, "a") as hdf_file:
            keys_to_delete = list(hdf_file.keys())
            for key in keys_to_delete:
                del hdf_file[key]
        utils.print_update(
            level=3, message=f"{__name__}|🗑️ All keys have been deleted from the store: {self.store}"
        )

    @staticmethod
    def del_key(store_path, key_to_delete: str):
        """
        Deletes a specific key from the HDF5 file.

        Parameters:

            store_path (Path): Path to the HDF5 file.
            key_to_delete (str): The key to delete from the HDF5 file.
        Raises:
            KeyError: If the key does not exist in the HDF5 file.
        Returns:
            None: This method prints the status of the deletion operation.
        Example:
            >>> DataHandler.del_key(Path('data.h5'), 'my_key')
            This will delete 'my_key' from the 'data.h5' file if it exists
        """

        # Open the HDF5 file in read/write mode
        with h5py.File(store_path, "r+") as hdf_file:
            # Check if the key exists in the file
            if key_to_delete in hdf_file:
                del hdf_file[key_to_delete]
                utils.print_update(
                    level=3,
                    message=f"{__name__}|Key '{key_to_delete}' has been deleted.Store status:\n",
                )
                DataHandler(store_path).show_tree(store_path)
            else:
                utils.print_update(
                    level=3,
                    message=f"{__name__}|Key '{key_to_delete}' not found in the file. Store status:\n",
                )
                DataHandler(store_path).show_tree(store_path)
