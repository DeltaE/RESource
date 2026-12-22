import contextlib
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import atlite
import dask
import pandas as pd
import yaml

import RESource.utility as utils
from RESource.AttributesParser import AttributesParser
from RESource.boundaries import GADMBoundaries

os.environ["CDSAPI_URL"] = "https://cds.climate.copernicus.eu/api"

print_level_base = 3

DEFAULT_CDS_MAX_ATTEMPTS = 6
DEFAULT_CDS_BASE_DELAY_SECONDS = 60.0
DEFAULT_CDS_MAX_DELAY_SECONDS = 900.0

_TRANSIENT_CDS_MARKERS = (
    "number queued requests for this dataset is temporarily limited",
    "maximum number queued requests for this dataset has been reached",
    "request data sequentially",
    "too many requests",
    "temporarily unavailable",
    "service unavailable",
)

EDH_MODULE = "era5-edh"
CDS_MODULE = "era5"
SUPPORTED_ERA5_MODULES = (EDH_MODULE, CDS_MODULE)
EDH_API_KEY_ENV = "EARTHDATAHUB_API_KEY"
DEFAULT_EDH_CREDENTIALS_PATH = "credentials/edh_api.yaml"


def load_edh_api_key(credentials_path: str | Path = DEFAULT_EDH_CREDENTIALS_PATH) -> str | None:
    """Return the Earth Data Hub API key, or ``None`` when none is configured.

    The ``EARTHDATAHUB_API_KEY`` environment variable takes precedence. Otherwise
    the YAML file may contain either the bare key or a mapping with ``api_key``.
    The key is never logged.
    """
    env_key = os.environ.get(EDH_API_KEY_ENV, "").strip()
    if env_key:
        return env_key

    path = Path(credentials_path)
    if not path.is_file():
        return None
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(content, dict):
        content = content.get("api_key")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            f"{path} must contain the Earth Data Hub key as a bare string "
            "or under an 'api_key' field."
        )
    return content.strip()


@contextlib.contextmanager
def edh_api_key_environment(api_key: str) -> Iterator[None]:
    """Expose the EDH key to atlite only while a cutout is being prepared."""
    previous = os.environ.get(EDH_API_KEY_ENV)
    os.environ[EDH_API_KEY_ENV] = api_key
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(EDH_API_KEY_ENV, None)
        else:
            os.environ[EDH_API_KEY_ENV] = previous


def resolve_era5_modules(cutout_config: dict) -> list[str]:
    """Return the ERA5 download modules of ``cutout.module``, in order of preference.

    ``era5-edh`` reads Earth Data Hub; ``era5`` uses the Copernicus CDS API. A single
    name allows only that source. In a list, each later name is a fallback.
    """
    module = cutout_config.get("module")
    modules = list(module) if isinstance(module, list) else [module]
    valid = all(name in SUPPORTED_ERA5_MODULES for name in modules)
    if not modules or not valid or len(set(modules)) != len(modules):
        raise ValueError(
            f"cutout.module must be one of {list(SUPPORTED_ERA5_MODULES)}, or a list of "
            f"them without repeats; got {module!r}"
        )
    return modules


def cutout_is_prepared(cutout: atlite.Cutout) -> bool:
    """Return whether every variable the cutout's modules provide is in the cutout.

    ``atlite.Cutout.prepared`` compares two pandas objects including their dtype, so with
    pandas 3 (str against object) it reports complete files as unprepared.
    """
    have, need = (
        {(*key, str(name)) for key, name in series.items()}
        for series in (cutout.prepared_features, cutout.available_features)
    )
    return have == need


def prepare_era5_cutout(
    cutout: atlite.Cutout,
    *,
    edh_credentials_path: str | Path = DEFAULT_EDH_CREDENTIALS_PATH,
    cds_retry: dict | None = None,
) -> None:
    """Prepare a cutout with the module stored in the cutout itself.

    An existing cutout file keeps the module it was created with, so a cutout
    started from CDS is completed from CDS even if the config now says EDH.

    Raises:
        RuntimeError: If ``era5-edh`` is selected but no EDH key is configured.
    """
    if cutout.prepared or cutout_is_prepared(cutout):
        return
    # atlite does not create the folder and fails on a new machine without it.
    Path(cutout.path).parent.mkdir(parents=True, exist_ok=True)
    module = str(cutout.module[0] if isinstance(cutout.module, list) else cutout.module)
    if module == EDH_MODULE:
        api_key = load_edh_api_key(edh_credentials_path)
        if api_key is None:
            raise RuntimeError(
                f"cutout.module is '{EDH_MODULE}' but no Earth Data Hub key was found in "
                f"${EDH_API_KEY_ENV} or {edh_credentials_path}. See credentials/README.md, "
                f"or set cutout.module to '{CDS_MODULE}' to use the CDS API."
            )
        with edh_api_key_environment(api_key):
            cutout.prepare(show_progress=False)
        return

    cds_retry = cds_retry or {}
    prepare_cutout_with_retry(
        cutout,
        max_attempts=int(cds_retry.get("max_attempts", DEFAULT_CDS_MAX_ATTEMPTS)),
        base_delay_seconds=float(
            cds_retry.get("base_delay_seconds", DEFAULT_CDS_BASE_DELAY_SECONDS)
        ),
        max_delay_seconds=float(cds_retry.get("max_delay_seconds", DEFAULT_CDS_MAX_DELAY_SECONDS)),
    )


def prepare_with_fallback(
    open_cutout: Callable[[str], atlite.Cutout], modules: list[str], **prepare_options
) -> atlite.Cutout:
    """Prepare a cutout from the first of ``modules`` that works and return it.

    Every fallback prints a warning. One file never mixes two sources: what a failed
    source has written is renamed ``<name>.<module>_partial_<time>.nc`` and kept. An existing
    file continues with its own source, and falls back only to the names after it.

    Args:
        open_cutout: Opens the cutout at its fixed path for a given module.
        modules: Module names in order of preference.
        prepare_options: Passed to ``prepare_era5_cutout``.
    """
    cutout = open_cutout(modules[0])
    while True:
        module = str(cutout.module[0] if isinstance(cutout.module, list) else cutout.module)
        utils.print_update(
            level=print_level_base + 1, message=f"{__name__}| ERA5 cutout source: {module}"
        )
        try:
            prepare_era5_cutout(cutout, **prepare_options)
            return cutout
        except MemoryError:
            raise  # another source would need the same memory
        except Exception as exc:
            later = modules[modules.index(module) + 1 :] if module in modules else []
            if not later:
                raise
            utils.print_warning(
                f"ERA5 source '{module}' failed ({type(exc).__name__}: {exc}). "
                f"Falling back to '{later[0]}'."
            )
        path = Path(cutout.path)
        if path.exists():
            cutout.data.close()
            kept = path.with_name(
                f"{path.stem}.{module}_partial_{time.strftime('%Y%m%dT%H%M%S')}.nc"
            )
            path.rename(kept)
            utils.print_warning(f"The unfinished '{module}' file is kept as {kept}.")
        cutout = open_cutout(later[0])


def is_transient_cds_error(exc: Exception) -> bool:
    """Return whether an exception represents a retryable CDS capacity limit."""
    message = str(exc).casefold()
    return any(marker in message for marker in _TRANSIENT_CDS_MARKERS)


def prepare_cutout_with_retry(
    cutout: atlite.Cutout,
    *,
    max_attempts: int = DEFAULT_CDS_MAX_ATTEMPTS,
    base_delay_seconds: float = DEFAULT_CDS_BASE_DELAY_SECONDS,
    max_delay_seconds: float = DEFAULT_CDS_MAX_DELAY_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Prepare an atlite cutout with bounded retries for CDS queue limits.

    Args:
        cutout: Atlite cutout to prepare.
        max_attempts: Total attempts, including the initial request.
        base_delay_seconds: Delay before the first retry.
        max_delay_seconds: Maximum delay between attempts.
        sleep: Delay function, injectable for deterministic tests.

    Raises:
        ValueError: If retry settings are invalid.
        Exception: The final CDS error, or any non-transient error immediately.
    """
    if max_attempts < 1:
        raise ValueError("CDS max_attempts must be at least 1")
    if base_delay_seconds < 0 or max_delay_seconds < 0:
        raise ValueError("CDS retry delays cannot be negative")

    for attempt in range(1, max_attempts + 1):
        try:
            # Atlite also schedules different features via Dask, independently
            # of its monthly concurrent_requests setting.
            with dask.config.set(scheduler="synchronous"):
                cutout.prepare(
                    monthly_requests=True,
                    concurrent_requests=False,
                    show_progress=False,
                )
            return
        except Exception as exc:
            if not is_transient_cds_error(exc) or attempt == max_attempts:
                raise

            delay = min(base_delay_seconds * (2 ** (attempt - 1)), max_delay_seconds)
            utils.print_warning(
                "CDS temporarily limited queued ERA5 requests. "
                f"Retrying in {delay:g} seconds "
                f"(attempt {attempt + 1}/{max_attempts})."
            )
            sleep(delay)


def check_cutout_time_axis(times, start: str, end: str, path: str | Path = "") -> None:
    """Raise if a cutout's hourly time axis does not span the expected UTC window.

    ``atlite.Cutout`` loads an existing file as-is and ignores the requested
    ``time`` slice, so a cached cutout built for another window (e.g. another
    time zone) would otherwise be reused silently.

    Parameters
    ----------
    times
        The cutout's time coordinate (naive UTC timestamps).
    start, end
        Expected first and last hour, naive UTC, as from
        ``AttributesParser.get_snapshot``.
    path
        Cutout file path, for the error message only.

    Raises
    ------
    ValueError
        If the first or last time stamp differs from ``start`` or ``end``.
    """
    index = pd.DatetimeIndex(times)
    expected_start, expected_end = pd.Timestamp(start), pd.Timestamp(end)
    if len(index) == 0:
        raise ValueError(f"Cutout {path} has an empty time axis.")
    if index[0] != expected_start or index[-1] != expected_end:
        raise ValueError(
            f"Cutout {path} spans {index[0]} to {index[-1]} (UTC), but the configured "
            f"region time zone requires {expected_start} to {expected_end}. The file "
            "was built for a different time window; move it aside and rerun to "
            "rebuild it."
        )


class ERA5Cutout(AttributesParser):
    """
    ERA5 climate data cutout processor for renewable energy resource assessment.

    This class handles the creation and management of ERA5 climate data cutouts
    using the atlite library. It processes climate data within specified regional
    boundaries and temporal ranges to support renewable energy potential analysis.
    ERA5 cutouts provide the foundational climate data for capacity factor
    calculations, resource assessment, and energy yield modeling.

    The class integrates with GADM boundaries to ensure that climate data cutouts
    align with administrative regions and provide appropriate spatial coverage
    for renewable energy assessment workflows.

    INHERITED METHODS FROM AttributesParser:
    ----------------------------------------
    - get_cutout_config() -> Dict[str, dict]: Get ERA5 cutout configuration parameters
    - Plus other configuration access methods

    INHERITED ATTRIBUTES FROM AttributesParser:
    -------------------------------------------
    - config_file_path: Path to configuration file
    - region_short_code: Region identifier code
    - resource_type: Resource type identifier
    - Plus other configuration attributes

    OWN METHODS DEFINED IN THIS CLASS:
    ----------------------------------
    - get_cutout_path(): Generate unique file path for cutout storage
    - get_era5_cutout(): Create and prepare ERA5 cutout with regional boundaries

    Parameters
    ----------
    config_file_path : str or Path
        Path to configuration file containing cutout parameters
    region_short_code : str
        Region identifier for boundary definition and file naming
    resource_type : str
        Resource type ('solar', 'wind', 'bess') - passed through to dependencies

    Attributes
    ----------
    gadmBoundary : GADMBoundaries
        GADM boundary processor for regional extent definition
    cutout_config : dict
        ERA5 cutout configuration parameters from config file
    start_year : str
        Starting year extracted from cutout temporal configuration
    end_year : str
        Ending year extracted from cutout temporal configuration
    cutout_path : Path
        File path for storing the ERA5 cutout data

    Methods
    -------
    get_cutout_path() -> Path
        Generate unique file path based on region and temporal extent
    get_era5_cutout() -> tuple[atlite.Cutout, gpd.GeoDataFrame]
        Create ERA5 cutout with climate data and return with regional boundaries

    Examples
    --------
    Create ERA5 cutout for British Columbia:

    >>> from RESource.era5_cutout import ERA5Cutout
    >>> era5_processor = ERA5Cutout(
    ...     config_file_path="config/config_BC.yaml",
    ...     region_short_code="BC",
    ...     resource_type="solar"
    ... )
    >>> cutout, boundaries = era5_processor.get_era5_cutout()
    >>> print(f"Cutout covers {cutout.coords['time'].size} time steps")

    Access cutout data:

    >>> # Climate data is stored as xarray Dataset
    >>> climate_data = cutout.data
    >>> print(f"Available variables: {list(climate_data.data_vars)}")
    >>>
    >>> # Data is stored on disk at cutout path
    >>> print(f"Data stored at: {era5_processor.cutout_path}")

    Configuration Requirements
    --------------------------
    The cutout configuration must include:

    ```yaml
    cutout:
      root: "data/cutouts"  # Storage directory
      module: "era5"        # Data source module
      dx: 0.25             # Longitude resolution (degrees)
      dy: 0.25             # Latitude resolution (degrees)
    ```

    Data Processing Workflow
    ------------------------
    1. **Configuration Loading**: Extract cutout parameters from config file
    2. **Boundary Definition**: Get regional boundaries from GADM processor
    3. **Path Generation**: Create unique file path for cutout storage
    4. **Cutout Creation**: Initialize atlite Cutout with spatial/temporal bounds
    5. **Data Preparation**: Download and prepare ERA5 climate data
    6. **Return Processing**: Provide cutout and boundary data for analysis

    Spatial Configuration
    ---------------------
    - **Boundary Source**: GADM administrative boundaries
    - **Spatial Buffer**: Automatic buffer (dx, dy) around region boundaries
    - **Resolution**: Configurable grid resolution (typically 0.25° for ERA5)
    - **Coordinate System**: WGS84 (EPSG:4326) for global compatibility

    Temporal Configuration
    ----------------------
    - **Date Range**: Flexible start/end date specification
    - **Time Resolution**: Hourly ERA5 data (standard)
    - **Year Handling**: Single year or multi-year cutout support
    - **File Naming**: Automatic naming based on region and temporal extent

    Data Management
    ---------------
    - **Storage**: Cutouts stored as NetCDF files on disk
    - **Memory Efficiency**: Data loaded as Dask arrays to minimize memory usage
    - **Caching**: Existing cutouts are reused if available
    - **File Organization**: Systematic naming for easy identification

    Climate Data Variables
    ----------------------
    ERA5 cutouts typically include:
    - Wind speed components (u, v) at multiple heights
    - Surface solar radiation (downward shortwave)
    - Temperature at 2m height
    - Surface pressure
    - Other meteorological variables as configured

    Performance Considerations
    --------------------------
    - Download time scales with spatial extent and temporal range
    - Large regions or long time periods require substantial storage
    - Network connectivity affects download performance
    - Concurrent requests are disabled to respect API limits
    - Monthly request chunking improves download reliability

    Integration Points
    ------------------
    - **Boundaries**: Integrates with GADMBoundaries for regional extent
    - **Capacity Calculation**: Provides climate data for capacity factor analysis
    - **Resource Assessment**: Supports wind and solar resource calculations
    - **Grid Cells**: Compatible with grid cell generation workflows

    Notes
    -----
    - Requires CDSAPI credentials for ERA5 data access
    - Data is downloaded from Copernicus Climate Data Store
    - Atlite library handles ERA5 data processing and conversion
    - Cutout preparation may take considerable time for large regions
    - Results are compatible with renewable energy analysis workflows
    - Memory usage is optimized through Dask array implementation

    Dependencies
    ------------
    - atlite: Climate data processing and cutout management
    - pathlib: File path operations
    - RES.AttributesParser: Parent class for configuration management
    - RES.boundaries.GADMBoundaries: Regional boundary processing
    - RES.utility: Utility functions for logging and updates

    Raises
    ------
    ConnectionError
        If ERA5 data download fails or API is unavailable
    ValueError
        If configuration parameters are invalid or missing
    FileNotFoundError
        If configuration files or directories don't exist

    See Also
    --------
    atlite.Cutout : Core cutout functionality
    RES.boundaries.GADMBoundaries : Regional boundary processing
    RES.CellCapacityProcessor : Downstream capacity calculation
    """

    def __post_init__(self):

        # Call the parent class __post_init__ to initialize inherited attributes
        super().__post_init__()

        self.required_args = {  # order doesn't matter
            "config_file_path": self.config_file_path,  # INHERITED ATTRIBUTE from AttributesParser
            "region_short_code": self.region_short_code,  # INHERITED ATTRIBUTE from AttributesParser
            "resource_type": self.resource_type,  # INHERITED ATTRIBUTE from AttributesParser
        }

        self.gadmBoundary = GADMBoundaries(**self.required_args)
        self.cutout_config: dict = (
            super().get_cutout_config()
        )  # INHERITED METHOD from AttributesParser

    def get_cutout_path(self, weather_year=None) -> Path:
        """
        ### takes:
        cutout configuration dictionary. Specifically the snapshot information.

        ### does:
        creates an unique name based on the region and start/end year
        for a cutout.

        ### returns:
        file path + unique name for the cutout described by selections in the
        cutout configuration.
        """
        weather_year = weather_year if weather_year is not None else self.weather_year
        # Get the base directory and region name
        base_dir = Path(self.cutout_config["root"])

        # Combine region and year(s) to form the file name
        file_name = f"{self.region_short_code}_{weather_year}.nc"

        # Join the base directory and file name to form the full path
        file_path: Path = base_dir / self.country_kwd / file_name

        return file_path

    def get_era5_cutout(self, weather_year=None) -> tuple[atlite.Cutout, any]:
        """
        This method creates a cutout based on data for ERA5.

        Args:
            bounding_box (dict): A dictionary containing the bounding box with 'min_x', 'max_x', 'min_y', 'max_y'.
            region_code (str, optional): Optional string representing the code of the region for which the cutout is created.

        Returns:
            the 'cutout' object from atlite.

        Raises:
            ValueError: If the bounding box is not valid.
            ConnectionError: If there is an issue connecting to the data source.

        Note:
            After execution, all downloaded data is stored at cutout.path. By default, it is not loaded into memory but into Dask arrays to keep memory consumption low. The data is accessible via cutout.data, which is an xarray.Dataset.
        """
        utils.print_update(
            level=print_level_base + 1, message=f"{__name__}|  Processing ERA5's cutout..."
        )

        weather_year = weather_year if weather_year is not None else self.weather_year
        self.cds_temporary_directory = utils.configure_repository_temp()
        utils.print_update(
            level=print_level_base + 1,
            message=(
                f"{__name__}| Using repository-backed CDS temporary storage: "
                f"{self.cds_temporary_directory}"
            ),
        )
        MBR, region_boundary = self.gadmBoundary.get_bounding_box()
        utils.print_update(
            level=print_level_base + 2, message=f"{__name__}| ✓ MBR and regional boundary created. "
        )

        # Extract parameters from the configuration file
        dx, dy = self.cutout_config["dx"], self.cutout_config["dy"]

        min_x, max_x, min_y, max_y = MBR.values()

        modules = resolve_era5_modules(self.cutout_config)
        snapshot = self.get_snapshot(year=weather_year)

        def open_cutout(module: str) -> atlite.Cutout:
            # An existing file at this path is loaded as-is (module and time slice
            # apply only to new cutouts), so its time axis is checked.
            cutout = atlite.Cutout(
                path=self.get_cutout_path(weather_year=weather_year),
                module=module,
                x=slice(min_x - dx, max_x + dx),  # Longitude
                y=slice(min_y - dy, max_y + dy),  # Latitude
                dx=dx,
                dy=dy,
                time=slice(*snapshot),
            )
            check_cutout_time_axis(cutout.coords["time"].values, *snapshot, path=cutout.path)
            return cutout

        self.cds_memory_cleanup = utils.release_process_memory()
        utils.print_update(
            level=print_level_base + 1,
            message=(
                f"{__name__}| Released process memory before ERA5 preparation "
                f"({self.cds_memory_cleanup['unreachable_objects_collected']} "
                "unreachable objects)."
            ),
        )
        cutout = prepare_with_fallback(
            open_cutout,
            modules,
            edh_credentials_path=self.cutout_config.get(
                "edh_credentials_path", DEFAULT_EDH_CREDENTIALS_PATH
            ),
            cds_retry=self.cutout_config.get("cds_retry", {}),
        )
        self.cutout_source = str(cutout.module)

        self.audit_cutout(year=weather_year)
        self.validate_cutout_nc(cutout.path)

        utils.print_info(
            info=""" Memory management remarks:
    * After execution, all downloaded data is stored at cutout.path. By default, it is not loaded into memory, but into dask arrays. This keeps the memory consumption extremely low.
    * The data is accessible in cutout.data, which is an xarray.Dataset. Querying the cutout gives us some basic information on which data is contained in it.
    * For more operations related to cutout, check the tool docs @ https://atlite.readthedocs.io/en/master/examples/create_cutout.html#
        """
        )

        utils.print_update(
            level=print_level_base + 1,
            message=f"{__name__}| ✓ Cutout and regional boundary processed. ",
        )
        return cutout, region_boundary

    def audit_cutout(self, year: int) -> pd.DataFrame:
        """
        Inspect if a cutout file already exists on disk for the specified year.
        Restores the instance's original snapshot state after probing.
        """
        _org_path = str(self.get_cutout_path(weather_year=year))
        _org_year = str(self.weather_year)
        path_template = _org_path.replace(_org_year, "{year}")

        rows = []
        p = Path(path_template.format(year=year))
        exists = p.exists()
        size_mb = round(p.stat().st_size / 1e6, 1) if exists else 0
        rows.append({"year": year, "path": str(p), "exists": exists, "size_MB": size_mb})

        return pd.DataFrame(rows)

    def validate_cutout_nc(self, nc_path: Path) -> dict:
        """Open a NetCDF cutout and return basic temporal coverage metadata."""
        import xarray as xr

        if not nc_path.exists():
            return None
        try:
            ds = xr.open_dataset(nc_path, engine="netcdf4")
            time_coord = ds.coords.get("time", ds.coords.get("valid_time", None))
            return {
                "n_timesteps": int(time_coord.size) if time_coord is not None else "N/A",
                "t_start": str(time_coord.values[0])[:19] if time_coord is not None else "N/A",
                "t_end": str(time_coord.values[-1])[:19] if time_coord is not None else "N/A",
                "variables": list(ds.data_vars),
                "size_MB": round(nc_path.stat().st_size / 1e6, 1),
            }
        except Exception as exc:
            return {"error": str(exc)}
