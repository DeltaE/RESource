from dataclasses import dataclass
from pathlib import Path

import atlite
import geopandas as gpd
import pandas as pd
import plotly.graph_objects as go
import xarray as xr

import RESource.windspeed as windspeed
from RESource import utility as utils
from RESource.AttributesParser import AttributesParser
from RESource.era5_cutout import ERA5Cutout
from RESource.gwa import GWACells
from RESource.hdf5_handler import DataHandler
from RESource.tech import OEDBTurbines

PRINT_LEVEL_BASE = 1


def system_losses(spec: dict, resource_type: str) -> float:
    """Return ``system_losses`` of a resource spec: the share of gross output lost (0 if unset).

    Raises:
        ValueError: not a number from 0 up to, but not including, 1 (17.8 % is 0.178).
    """
    value = spec.get("system_losses")
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value < 1:
        raise ValueError(
            f"technology.resource_specs.{resource_type}.system_losses must be a fraction "
            f"from 0 to below 1, got {value!r}"
        )
    return float(value)


@dataclass
class Timeseries(AttributesParser):
    """
    Climate data processor and capacity factor calculator for renewable energy resources.

    This class handles the extraction, processing, and analysis of meteorological time series
    data to generate capacity factor profiles for solar and wind resources. It integrates
    with the Atlite library for climate data processing and provides technology-specific
    capacity factor calculations based on configurable turbine and panel specifications.

    The class processes hourly weather data into capacity factors that represent the
    fraction of nameplate capacity that can be generated under specific meteorological
    conditions, accounting for technology performance curves and environmental constraints.

    Parameters
    ----------
    config_file_path : str or Path
        Path to configuration file containing resource and technology settings
    region_short_code : str
        Region identifier for spatial data coordination
    resource_type : {'solar', 'wind'}
        Type of renewable resource for capacity factor calculation

    Attributes
    ----------
    resource_disaggregation_config : dict
        Technology-specific configuration parameters from config file
    datahandler : DataHandler
        HDF5 interface for time series data storage and retrieval
    gwa_cells : GWACells
        Global Wind Atlas integration for wind resource bias correction
    sites_profile : xarray.DataArray
        Raw capacity factor time series for all grid cells
    _CF_ts_df_ : pandas.DataFrame
        Processed time series with cells as columns, time as index

    Methods
    -------
    get_timeseries(cells)
        Generate capacity factor time series for specified grid cells
    __process_PV_timeseries__(cells)
        Calculate solar PV capacity factors using irradiance and temperature
    __process_WIND_timeseries__(cells, turbine_database, turbine_id)
        Calculate wind capacity factors using wind speeds and power curves
    plot_timeseries_comparison(cells_sample, save_path=None)
        Generate comparative plots of capacity factor profiles
    get_annual_statistics(cells_timeseries)
        Calculate annual capacity factor statistics and metrics

    Examples
    --------
    Generate solar PV time series:

    >>> from RESource.timeseries import Timeseries
    >>> ts_processor = Timeseries(
    ...     config_file_path="config/config_BC.yaml",
    ...     region_short_code="BC",
    ...     resource_type="solar"
    ... )
    >>> cells = get_grid_cells()  # From previous workflow step
    >>> results = ts_processor.get_timeseries(cells)
    >>> cf_timeseries = results.timeseries_df

    Wind resource processing with turbine selection:

    >>> ts_processor = Timeseries(
    ...     config_file_path="config/config.yaml",
    ...     region_short_code="AB",
    ...     resource_type="wind"
    ... )
    >>> # Turbine parameters defined in configuration
    >>> results = ts_processor.get_timeseries(wind_cells)

    Time series analysis and visualization:

    >>> annual_stats = ts_processor.get_annual_statistics(cf_timeseries)
    >>> ts_processor.plot_timeseries_comparison(sample_cells, "output/plots/")

    Notes
    -----
    - Uses Atlite library for meteorological data processing
    - Solar calculations account for panel orientation, tilt, and temperature effects
    - Wind calculations use power curves from turbine databases (OEDB, manufacturer specs)
    - Time series generated at hourly resolution for full assessment years
    - Global Wind Atlas corrections applied for improved wind speed accuracy
    - Results cached in HDF5 format for efficient reuse and large dataset handling
    - Supports both fixed-tilt and tracking solar PV configurations
    - Wind power curves interpolated for continuous wind speed ranges

    Technology Integration
    ----------------------
    Solar PV:
        - Irradiance-based capacity factor calculation
        - Temperature derating effects
        - Configurable panel specifications (efficiency, temperature coefficients)
        - Support for fixed tilt and single-axis tracking

    Wind:
        - Power curve-based capacity factor calculation
        - Hub height wind speed extrapolation
        - Turbine database integration (OEDB standard)
        - Wake effects and array losses configurable

    Data Dependencies
    -----------------
    - ERA5 reanalysis data for meteorological variables
    - Global Wind Atlas for wind speed bias correction (wind only)
    - Technology databases for turbine and panel specifications
    """

    def __post_init__(self):
        super().__post_init__()

        self.required_args = {
            "config_file_path": self.config_file_path,
            "region_short_code": self.region_short_code,
            "resource_type": self.resource_type,
        }

        self.ERA5Cutout = ERA5Cutout(**self.required_args)
        # Fetch the disaggregation configuration based on the resource type
        self.resource_disaggregation_config = self.get_resource_disaggregation_config()

        # Initialize the local store
        self.datahandler = DataHandler(self.store)
        self.required_args = {  # order doesn't matter
            "config_file_path": self.config_file_path,
            "region_short_code": self.region_short_code,
            "resource_type": self.resource_type,
        }
        self.gwa_cells = GWACells(**self.required_args)
        self.region_name = self.get_region_name()

    def get_timeseries(self, cells: gpd.GeoDataFrame, weather_year: int | None = None) -> tuple:
        """
        Retrieves the capacity factor (CF) timeseries for the cells.

        Args:
            cells (gpd.GeoDataFrame): Cells with their coordinates, geometry, and unique cell ids.
            weather_year (int, optional): Year of weather data to use for timeseries generation.
            force_update (bool): If True, forces the update of the CF timeseries data.
        Returns:
            tuple: A namedtuple containing the cells with their timeseries data.
        Jobs:
            - Extract timeseries information for the Cells' e.g. static CF (yearly mean) and timeseries (hourly).
            - The timeseries data is generated using the atlite library's cutout methods for solar and wind resources.
            - The method processes the timeseries data for the specified resource type (solar or wind) and stores it in a pandas DataFrame.
        Notes
            Plug-in multiple sources to fit timeseries data e.g. [NSRDB, NREL](https://nsrdb.nrel.gov/data-sets/how-to-access-data)
        """
        weather_year = weather_year if weather_year is not None else self.weather_year

        if self.resource_type == "solar":
            # Step 1: Set-up Technology parameters and extract the synthetic timeseries data for all sites
            self.sites_profile: xr.DataArray = self.__process_PV_timeseries__(
                cells, weather_year=weather_year
            )

        elif self.resource_type == "wind":
            # Step 1: Set-up Technology parameters and extract the synthetic timeseries data for all sites
            self.sites_profile: xr.DataArray = self.__process_WIND_timeseries__(
                cells, "OEDB", 2, weather_year=weather_year
            )

        # Here, 'sites_profile_profile' is a 2D array i.e. cell(Region_xcoord_ycoord) and timestamps.
        # For xarray.DataArray.to_pandas we use DataArray.to_pandas() thus, 2D -> pandas.DataFrame

        # Step 2: Convert the xarray:DataArray to pandas dataframe for easier navigation to site profile via site index (id).

        # >>>>> Using "to_dataframe()" and then ".unstack()" methods instead for incorporating future scopes
        # - self.pv_sites_profile.to_pandas() # We convert the Xarray to pandas df for easier access to data by using cell_indices.
        # - The array index order is (time, cell) hence in pandas 'time' will be default index and 'cell' default header.

        self._CF_ts_df_org: pd.DataFrame = self.sites_profile.to_dataframe().unstack(
            "cell"
        )  # Multi-index dataframe with Y_L1 index (array name i.e. "solar" or "wind")
        self._CF_ts_df_ = self._CF_ts_df_org.loc[
            :, self.resource_type
        ]  # Multi-index dataframe with Y_L1 index (array name i.e. "solar" or "wind")

        # We already rename the Xarray to 'self.resource_type' i.e solar/wind at the end of "__process_PV_timeseries__()" method. Hence now the Xarray could be transformed to wide-format DataFrame.
        # - using the to_dataframe() method in xarray.DataArray, the behavior is different from to_pandas().
        # - The array index order is (time, cell) hence in pandas 'time' will be default index and 'cell' default header. But now it will have an additional "Y" index "PV" adopted from xarray name.
        # - WIND profile will be stored under same index to generate a synthetic hybrid availability (correlational) profile.

        # here, "_CF_ts_df_" will provide same data formate alike .to_pandas() method, just have to use "_CF_ts_df_.PV"  ("solar" or "wind" is the xarray name)

        # Every hour is scaled, so the profiles, their means and the LCOE stay consistent.
        losses = system_losses(self.resource_disaggregation_config, self.resource_type)
        if losses:
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message=f"{__name__}| Reducing {self.resource_type} output by {losses:.1%} system losses",
            )
            self._CF_ts_df_ = self._CF_ts_df_ * (1 - losses)

        # Step 3: Convert the timeseries data to the appropriate region timezone
        self.CF_ts_df = self.__fix_timezone__(self._CF_ts_df_).tz_localize(None)

        # - We localize the datetime-stamp (i.e. removing the timezone information) to sync the requirements for downstream models.
        # - The naive timestamps (without timezone info) found better harmonized with the other data sources.
        # - This step needs to be tailored by the user to harmonize the timeseries with other operational data.

        # Step 4: Calculate the mean capacity factor (CF) for each cell and store it in 'CF_mean'
        utils.print_update(
            level=PRINT_LEVEL_BASE + 1,
            message=f"{__name__}| Calculating CF mean from the {len(self.CF_ts_df)} data points for each Cell ...",
        )
        utils.print_update(
            level=PRINT_LEVEL_BASE + 2, message=f"{__name__}| Total Grid Cells: {len(cells)}"
        )
        utils.print_update(
            level=PRINT_LEVEL_BASE + 2,
            message=f"{__name__}| Timeseries Generated for: {len(self.CF_ts_df.columns)}",
        )
        utils.print_update(
            level=PRINT_LEVEL_BASE + 2,
            message=f"{__name__}| Matched Sites: {self.CF_ts_df[cells.index].shape}",
        )

        cells[f"{self.resource_type}_CF_mean"] = self.CF_ts_df.mean(
            axis=0
        )  # Mean of all rows (Hours)

        # Step 6: Define a namedtuple to store both the grid cells and the filtered timeseries
        # site_data = namedtuple('site_data', ['cells', 'timeseries'])
        # self.data : tuple= site_data(cells, self.CF_ts_df)

        # Step 5: Save the grid cells and timeseries to the local HDF5 store
        self.datahandler.to_store(
            cells, "cells"
        )  # We don't want 'force-update' here, just need to append 'CF_mean' data to cells.
        self.datahandler.to_store(
            self.CF_ts_df, f"timeseries/{self.resource_type}"
        )  # Hierarchical data of resources under key 'timeseries'

        return cells, self.CF_ts_df

    def __process_PV_timeseries__(self, cells: gpd.GeoDataFrame, weather_year: int | None = None):
        """
        A wrapper that leverage Atlite's _cutout.pv_ method to convert downward-shortwave, upward-shortwave radiation flux and ambient temperature into a pv generation time-series.
        """

        # Step 1.1: Get the Atlite's Cutout Object loaded
        self.cutout, self.region_boundary = self.ERA5Cutout.get_era5_cutout(
            weather_year=weather_year
        )

        # Step 1.2: Get the region Grid Cells from Store. Ideally these cells should have same resolution as the Cutout (the indices are prepared from x,y coords and Region names)
        # Initialize the local store for updated data
        self.datahandler = DataHandler(self.store)
        # self.region_grid_cells_store=self.datahandler.from_store('cells')

        utils.print_update(
            level=PRINT_LEVEL_BASE + 1, message=f"{__name__}| Loading technology attributes..."
        )
        # Step 1.3: Set arguments for the atlite cutout's pv method
        pv_args = {
            "panel": self.resource_disaggregation_config["atlite_panel"],
            "orientation": "latitude_optimal",
            "clearsky_model": None,  # ambient air temperature and relative humidity data not available
            "tracking": self.resource_disaggregation_config["tracking"],
            "matrix": None,
            # (N x S - xr.DataArray or sp.sparse.csr_matrix or None) – If given, it is used to aggregate the grid cells to buses.
            # N is the number of buses, S the number of spatial coordinates, in the order of cutout.grid
            "layout": None,
            # (X x Y - xr.DataArray) – The capacity to be build in each of the grid_cells.
            "shapes": cells.geometry,
            #  (list or pd.Series of shapely.geometry.Polygon) – If given, matrix is constructed as indicator-matrix of the polygons,
            # its index determines the bus index on the time-series.
            # 'capacity_factor_timeseries':True, # If True, the capacity factor time series of the chosen resource for each grid cell is computed.
            # 'return_capacity': False, # Additionally returns the installed capacity at each bus corresponding to layout (defaults to False).
            # 'capacity_factor':True, # If True, the static capacity factor of the chosen resource for each grid cell is computed.
            "index": cells.index,
            "per_unit": True,  # Returns the time-series in per-unit units, instead of in MW (defaults to False).
            "show_progress": False,  # Progress bar
        }

        # Step 1.4: Generate PV timeseries profile using the atlite's cutout
        utils.print_update(
            level=PRINT_LEVEL_BASE + 1,
            message=f"{__name__}| ⏳Processing timeseries from ERA5 cutout, may take a while...",
        )
        self.pv_profile: xr.DataArray = self.cutout.pv(**pv_args).rename(self.resource_type)

        return self.pv_profile

    def get_gwa_geogson_data(self, gwa_geojson_file_path: str | Path = None):
        """
        Loads Global Wind Atlas (GWA) GeoJSON data from the specified file path.
        If no file path is provided, a default path to 'data/downloaded_data/GWA/canada.geojson'
        is used. If the file does not exist at the specified or default location, a message
        is printed to inform the user to download the required GIS map data.
        Args:
            gwa_geojson_file_path (str | Path, optional): The file path to the GWA GeoJSON file.
                Defaults to None, which uses the predefined default path ('data/downloaded_data/GWA/canada.geojson').
        Attributes:
            gwa_geojson_data (list): The loaded GeoJSON data from the specified file.
        Raises:
            FileNotFoundError: If the specified or default GeoJSON file does not exist.
        Notes:
            - The Global Wind Atlas GIS map data can be downloaded from:
                https://globalwindatlas.info/en/download/maps-country-and-region
        """
        if not gwa_geojson_file_path:
            gwa_geojson_file_path = Path("data/downloaded_data/GWA/canada.geojson")
        else:
            gwa_geojson_file_path = Path(gwa_geojson_file_path)

        if not gwa_geojson_file_path.exists():
            utils.print_update(
                level=2,
                message=f"Global Wind Atlas Regional GIS data file not found at: {gwa_geojson_file_path}",
            )
            utils.print_update(
                level=3,
                message="Please download the Global Wind Atlas GIS map data for your region from: https://globalwindatlas.info/en/download/maps-country-and-region",
            )
        else:
            self.gwa_geojson_data: list = utils.load_geojson_file(gwa_geojson_file_path)

        return self.gwa_geojson_data

    def get_windatlas_data(self, gwa_windspeed_raster_path: str | Path = None):
        """
        Retrieves wind atlas data from a specified raster file or a default path.

        If a raster file path is not provided, a default path is used. If the file
        does not exist at the default path, it prepares the necessary data. The
        method then loads and returns the wind speed data from the raster file.

        Args:
            gwa_windspeed_raster_path (str | Path, optional): The file path to the
                wind speed raster file. Defaults to None.

        Returns:
            numpy.ndarray: The loaded wind speed data from the raster file.
        """
        if not gwa_windspeed_raster_path:
            self.gwa_windspeed_raster_path = self.gwa_cells.get_regional_raster_path(
                "windspeed_gwa"
            )
            if not self.gwa_windspeed_raster_path.exists():
                self.gwa_cells.prepare_GWA_data()
        else:
            self.gwa_windspeed_raster_path = Path(gwa_windspeed_raster_path)

        self.gwa_windspeed_data = utils.load_raster_file(self.gwa_windspeed_raster_path)
        return self.gwa_windspeed_data

    def get_windspeed_rescaling_data(self) -> tuple:
        """
        Retrieves wind speed rescaling data, including wind atlas data and
        geographical wind data in GeoJSON format.
        Returns:
            tuple: A tuple containing:
                - wind_atlas (type depends on `get_windatlas_data` method): The wind atlas data.
                - wind_geojson (type depends on `get_gwa_geogson_data` method): The gis wind data in GeoJSON format.
        """

        self.wind_atlas = self.get_windatlas_data()
        self.wind_geojson = self.get_gwa_geogson_data()

        return self.wind_atlas, self.wind_geojson

    def get_era5_reference_mean(self) -> xr.DataArray | None:
        """ERA5 multi-year mean 100 m wind speed for a fixed GWA factor, or None.

        Set ``weather.GWA.era5_reference_years: [first, last]`` to scale every weather
        year by the same per-cell factor ``GWA / ERA5 mean over those years``. The annual
        cutouts must already exist; none are downloaded here. Without the key each year is
        scaled to the GWA mean on its own, which removes year-to-year variability.
        """
        years = self.get_gwa_config().get("era5_reference_years")
        if not years:
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message=f"{__name__}| weather.GWA.era5_reference_years not set: each weather year is "
                "scaled to the GWA mean on its own (no year-to-year variability).",
            )
            return None
        first, last = int(years[0]), int(years[-1])
        if first > last:
            raise ValueError(f"era5_reference_years must be [first, last]; got {years}")
        paths = [self.ERA5Cutout.get_cutout_path(weather_year=y) for y in range(first, last + 1)]
        utils.print_update(
            level=PRINT_LEVEL_BASE + 1,
            message=f"{__name__}| ERA5 reference mean wind {first}-{last} ({len(paths)} cutouts)",
        )
        return windspeed.era5_reference_mean(paths)

    def __process_WIND_timeseries__(
        self,
        cells: gpd.GeoDataFrame,
        turbine_model_source: str = "OEDB",
        model: int = 2,
        weather_year: int | None = None,
    ):
        """
        - A wrapper that leverage Atlite's _cutout.wind_ method to convert wind speed to wind generation CF timeseries.
        - Extrapolates 10m wind speed with monthly surface roughness to hub height and evaluates the power curve.
        """

        # Step 1.1: Get the Atlite's Cutout Object loaded
        utils.print_update(level=PRINT_LEVEL_BASE, message=">> Loading ERA5 Cutout")

        # self.gwa_cells=GWACells(region_short_code=self.region_short_code,
        #                         resource_type=self.resource_type)

        weather_year = weather_year if weather_year is not None else self.weather_year
        self.cutout, self.region_boundary = self.ERA5Cutout.get_era5_cutout(
            weather_year=weather_year
        )
        utils.print_update(
            level=PRINT_LEVEL_BASE, message=f">> {len(cells)} Grid Cells from Store Cutout"
        )

        """ preferably for project points applications
        self.wind_atlas,self.wind_geojson=self.get_windspeed_rescaling_data()
        self.region_grid_cells['GWA_wind_speed'] = windspeed.get_wind_coords(assets=self.region_grid_cells,
                                                                               wind_atlas=self.wind_atlas,
                                                                               wind_geojson=self.wind_geojson)

        """
        utils.print_update(
            level=PRINT_LEVEL_BASE + 1,
            message=f"{__name__}| Rescaling ERA5 windspeed with GWA windspeed",
        )

        reference_mean = self.get_era5_reference_mean()
        # Step 1.2: Get the region Grid Cells from Store. Ideally these cells should have same resolution as the Cutout (the indices are prepared from x,y coords and Region names)

        self.wind_turbine_config = self.get_turbines_config()
        utils.print_update(
            level=PRINT_LEVEL_BASE + 1, message=f"{__name__}| Loading technology attributes..."
        )

        if turbine_model_source == "atlite":
            atlite_turbine_model: str = self.wind_turbine_config[turbine_model_source][model][
                "name"
            ]  # The default is set in Attributes parser's .get_turbine_config() method.
            hub_height_turbine = atlite.resource.get_windturbineconfig(atlite_turbine_model)[
                "hub_height"
            ]

            self.turbine_config: dict = atlite.resource.get_windturbineconfig(
                atlite_turbine_model, {"hub_height": 100}
            )
            utils.print_update(
                level=PRINT_LEVEL_BASE + 2,
                message=f"{__name__}| Selected Wind Turbine  Model : {atlite_turbine_model} @ {hub_height_turbine}m Hub Height",
            )

        elif turbine_model_source == "OEDB":
            self.OEDB_config: dict = self.wind_turbine_config[turbine_model_source]
            self.OEDB_turbines = OEDBTurbines(self.OEDB_config)
            self.OEDB_turbine_config = self.OEDB_turbines.fetch_turbine_config(model)
            if self.OEDB_turbine_config is None:
                raise RuntimeError(
                    f"{__name__}| Could not obtain OEDB turbine config for model '{model}' "
                    "(no local cache and the live OEDB fetch failed — see the "
                    "'!! Failed to fetch OEDB data' message above for the underlying cause)."
                )
            self.turbine_config = self.OEDB_turbine_config

        # Step 1.4: Set arguments for the atlite cutout's wind method
        wind_args = {
            # .wind() method params
            "turbine": self.turbine_config,
            # 'smooth': False,
            # If True smooth power curve with a gaussian kernel as determined for the Danish wind fleet to Delta_v = 1.27 and sigma = 2.29.
            # A dict allows to tune these values.
            "add_cutout_windspeed": True,
            # If True and in case the power curve does not end with a zero, will add zero power output at the highest wind speed in the power curve.
            # If False, a warning will be raised if the power curve does not have a cut-out wind speed. The default is False.
            # '.convert_and_aggregate()' method parameters
            "matrix": None,
            # (N x S - xr.DataArray or sp.sparse.csr_matrix or None) – If given, it is used to aggregate the grid cells to buses.
            # N is the number of buses, S the number of spatial coordinates, in the order of cutout.grid
            "layout": None,
            # (X x Y - xr.DataArray) – The capacity to be build in each of the grid_cells.
            "shapes": cells.geometry,
            #  (list or pd.Series of shapely.geometry.Polygon) – If given, matrix is constructed as indicator-matrix of the polygons,
            # If index' param is not set, shapes' index determines the bus index on the time-series.
            # 'capacity_factor_timeseries':True, # If True, the capacity factor time series of the chosen resource for each grid cell is computed.
            # 'return_capacity': False, # Additionally returns the installed capacity at each bus corresponding to layout (defaults to False).
            # 'capacity_factor':True, # If True, the static capacity factor of the chosen resource for each grid cell is computed.
            "index": cells.index,
            # Index of Buses. We use grid cell indices here.
            "per_unit": True,  # Returns the time-series in per-unit units, instead of in MW (defaults to False).
            "show_progress": False,  # Progress bar
        }

        # Step 1.4: Generate PV timeseries profile using the atlite's cutout
        utils.print_update(
            level=PRINT_LEVEL_BASE + 1,
            message=f"{__name__}| ⏳Processing timeseries from ERA5 cutout, may take a while...",
        )
        # Cells of different regions can share an ERA5 pixel; each pass holds at most one
        # cell per pixel so every cell keeps its own GWA factor (windspeed.cell_passes).
        passes = windspeed.cell_passes(cells)
        profiles = []
        for pass_no in sorted(passes.unique()):
            sel = cells[passes == pass_no]
            scaled = windspeed.rescale_cutout_windspeed(self.cutout, sel, reference_mean)
            profiles.append(
                scaled.wind(**{**wind_args, "shapes": sel.geometry, "index": sel.index})
            )
        dim = next(d for d in profiles[0].dims if d != "time")
        self.wind_profile: xr.DataArray = (
            xr.concat(profiles, dim=dim).sel({dim: list(cells.index)}).rename(self.resource_type)
        )

        return self.wind_profile

    def __fix_timezone__(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        This function converts the timeseries index with timezone information imputed conversion.<br>
        <b> Recommended timeseries index conversion method</b> in contrast to naive timestamp index reset method.
        """
        utils.print_update(
            level=PRINT_LEVEL_BASE + 1,
            message=f"{__name__}| Harmonizing timezone for {self.region_name} with {self.region_timezone}",
        )
        # Localize to UTC (assuming your times are currently in UTC)
        df_index_utc = data.tz_localize("UTC")

        # Convert to defined timezone (in Pandas time zones)
        df_index_converted = df_index_utc.tz_convert(self.region_timezone)

        df_index_converted.tz_localize(None)  # without timezone conversion metadata

        return df_index_converted

    def get_cluster_timeseries(
        self,
        all_clusters: pd.DataFrame,
        cells_timeseries: pd.DataFrame,
        dissolved_indices: pd.DataFrame,
        sub_national_unit_tag: str,
    ):

        # Initialize an empty list to store the results
        results = []

        # Iterate through each cluster
        for cluster, row in all_clusters.iterrows():
            # Extract the cluster's region and cluster number
            region = row[sub_national_unit_tag]
            cluster_no = row["Cluster_No"]  # Dynamically fetch the cluster number from the row

            # Get the cell indices for the cluster based on the region and cluster number
            cluster_cell_indices = dissolved_indices.loc[region][cluster_no]

            existing_cols = [col for col in cluster_cell_indices if col in cells_timeseries.columns]
            if not existing_cols:
                print(f"Warning: No valid timeseries columns found for cluster {cluster}")
                continue
            cluster_ts = cells_timeseries[existing_cols].mean(axis=1)

            # Store the mean as a DataFrame with the cluster name as the column name
            results.append(pd.DataFrame(cluster_ts, columns=[cluster]))

        if results:
            self.cluster_df = pd.concat(results, axis=1)
        else:
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message=f"{__name__}| ⚠️ No valid clusters to process for cluster {cluster}.",
            )
            self.cluster_df = pd.DataFrame()

        self.datahandler.to_store(
            self.cluster_df, f"timeseries/clusters/{self.resource_type}", force_update=True
        )  # Hierarchical data of resources under kley 'timeseries'

        # Display the final DataFrame
        return self.cluster_df


@staticmethod
def get_timeseries_for_project_points(
    resources_store: Path, projects: gpd.GeoDataFrame, save_to: str | Path, show: bool = True
):
    """
    Extracts time series data for solar and wind resources for given projects.

    Parameters:
    ----------
    resources_store : Path
        Path to the directory containing the resources store (HDF5 format) that includes
        the data for 'cells', 'timeseries/solar', and 'timeseries/wind'.

    projects : gpd.GeoDataFrame
        A GeoDataFrame containing the project points with the following structure:

        - CRS: Must be in 'EPSG:4326' (WGS84), i.e., latitude and longitude coordinates.
        - Columns:
          - 'geometry': Point geometries representing project locations.
          - 'resource_type': A column specifying the type of resource for each project,
            expected values are 'solar' or 'wind'.
          - Other project-specific columns may be present but are not directly used in this function.

    save_to : str | Path
        Directory path where the output CSVs and HTML plots will be saved.

    show : bool, optional, default=True
        Whether to display the plots interactively using Plotly.

    Returns:
    -------
    None
        The function outputs two CSV files and two interactive HTML plots:
        - 'projects_solar_ts.csv': Time series for solar projects.
        - 'projects_wind_ts.csv': Time series for wind projects.
        - 'projects_solar_ts.html': Interactive plot for solar projects.
        - 'projects_wind_ts.html': Interactive plot for wind projects.
    """

    # Initialize DataHandler for loading data
    datahandler = DataHandler(resources_store)
    save_to = Path(save_to)
    save_to.mkdir(parents=True, exist_ok=True)

    # Ensure the CRS of the projects GeoDataFrame is 'EPSG:4326'
    projects.crs = "EPSG:4326"

    # Load data from resources store

    tss = datahandler.from_store("timeseries/solar")
    tsw = datahandler.from_store("timeseries/wind")

    # Perform a spatial join to assign the polygon index to the points
    if "ERA5_cell" not in projects.columns:
        cells = datahandler.from_store("cells")
        _joined_gdf_ = gpd.sjoin(projects, cells, how="left", op="intersects")
        projects["ERA5_cell"] = _joined_gdf_.index_right

    projects.index = projects["ERA5_cell"]
    projects.drop(columns=["ERA5_cell"], inplace=True)

    # Filter projects based on resource type
    solar_projects = projects[projects["resource_type"] == "solar"]
    wind_projects = projects[projects["resource_type"] == "wind"]

    # Extract time series data for solar and wind projects
    solar_ts = tss[solar_projects.index]
    solar_ts_save_to = save_to / "projects_solar_ts.csv"

    wind_ts = tsw[wind_projects.index]
    wind_ts_save_to = save_to / "projects_wind_ts.csv"

    # Save the time series data as CSV files
    solar_ts.to_csv(solar_ts_save_to)
    utils.print_update(
        level=PRINT_LEVEL_BASE + 1,
        message=f"{__name__}| Saved solar time series data to {solar_ts_save_to}",
    )

    wind_ts.to_csv(wind_ts_save_to)
    utils.print_update(
        level=PRINT_LEVEL_BASE + 1,
        message=f"{__name__}| Saved wind time series data to {wind_ts_save_to}",
    )

    # Plotting the time series for Solar Projects
    fig_s = go.Figure()
    for col in solar_ts.columns:
        fig_s.add_trace(go.Scatter(x=solar_ts.index, y=solar_ts[col], mode="lines", name=col))

    fig_s.update_layout(
        title="Time Series for Solar Projects",
        xaxis_title="Date",
        yaxis_title="Value",
        legend_title="Sites",
    )
    fig_s.write_html(save_to / "projects_solar_ts.html")
    utils.print_update(
        level=PRINT_LEVEL_BASE + 1,
        message=f"{__name__}| Saved solar time series data to {save_to / 'projects_solar_ts.html'}",
    )

    # Plotting the time series for Wind Projects
    fig_w = go.Figure()
    for col in wind_ts.columns:
        fig_w.add_trace(go.Scatter(x=wind_ts.index, y=wind_ts[col], mode="lines", name=col))

    fig_w.update_layout(
        title="Time Series for Wind Projects",
        xaxis_title="Date",
        yaxis_title="Value",
        legend_title="Sites",
    )
    fig_w.write_html(save_to / "projects_wind_ts.html")
    utils.print_update(
        level=PRINT_LEVEL_BASE + 1,
        message=f"{__name__}| Saved wind time series data to {save_to / 'projects_wind_ts.html'}",
    )

    if show:
        fig_s.show()
        fig_w.show()
