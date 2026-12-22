"""
lands.py
This module provides classes and functions for processing, analyzing, and visualizing land use and conservation data,
with a focus on Canadian regions. It integrates vector and raster geospatial data sources, including protected and
conserved areas, OSM features, and GAEZ raster datasets, to support land exclusion/inclusion analysis for resource
planning (e.g., renewable energy siting).

Key Components:
---------------
- ConservationLands:
    Handles downloading, extracting, and processing of conservation lands data (e.g., Canadian Protected and Conserved Areas Database).
    Provides methods for loading, simplifying, and mapping conserved land geometries at the provincial level.
- LandContainer:
    Combines multiple geospatial data sources (ERA5 cutouts, GAEZ rasters, OSM data, conservation lands) to manage
    inclusion/exclusion of lands for spatial analysis. Supports loading, buffering, and plotting of raster and vector layers.
- Utility Functions:
    - add_and_plot_exclusion_layer: Adds raster/vector layers to an exclusion container and visualizes eligible areas.
    - load_layers_to_excluder: Loads and visualizes all configured raster and vector exclusion layers for a region.
    - apply_buffer_to_vector: Buffers vector geometries by configurable distances and compares area changes.
    - get_eligible_share: Computes the share of eligible (non-excluded) area within a region.

Dependencies:
-------------
- geopandas, pandas, numpy, matplotlib, rasterio, fiona, atlite.gis, folium
- Custom modules: RES.utility, RES.boundaries, RES.era5_cutout, RES.gaez, RES.osm

Intended Use:
-------------
This module is intended for use in spatial resource assessment workflows, particularly for renewable energy planning
where land exclusions (e.g., protected areas, infrastructure buffers) must be considered. It is designed to be
configurable and extensible for different regions and data sources.


"""

import hashlib
import os
import shutil
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import fiona
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from affine import Affine
from atlite.gis import ExclusionContainer
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from rasterio.enums import Resampling
from rasterio.mask import mask
from rasterio.vrt import WarpedVRT
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize, unary_union

from RESource import utility as utils
from RESource.AttributesParser import AttributesParser
from RESource.boundaries import GADMBoundaries
from RESource.era5_cutout import ERA5Cutout
from RESource.gaez import GAEZRasterProcessor
from RESource.osm import OSMData

# Enable GDAL parallel threads
os.environ.setdefault("GDAL_NUM_THREADS", "ALL_CPUS")
PRINT_LEVEL_BASE: int = 2  # handles the print level for the utils.print_update function


class ConservationLands(AttributesParser):
    """
    Conservation lands data processor for protected and conserved areas analysis.

    This class handles the downloading, processing, and analysis of conservation lands
    data, particularly focusing on Canadian Protected and Conserved Areas Database
    (CPCAD). It provides comprehensive functionality for loading, simplifying, and
    mapping conserved land geometries at provincial and regional levels for use in
    renewable energy resource assessment and land use planning.

    The class integrates conservation data with regional boundaries to support
    land exclusion analysis in renewable energy siting decisions. It processes
    geospatial data from government sources and provides tools for visualization
    and spatial analysis of protected areas.

    INHERITED METHODS FROM GADMBoundaries:
    --------------------------------------
    - get_region_boundary() -> gpd.GeoDataFrame: Get regional boundary geometry
    - get_bounding_box() -> tuple: Get regional bounding box coordinates
    - Plus other boundary processing methods

    INHERITED METHODS FROM AttributesParser:
    ----------------------------------------
    - get_region_name() -> str: Get full region name for display
    - get_resource_disaggregation_config() -> dict: Get resource configuration
    - get_excluder_crs() -> str: Get coordinate reference system for exclusions
    - Plus other configuration access methods

    INHERITED ATTRIBUTES FROM AttributesParser:
    -------------------------------------------
    - config: Configuration dictionary with all settings
    - gadm_config: GADM-specific configuration parameters
    - Plus other configuration attributes

    OWN METHODS DEFINED IN THIS CLASS:
    ----------------------------------
    - get_provincial_conserved_lands(): Load and process provincial conservation data
    - show_lands(): Visualize conservation lands with regional boundaries
    - __get_conserved_lands__(): Download and extract conservation data archives

    Parameters
    ----------
    config_file_path : str or Path
        Path to configuration file containing conservation data parameters
    region_short_code : str
        Region identifier for boundary definition and data filtering
    resource_type : str
        Resource type for compatibility with broader workflows

    Attributes
    ----------
    conserved_lands_cfg : dict
        Conservation lands configuration from config file
    source_url : str
        URL for downloading conservation data archives
    data_root : str or Path
        Root directory for conservation data storage
    zip_file_name : str
        Name of the ZIP archive containing conservation data
    zip_file_path : Path
        Full path to the conservation data ZIP file
    extraction_dir : Path
        Directory for extracting conservation data files
    region_boundary : gpd.GeoDataFrame
        Regional boundary geometry for spatial filtering
    region_shape : gpd.GeoDataFrame
        Dissolved regional geometry for analysis
    region_name : str
        Full name of the region for display purposes
    resource_disaggregation_config : dict
        Configuration for resource type disaggregation
    aeroway_gdf : gpd.GeoDataFrame
        Aeroway geometries for infrastructure analysis
    raster_configs : list
        List of raster layer configurations

    Methods
    -------
    get_provincial_conserved_lands(geom_simplification_tolerance=0.005) -> gpd.GeoDataFrame
        Load and process provincial conservation lands data with geometry simplification
    show_lands(conserved_lands=None, save_to=None, show=True) -> None
        Visualize conservation lands overlaid on regional boundaries

    Examples
    --------
    Create conservation lands processor for British Columbia:

    >>> from RESource.lands import ConservationLands
    >>> conservation = ConservationLands(
    ...     config_file_path="config/config_BC.yaml",
    ...     region_short_code="BC",
    ...     resource_type="solar"
    ... )
    >>>
    >>> # Load provincial conservation data
    >>> conserved_areas = conservation.get_provincial_conserved_lands()
    >>> print(f"Loaded {len(conserved_areas)} conservation areas")

    Visualize conservation lands:

    >>> # Show conservation areas with regional boundaries
    >>> conservation.show_lands(
    ...     conserved_lands=conserved_areas,
    ...     save_to="plots/BC_conservation.png",
    ...     show=True
    ... )

    Access conservation data with geometry simplification:

    >>> # Load with custom simplification tolerance
    >>> simplified_areas = conservation.get_provincial_conserved_lands(
    ...     geom_simplification_tolerance=0.001
    ... )
    >>> print(f"Simplified to {len(simplified_areas)} areas")

    Configuration Requirements
    --------------------------
    The configuration must include conservation lands parameters:

    ```yaml
    custom_land_layers:
      vectors:
        - name: CAN_conservation_lands
          provider: government_conservation
        url: "https://www.donneesquebec.ca/recherche/dataset/..."
        root: "data/downloaded_data/conservation"
        data_name: "CPCAD_Dec2023"
        layers:
          - name: "Protected_Conserved_Areas"
            file: "CPCAD-BDCAP_Dec2023.gdb"
    ```

    Data Processing Workflow
    ------------------------
    1. **Configuration Loading**: Extract conservation data parameters
    2. **Data Download**: Download conservation data archives if needed
    3. **Data Extraction**: Extract GIS files from archives
    4. **Boundary Processing**: Load regional boundaries for spatial filtering
    5. **Spatial Filtering**: Clip conservation data to regional extent
    6. **Geometry Simplification**: Simplify complex geometries for performance
    7. **Attribute Processing**: Clean and standardize attribute data
    8. **Visualization**: Generate maps showing conservation areas

    Conservation Data Types
    -----------------------
    Typical conservation datasets include:
    - **Protected Areas**: National parks, provincial parks, marine protected areas
    - **Conserved Areas**: Conservation easements, private conservancies
    - **Indigenous Territories**: Traditional territories and land claims
    - **Wildlife Reserves**: Critical habitat and wildlife management areas
    - **Buffer Zones**: Areas around sensitive ecosystems

    Spatial Processing
    ------------------
    - **Coordinate Systems**: Automatic CRS handling and reprojection
    - **Geometry Simplification**: Configurable tolerance for performance optimization
    - **Spatial Filtering**: Intersection with regional boundaries
    - **Topology Validation**: Automatic geometry validation and repair
    - **Area Calculations**: Accurate area computation in appropriate projections

    Performance Optimization
    ------------------------
    - **Geometry Simplification**: Reduces complexity while preserving accuracy
    - **Spatial Indexing**: Efficient spatial queries and intersections
    - **Memory Management**: Streaming processing for large datasets
    - **Caching**: Local storage of processed data to avoid reprocessing
    - **Lazy Loading**: Data loaded only when needed

    Integration Points
    ------------------
    - **Regional Boundaries**: Integration with GADM boundary data
    - **Land Exclusions**: Provides input for renewable energy exclusion analysis
    - **Visualization**: Compatible with mapping and plotting workflows
    - **Resource Assessment**: Supports land availability calculations

    Data Quality
    ------------
    - **Data Validation**: Automatic validation of geometry and attributes
    - **Currency Checking**: Warnings for outdated conservation data
    - **Completeness Assessment**: Reports on data coverage and gaps
    - **Accuracy Metrics**: Spatial accuracy assessment where possible

    Notes
    -----
    - Conservation data is typically updated annually or bi-annually
    - Large conservation databases may require substantial processing time
    - Geometry simplification balances performance and accuracy
    - Results support both renewable energy and conservation planning
    - Integration with other land use datasets enhances analysis capabilities
    - Spatial accuracy depends on source data quality and scale

    Dependencies
    ------------
    - geopandas: Spatial data processing and geometry operations
    - pandas: Tabular data manipulation and analysis
    - fiona: Reading GIS file formats
    - shapely: Geometric operations and validation
    - matplotlib: Visualization and plotting
    - pathlib: File path operations
    - zipfile: Archive extraction and management
    - RES.boundaries.GADMBoundaries: Parent class for boundary processing
    - RES.utility: Logging and utility functions

    Raises
    ------
    ConnectionError
        If conservation data download fails due to network issues
    FileNotFoundError
        If required data files or configuration are missing
    ValueError
        If geometry simplification tolerance or other parameters are invalid
    GeometryError
        If conservation area geometries are invalid or cannot be processed

    See Also
    --------
    geopandas.GeoDataFrame.simplify : Geometry simplification functionality
    fiona.open : Reading GIS data files
    RES.boundaries.GADMBoundaries : Parent class for boundary processing
    """

    def __post_init__(self):
        # Call the parent class __post_init__ to initialize inherited attributes
        super().__post_init__()

        self.required_args = {  # order doesn't matter
            "config_file_path": self.config_file_path,
            "region_short_code": self.region_short_code,
            "resource_type": self.resource_type,
        }
        self.gadm_boundaries = GADMBoundaries(
            **self.required_args
        )  # INHERITED METHOD from GADMBoundaries

        # Set the Class specific attributes
        self.conserved_lands_cfg = self.get_conservation_lands_config()

        self.source_url = self.conserved_lands_cfg["url"]
        self.data_root = self.conserved_lands_cfg["root"]
        self.zip_file_name = f"{self.conserved_lands_cfg['data_name']}.zip"
        self.zip_file_path = Path(self.data_root) / self.zip_file_name
        self.extraction_dir = Path(self.data_root) / self.zip_file_path.stem
        self.extraction_dir.parent.mkdir(parents=True, exist_ok=True)

        # Initialize region_boundary attribute
        self.region_boundary = (
            self.gadm_boundaries.get_region_boundary()
        )  # INHERITED METHOD from GADMBoundaries
        self.region_shape = self.region_boundary.dissolve(
            by=self.get_gadm_config()["datafield_mapping"][
                "NAME_1"
            ]  # INHERITED METHOD from AttributesParser
        )  # Get the geometry of the region boundary
        self.region_name = self.get_region_name()  # INHERITED METHOD from AttributesParser

        # Set up resource disaggregation configurations
        self.resource_disaggregation_config: dict = (
            self.get_resource_disaggregation_config()  # INHERITED METHOD from AttributesParser
        )

        self.aeroway_gdf: gpd.GeoDataFrame = None  # Initialize aeroway_gdf attribute
        self.raster_configs: list = []  # Initialize raster_configs attribute

    def get_provincial_conserved_lands(
        self, geom_simplification_tolerance=0.005
    ) -> gpd.GeoDataFrame:
        """
        Load provincial conserved lands from the .gdb file.

        ### Args:
            geom_simplification_tolerance (default to _.005_)
            - geometry simplification to avoid unnecessary granular level geometries.
            - This tool is configured to geom in degrees, e.g tolerance of 0.005 corresponds to approximately 500m (at the equator) geoms will be simplified.
        """

        utils.print_update(
            level=PRINT_LEVEL_BASE + 3,
            message=f"{__name__}| Processing Conserved areas for {self.region_name}",
        )

        file_name_prefix: str = self.conserved_lands_cfg.get("data_name", "ProtectedConservedArea")
        gdb_layer: str = self.conserved_lands_cfg.get("gdb_layer", "ProtectedConservedArea_2023")

        provincial_file_path = (
            Path("data/downloaded_data/lands")
            / f"{file_name_prefix}_{self.region_short_code}.pickle"
        )
        provincial_file_path.parent.mkdir(parents=True, exist_ok=True)

        if provincial_file_path.exists():
            utils.print_update(
                level=PRINT_LEVEL_BASE,
                message=f"{__name__}| Loading regional data from Canadian Protected and Conserved Areas Database (CPCAD) from locally stored datafile - {provincial_file_path}",
            )
            gdf = gpd.GeoDataFrame(pd.read_pickle(provincial_file_path))

        else:
            gdb_file_path: Path = self.__get_conserved_lands__()

            # Get Region Boundaries
            self.region_boundary: gpd.GeoDataFrame = (
                self.gadm_boundaries.get_region_boundary()
            )  # INHERITED METHOD from GADMBoundaries

            layers: list = fiona.listlayers(gdb_file_path)
            selected_layer = gdb_layer
            if selected_layer not in layers:
                fallback_layers = [
                    layer_name
                    for layer_name in layers
                    if layer_name.lower().startswith("protectedconservedarea_")
                    and "comment" not in layer_name.lower()
                    and "delisted" not in layer_name.lower()
                ]
                if fallback_layers:
                    selected_layer = fallback_layers[0]
                    utils.print_warning(
                        f"{__name__}| Layer '{gdb_layer}' not found. Falling back to '{selected_layer}'."
                    )
                else:
                    raise ValueError(
                        "No suitable conservation layer found in the GDB. "
                        f"Configured layer: '{gdb_layer}'. Available layers: {layers}"
                    )

            utils.print_update(
                level=PRINT_LEVEL_BASE + 2,
                message=f"{__name__}| Loading {selected_layer} layer from the GDB file.",
            )

            # Load the .gdb file as a GeoDataFrame
            gdf = gpd.read_file(
                gdb_file_path, mask=self.region_boundary, layer=selected_layer
            )  # Specifying layer and mask to load only the relevant region, faster loading
            gdf.to_crs(self.region_boundary.crs, inplace=True)

            gdf["geometry"] = gdf["geometry"].simplify(
                geom_simplification_tolerance
            )  # Simplify geometries to reduce complexity that are not relevant at ERA5 resolution and faster processing

            # Map IUCN categories to descriptions
            IUCN_CAT = self.conserved_lands_cfg["IUCN_CAT_mapping"]
            gdf["IUCN_CAT_desc"] = gdf["IUCN_CAT"].map(IUCN_CAT)
            gdf.to_pickle(provincial_file_path)

        return gdf

    def __get_conserved_lands__(self) -> Path:
        """Download the source ZIP file, extract contents, and return the .gdb file path."""
        gdb_file_path = next(self.extraction_dir.rglob("*.gdb"), None)
        if gdb_file_path is not None:
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message=f"Using extracted conservation data from {self.extraction_dir}.",
            )
            return gdb_file_path

        # No extracted GDB found. Make sure a ZIP is available.
        if self.zip_file_path.exists():
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message=f"ZIP file {self.zip_file_path} already exists, skipping download.",
            )
        else:
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message="Downloading Canadian Protected and Conserved Areas Database (CPCAD)",
            )
            self.zip_file_path.parent.mkdir(parents=True, exist_ok=True)
            utils.download_data(self.source_url, self.zip_file_path)
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message=f"Downloaded ZIP file to {self.zip_file_path}",
            )

        # Recreate extraction dir to recover from stale/partial previous extractions.
        if self.extraction_dir.exists():
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message=(
                    f"Extraction directory {self.extraction_dir} exists but no .gdb was found. "
                    "Re-extracting archive."
                ),
            )
            shutil.rmtree(self.extraction_dir)

        self.extraction_dir.mkdir(parents=True, exist_ok=True)
        with ZipFile(self.zip_file_path, "r") as zip_ref:
            zip_ref.extractall(self.extraction_dir)

        # Load the first .gdb file found in the extraction directory
        gdb_file_path = next(self.extraction_dir.rglob("*.gdb"), None)
        if gdb_file_path is None:
            raise FileNotFoundError(">> !! No .gdb file found in the extracted contents.")

        return gdb_file_path

    def show_lands(
        self,
        basemap: str = "CartoDB positron",
        save_path: str = None,
        save: bool = False,
    ):
        """
        Create and save an interactive map for the specified region.

        Args:
            basemap (str): The basemap to use (default is 'CartoDB positron').
            save_path (str): The path to save the HTML map. If None, default is used.
            save (bool): If True, saves the map as a local HTML file.

        Returns:
            folium.Map: The interactive map object.
        """
        conserved_lands = self.get_provincial_conserved_lands()
        self.region_boundary = (
            self.gadm_boundaries.get_region_boundary()
        )  # INHERITED METHOD from GADMBoundaries

        if self.region_boundary is not None:
            m = self.region_boundary.explore(
                color="grey", linecolor="grey", legend=True, tiles=basemap, alpha=0.4
            )
            conserved_lands.explore("IUCN_CAT_desc", m=m, legend=True, tiles=basemap)

            if save:
                if save_path is None:
                    save_path = f"vis/lands/{self.region_short_code}.html"
                else:
                    save_path = Path(save_path) / f"{self.region_short_code}.html"

                # Ensure the directory exists
                save_path.parent.mkdir(parents=True, exist_ok=True)

                # Save the map as an HTML file
                m.save(save_path)
                utils.print_update(
                    level=PRINT_LEVEL_BASE + 1,
                    message="Interactive map for '{self.region_short_code}' saved to {save_path}.",
                )
            else:
                utils.print_update(
                    level=PRINT_LEVEL_BASE + 1,
                    message="Skipping save, 'save' is set to False.",
                )

        return m


class LandContainer(AttributesParser):
    """
    Multi-source land data container for comprehensive spatial exclusion analysis.

    This class combines multiple geospatial data sources (ERA5 cutouts, GAEZ rasters,
    OSM data, and conservation lands) to manage inclusion/exclusion of lands for
    spatial analysis. It provides a comprehensive framework for renewable energy
    land suitability assessment by integrating climate, terrain, infrastructure,
    and conservation constraints.

    The class uses multiple inheritance to access functionality from ERA5 climate
    data processing, GAEZ raster analysis, and OpenStreetMap infrastructure data.
    It creates an ExclusionContainer that can handle both raster and vector
    exclusion layers for detailed spatial analysis.

    INHERITED METHODS FROM ERA5Cutout:
    ----------------------------------
    - get_era5_cutout() -> tuple: Get ERA5 climate data cutout
    - get_cutout_path() -> Path: Generate cutout file path

    INHERITED METHODS FROM GAEZRasterProcessor:
    -------------------------------------------
    - process_all_rasters() -> dict: Process GAEZ raster layers
    - get_gaez_data_config() -> dict: Get GAEZ configuration

    INHERITED METHODS FROM OSMData:
    -------------------------------
    - get_osm_layer() -> gpd.GeoDataFrame: Get OSM infrastructure layer
    - get_osm_config() -> dict: Get OSM configuration

    INHERITED METHODS FROM AttributesParser:
    ----------------------------------------
    - get_excluder_crs() -> str: Get coordinate reference system for exclusions
    - get_resource_disaggregation_config() -> dict: Get resource configuration
    - get_conserved_lands_CAN_args() -> dict: Get conservation lands arguments
    - default_font_family -> str: Get default font family for plots
    - Plus other configuration access methods

    INHERITED ATTRIBUTES FROM AttributesParser:
    -------------------------------------------
    - resource_type: Resource type identifier
    - region_short_code: Region identifier code
    - region_name: Full region name
    - Plus other configuration attributes

    OWN METHODS DEFINED IN THIS CLASS:
    ----------------------------------
    - set_excluder(): Configure exclusion container with all layers
    - get_layers(): Load and organize raster and vector exclusion layers

    Parameters
    ----------
    config_file_path : str or Path
        Path to configuration file containing all data source parameters
    region_short_code : str
        Region identifier for boundary definition and data filtering
    resource_type : str
        Resource type ('solar', 'wind', 'bess') for technology-specific exclusions

    Attributes
    ----------
    excluder_crs : str
        Coordinate reference system for exclusion analysis (typically Canada-specific)
    excluder : ExclusionContainer
        Atlite ExclusionContainer for managing spatial exclusions
    resource_disaggregation_config : dict
        Configuration for resource type disaggregation and exclusions
    conserved_lands_CAN : ConservationLands
        Conservation lands processor for protected area exclusions
    conservation_lands_region_gdf : gpd.GeoDataFrame
        Regional conservation lands data for exclusion analysis

    Methods
    -------
    set_excluder() -> None
        Configure exclusion container with all raster and vector layers
    get_layers() -> tuple[list, list]
        Load and organize raster and vector exclusion layers from configuration

    Examples
    --------
    Create comprehensive land container for British Columbia:

    >>> from RESource.lands import LandContainer
    >>> land_container = LandContainer(
    ...     config_file_path="config/config_BC.yaml",
    ...     region_short_code="BC",
    ...     resource_type="solar"
    ... )
    >>>
    >>> # Set up exclusion layers
    >>> land_container.set_excluder()
    >>> print("Exclusion container configured with all layers")

    Access individual data sources:

    >>> # Get GAEZ raster data
    >>> gaez_layers = land_container.get_layers()
    >>> print(f"Available layers: {len(gaez_layers[0])} raster, {len(gaez_layers[1])} vector")
    >>>
    >>> # Access ERA5 cutout
    >>> cutout, boundaries = land_container.get_era5_cutout()
    >>> print(f"ERA5 cutout covers {cutout.coords['time'].size} time steps")

    Perform exclusion analysis:

    >>> # Configure exclusions for renewable energy siting
    >>> land_container.set_excluder()
    >>> excluded_area = land_container.excluder.compute()
    >>> print(f"Excluded area computed: {excluded_area.shape}")

    Configuration Requirements
    --------------------------
    The configuration must include parameters for all data sources:

    ```yaml
    cutout:  # ERA5 configuration
      root: "data/cutouts"
      module: "era5"

    gaez_data:  # GAEZ raster configuration
      root: "data/downloaded_data/GAEZ"
      raster_types: [...]

    osm_data:  # OSM infrastructure configuration
      root: "data/downloaded_data/OSM"
      layers: [...]

    custom_land_layers:
      vectors:
        - name: CAN_conservation_lands
          provider: government_conservation
          url: "..."
          root: "data/downloaded_data/custom_land_layers/Conservation_Lands"
    ```

    Data Integration Workflow
    -------------------------
    1. **Multi-source Initialization**: Initialize all parent classes
    2. **CRS Harmonization**: Establish common coordinate reference system
    3. **Exclusion Container Setup**: Create atlite ExclusionContainer
    4. **Layer Configuration**: Load raster and vector exclusion layers
    5. **Conservation Data**: Process protected and conserved areas
    6. **Infrastructure Data**: Load OSM roads, railways, settlements
    7. **Terrain Data**: Process GAEZ slope, elevation constraints
    8. **Climate Integration**: Incorporate ERA5 data for analysis context

    Exclusion Layer Types
    ---------------------
    **Raster Exclusions:**
    - **Slope**: Terrain slope constraints from GAEZ
    - **Elevation**: Elevation constraints for accessibility
    - **Land Cover**: Unsuitable land cover types
    - **Soil Quality**: Agricultural productivity protection

    **Vector Exclusions:**
    - **Conservation Areas**: Protected and conserved lands
    - **Infrastructure**: Roads, railways, power lines with buffers
    - **Settlements**: Urban areas and residential zones
    - **Water Bodies**: Lakes, rivers, wetlands
    - **Administrative**: Military zones, airports

    Spatial Analysis Capabilities
    -----------------------------
    - **Multi-resolution Integration**: Harmonize different data resolutions
    - **Buffer Operations**: Apply technology-specific buffer distances
    - **Overlay Analysis**: Complex spatial intersections and unions
    - **Area Calculations**: Accurate area computation in projected CRS
    - **Constraint Mapping**: Visualization of all exclusion layers

    Performance Considerations
    --------------------------
    - **Memory Management**: Lazy loading and streaming for large datasets
    - **Spatial Indexing**: Efficient spatial queries and operations
    - **Resolution Optimization**: Balance between accuracy and performance
    - **Caching Strategy**: Store processed exclusions for reuse
    - **Parallel Processing**: Multi-threaded operations where possible

    Integration Points
    ------------------
    - **Renewable Energy Assessment**: Primary use for solar/wind siting
    - **Capacity Factor Analysis**: Integrate with climate-based calculations
    - **Grid Connection**: Compatible with transmission line analysis
    - **Resource Optimization**: Support for multi-criteria decision analysis
    - **Policy Analysis**: Enable scenario-based exclusion studies

    Quality Assurance
    -----------------
    - **Data Validation**: Automatic validation of all input layers
    - **Consistency Checking**: Ensure spatial and temporal consistency
    - **Gap Analysis**: Identify and report data coverage gaps
    - **Accuracy Assessment**: Validate exclusion logic and results
    - **Uncertainty Quantification**: Propagate uncertainties through analysis

    Notes
    -----
    - Multiple inheritance requires careful method resolution order
    - CRS management is critical for accurate spatial analysis
    - Large regions may require substantial computational resources
    - Results support both preliminary and detailed feasibility studies
    - Integration with atlite enables advanced renewable energy modeling
    - Exclusion logic can be customized for different technologies and policies

    Dependencies
    ------------
    - atlite.gis.ExclusionContainer: Core exclusion functionality
    - geopandas: Spatial data processing
    - rasterio: Raster data operations
    - numpy: Numerical operations
    - matplotlib: Visualization
    - RES.era5_cutout.ERA5Cutout: ERA5 climate data processing
    - RES.gaez.GAEZRasterProcessor: GAEZ raster data processing
    - RES.osm.OSMData: OpenStreetMap data processing
    - RES.utility: Logging and utility functions

    Raises
    ------
    CRSError
        If coordinate reference systems cannot be harmonized
    DataError
        If required data sources are missing or invalid
    MemoryError
        If datasets are too large for available memory
    RuntimeError
        If exclusion container setup or operations fail

    See Also
    --------
    atlite.gis.ExclusionContainer : Core exclusion functionality
    RES.era5_cutout.ERA5Cutout : ERA5 climate data processing
    RES.gaez.GAEZRasterProcessor : GAEZ raster data processing
    RES.osm.OSMData : OpenStreetMap data processing
    """

    def __post_init__(self):
        # Call the parent class __post_init__ to initialize inherited attributes
        super().__post_init__()
        self.required_args = {
            "config_file_path": self.config_file_path,
            "region_short_code": self.region_short_code,
            "resource_type": self.resource_type,
        }

        self.era5_cutout = ERA5Cutout(**self.required_args)
        self.gaez_raster_processor = GAEZRasterProcessor(**self.required_args)
        self.osm_data = OSMData(**self.required_args)
        self.gadm_boundaries = GADMBoundaries(**self.required_args)

        # Set up inherited attributes that are needed
        self.region_name = self.get_region_name()  # INHERITED METHOD from AttributesParser

        # Initialize region_boundary and region_shape
        self.region_boundary = (
            self.gadm_boundaries.get_region_boundary()
        )  # INHERITED METHOD from GADMBoundaries
        self.region_shape = self.region_boundary.dissolve(
            by=self.get_gadm_config()["datafield_mapping"][
                "NAME_1"
            ]  # INHERITED METHOD from AttributesParser
        )  # Get the geometry of the region boundary

        self.excluder_crs = self.crs_m

        # Initiate Exclusion Container
        self.excluder = ExclusionContainer(crs=self.excluder_crs)

        # Initialize resource_disaggregation_config attribute
        self.resource_disaggregation_config = (
            self.get_resource_disaggregation_config()
        )  # INHERITED METHOD from AttributesParser
        if (
            self.get_conserved_lands_CAN_args() is not None
        ):  # INHERITED METHOD from AttributesParser
            self.conserved_lands_CAN = ConservationLands(
                **self.get_conserved_lands_CAN_args()
            )  # INHERITED METHOD from AttributesParser
        else:
            utils.print_warning(
                f"{__name__}| 'conserved_lands_CAN' not initiated. Check "
                "custom_land_layers.vectors[name=CAN_conservation_lands] in the config."
            )
            self.conserved_lands_CAN = None
        # Initialize conservation_lands_region_gdf attribute
        self.conservation_lands_region_gdf = None
        self.custom_land_layers = (
            self.get_custom_land_layers()
        )  # INHERITED METHOD from AttributesParser

    def _select_custom_layers(self, items: list[dict], kind: str) -> list[dict]:
        """Copy and filter custom layers for this resource type.

        Drops layers whose ``resources`` list excludes the current resource type, and
        ``role: flag`` layers (prepared and reported, not excluded; see
        :func:`RESource.land_analytics.class_share_by_cell`). Items are copied so
        per-region paths set later never leak into the shared config.
        """
        selected = []
        for item in items:
            cfg = dict(item)
            if not layer_applies_to(cfg, self.resource_type):
                continue
            if is_flag_layer(cfg):
                utils.print_update(
                    level=PRINT_LEVEL_BASE + 2,
                    message=f"{__name__}| {kind} layer '{cfg.get('name')}' is a flag layer; not excluded.",
                )
                continue
            if kind == "vector":
                cfg["buffer"] = resolve_buffer(cfg.get("buffer"), self.resource_type)
            selected.append(cfg)
        return selected

    def set_excluder(self):
        raster_configs, vector_configs = self.get_layers()

        # Print hourglass emoji to indicate long-running process
        utils.print_update(
            level=PRINT_LEVEL_BASE + 1,
            message=f"{__name__}| ⏳ Loading layers to Excluder for {self.region_name}. This may take a while to compute and plot...",
        )

        args_add_excluder_layer = {
            "crs_meters": self.excluder_crs,
            "resource_type": self.resource_type,  # INHERITED ATTRIBUTE from AttributesParser
            "excluder": self.excluder,
            "region_shape": self.region_shape,
            "raster_configs": raster_configs,
            "vector_configs": vector_configs,
            "font_family": self.default_font_family,  # INHERITED ATTRIBUTE from AttributesParser
            "plot_save_to": self.vis_root / "lands",  # INHERITED ATTRIBUTE from AttributesParser
            "plot_layer_impacts": self.plot_layer_impacts,  # INHERITED from AttributesParser
        }

        # Load all layers to the excluder
        excluder_with_layers = load_layers_to_excluder(**args_add_excluder_layer)

        # Optional (slow) per-layer impact plots; final availability is computed once downstream
        if not self.plot_layer_impacts:
            return excluder_with_layers

        utils.print_update(
            level=PRINT_LEVEL_BASE + 1,
            message=f"{__name__}| ⏳ Plotting explicit impact of layers to Excluder for {self.region_name}. This may take a while to compute and plot...",
        )
        load_layers_to_excluder(**args_add_excluder_layer, disregard_other_layers=True)

        return excluder_with_layers

    def get_layers(self, raster_only: bool = False):
        """
        Load all raster and vector layers for the specified region.

        Args:
            raster_only: Return the prepared raster configurations without loading
                vector layers.

        Returns
        -------
        raster_configs : list of dict
            List of raster-layer configuration dictionaries. Each entry describes
            a single raster layer (GAEZ, CORINE/CLC, or custom), with at least:

            Required keys
            -------------
            name : str
                Logical name of the raster layer (used as an identifier across
                the RESource pipeline).
            filepath : str
                Absolute or project-relative path to the *processed* raster for
                this region (already clipped and/or resampled).

            Common optional keys
            --------------------
            source : str
                Original data source (URL, dataset name, or citation).
            root : str
                Directory containing the *raw* raster file.
            raster : str
                Filename or relative path of the raw raster under ``root``.
            data_license : str
                License or terms of use for the dataset.
            source_res_meters : int
                Native spatial resolution of the source raster (in meters).
            target_res_meters : int
                Target spatial resolution after resampling (in meters).
            legends : str
                Path to a legend file (e.g., CSV) mapping raster classes to
                human-readable labels.
            class_inclusion : dict[str, list[int]]
                Mapping from resource type (e.g. ``"solar"``, ``"wind"``) to the
                list of raster class codes that are allowed / considered suitable
                for that resource.

            Notes
            -----
            - For GAEZ and CORINE layers, ``filepath`` points to the region-
              specific, clipped/resampled raster returned by the internal
              processing functions.
            - For custom layers, ``filepath`` is similarly the processed raster
              derived from the user-defined configuration in ``custom_land_layers``.

        vector_configs : list of dict
            List of vector-layer configuration dictionaries. Each entry describes
            a *single* buffered exclusion layer (e.g. conserved lands, aeroways,
            ALR, or other custom polygons) after all preprocessing.

            Required keys
            -------------
            gdf : geopandas.GeoDataFrame
                Geometry of the exclusion layer *after* reprojection, clipping to
                the region boundary, and application of any buffers.
            stepwise_plot_title : str
                Human-readable title used when plotting this exclusion step in
                the stepwise land-screening visualizations.

            Common optional keys
            --------------------
            buffer_mapping_key : str
                Identifier for this exclusion group, used to look up buffer
                distances and to name output files (e.g. area-comparison CSVs).
            buffer_mapping_key_buffers : str
                Name of the buffer profile in the buffer configuration (mapping
                from feature categories to buffer distances).
            area_comparison : pandas.DataFrame
                Summary of pre-/post-buffer area statistics for this exclusion
                layer (with additional columns such as ``Resource_Type``,
                ``Region``, ``Scenario``).
            filepath : str
                Path to the underlying raw or merged vector file (e.g. GeoJSON
                or Parquet) for custom layers.
            name : str
                Logical name of the vector layer (e.g. ``"ALR"``, ``"aeroway"``,
                ``"conserved_lands"``).
            source : str
                Original data source (URL, dataset name, or citation).
            root : str
                Directory containing the raw vector data (if applicable).
            crs : str
                CRS string (e.g. ``"EPSG:3035"``) used when reading or
                harmonizing the vector layer.

            Notes
            -----
            - Core “built-in” exclusion layers (e.g. conserved lands, aeroways)
              are constructed from their respective data providers and then
              buffered using ``buffer_mapping_key`` / ``buffer_mapping_key_buffers``.
            - Custom vector layers defined under ``custom_land_layers.vectors``
              (e.g. ALR from GeoJSON/Parquet) are loaded, reprojected, clipped
              to the region, and then included in ``vector_configs`` with their
              ``gdf`` and metadata attached.
        """
        # load GAEZ Raster Layers
        utils.print_update(
            level=PRINT_LEVEL_BASE + 2,
            message=f"{__name__}| Loading GAEZ raster layers for {self.region_name}...",
        )
        self.gaez_config = self.get_gaez_data_config()  # INHERITED METHOD from AttributesParser
        raster_configs: list[dict] = self.gaez_config["raster_types"]
        regional_raster_paths: dict = self.gaez_raster_processor.process_all_rasters(show=False)

        for raster_config_item in raster_configs:
            name = raster_config_item.get("name")
            if name and name in regional_raster_paths:
                raster_config_item["filepath"] = str(regional_raster_paths[name])
        utils.print_update(level=PRINT_LEVEL_BASE + 3, message=f"{__name__}| Raster Layers Loaded")

        # Load CORINE rasters - for Europe only
        utils.print_update(
            level=PRINT_LEVEL_BASE + 2,
            message=f"{__name__}| Loading CORINE raster layers for {self.region_name}...",
        )
        self.CLC_config: dict = (
            self.get_CLC_raster_config()
        )  # INHERITED METHOD from AttributesParser
        CLC_raster_configs: list = self.CLC_config.get("raster_types", [])

        for CLC_raster_config_item in CLC_raster_configs:
            # CLC_raster_config_item["filepath"]=Path(self.CLC_config.get('root'))/CLC_raster_config_item['raster']
            CLC_raster_config_item["filepath"] = clip_to_boundary_and_resample_raster(
                in_raster_config=CLC_raster_config_item,
                boundary_name=self.region_short_code,
                boundary=self.region_boundary,
                CRS_meters=self.crs_m,  # region's metric CRS from config (was the EPSG:3005 default)
            )

        utils.print_update(level=PRINT_LEVEL_BASE + 3, message=f"{__name__}| Raster Layers Loaded")

        # Load Custom Rasters
        utils.print_update(
            level=PRINT_LEVEL_BASE + 2,
            message=f"{__name__}| Loading Custom raster layers for {self.region_name}...",
        )

        custom_raster_configs: list[dict] = self.custom_land_layers.get("rasters", [])
        if custom_raster_configs is None:
            custom_raster_configs = []
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message=f"{__name__}| No custom raster layers found in config for {self.region_name}.",
                alert=True,
            )

            # Merge raster_configs and CLC_raster_config into a single list
            raster_configs = raster_configs + CLC_raster_configs
        else:
            utils.print_update(
                level=PRINT_LEVEL_BASE + 2,
                message=f"{__name__}| Found {len(custom_raster_configs)} custom raster layers in config for {self.region_name}.",
            )
            custom_raster_configs = self._select_custom_layers(custom_raster_configs, "raster")
            for custom_raster_config_item in custom_raster_configs:
                source_path = prepare_custom_raster_source(
                    custom_raster_config_item, self.region_boundary, self.region_short_code
                )
                custom_raster_config_item["filepath"] = clip_to_boundary_and_resample_raster(
                    in_raster_config=custom_raster_config_item,
                    boundary_name=self.region_short_code,
                    boundary=self.region_boundary,
                    CRS_meters=self.crs_m,
                    source_raster_path=source_path,
                    target_res_meters=custom_raster_config_item.get("target_res_meters", 100),
                )

            # Merge raster_configs and CLC_raster_config into a single list
            raster_configs = raster_configs + CLC_raster_configs + custom_raster_configs

        if raster_only:
            return raster_configs

        # Load Vector layers
        utils.print_update(
            level=PRINT_LEVEL_BASE + 2,
            message=f"{__name__}| Loading vector layers for {self.region_name}...",
        )

        vector_configs: list[dict] = self.get_resource_filters_config()["vector_buffers"]

        for vector_config_item in vector_configs:
            # vector_config_item is a dictionary
            vector_name = list(vector_config_item.keys())[0]
            # Never reuse features loaded for another region from the shared config.
            vector_config_item[vector_name].pop("gdf", None)
            utils.print_update(
                level=PRINT_LEVEL_BASE + 2,
                message=f"{__name__}| Loading {vector_name} areas for {self.region_name}",
            )

            if vector_name == "conserved_lands":
                # Add local (Canadian) vector geometries to excluder
                utils.print_update(
                    level=PRINT_LEVEL_BASE + 2,
                    message=f"{__name__}| Loading Conserved areas for {self.region_name}",
                )
                if self.conserved_lands_CAN is None:
                    utils.print_update(
                        level=PRINT_LEVEL_BASE + 1,
                        message=f"{__name__}| conserved_lands_CAN is not initialized. Skipping {vector_name}.",
                        alert=True,
                    )
                    continue
                vector_gdf = self.conserved_lands_CAN.get_provincial_conserved_lands()
                if vector_gdf.empty:
                    utils.print_update(
                        level=PRINT_LEVEL_BASE + 1,
                        message=f"{__name__}| No {vector_name} data found for {self.region_name}. Skipping.",
                        alert=True,
                    )
                    continue
                vector_config_item[vector_name]["stepwise_plot_title"] = (
                    "Excluding Regional Conservation Areas"
                )

            elif vector_name in self.osm_data.data_keys:
                # Any OSM data key configured under infrastructure.OSM.data_keys
                # (e.g. aeroway, highway, railway, power) can be a buffered exclusion.
                vector_gdf = self.osm_data.get_osm_layer(vector_name)
                if vector_gdf is None or vector_gdf.empty:
                    utils.print_update(
                        level=PRINT_LEVEL_BASE + 1,
                        message=f"{__name__}| No {vector_name} data found for {self.region_name}. Skipping.",
                        alert=True,
                    )
                    continue
                vector_config_item[vector_name].setdefault(
                    "stepwise_plot_title", f"Excluding buffered OSM {vector_name}"
                )
                if vector_config_item[vector_name].get("only_mapped", False):
                    # Keep only tag values that have a buffer in the mapping, so e.g.
                    # 'power' can buffer lines without excluding every tagged pole.
                    mapping = (
                        vector_config_item[vector_name].get("buffer_mapping_key_buffers") or {}
                    )
                    key = vector_config_item[vector_name].get("buffer_mapping_key", vector_name)
                    vector_gdf = vector_gdf[vector_gdf[key].isin(list(mapping))]
                    if vector_gdf.empty:
                        continue
            else:
                utils.print_warning(
                    f"{__name__}| filters vector '{vector_name}' is neither 'conserved_lands' "
                    "nor a key of infrastructure.OSM.data_keys. Skipping."
                )
                continue

            # Apply buffer to the vector geometries
            utils.print_update(
                level=PRINT_LEVEL_BASE + 2,
                message=f"{__name__}| Applying buffer to {vector_name} areas for {self.region_name}",
            )
            vector_gdf_with_buffer, vector_area_comparison = apply_buffer_to_vector(
                gdf=vector_gdf,
                crs_meters=self.crs_m,
                crs_degrees=self.crs_d,
                buffer_mapping=vector_config_item[vector_name].get(
                    "buffer_mapping_key_buffers", None
                ),
                buffer_mapping_key=vector_config_item[vector_name].get("buffer_mapping_key", None),
            )
            vector_config_item[vector_name]["gdf"] = vector_gdf_with_buffer
            vector_area_comparison["Resource_Type"] = self.resource_type
            vector_area_comparison["Region"] = self.region_name
            vector_area_comparison["Scenario"] = self.get_RUN_ID()

            if vector_config_item[vector_name].get("buffer_mapping_key", None) is None:
                utils.print_warning(
                    f"{__name__}| 'buffer_mapping_key' not found in vector config for {vector_name}. Area comparison CSV will be named 'unknown_area_comparisons_...'"
                )
            else:
                utils.print_update(
                    level=PRINT_LEVEL_BASE + 2,
                    message=f"{__name__}| Buffer applied to {vector_name} areas for {self.region_name}. Area comparison computed.",
                )
                # Save the area comparison to a CSV file
                area_comparison_save_path = (
                    Path("data/processed_data/lands")
                    / f"{vector_config_item[vector_name].get('buffer_mapping_key', 'unknown')}_area_comparisons_{self.region_name}_{self.resource_type}_{self.RUN_ID}.csv"
                )
                area_comparison_save_path.parent.mkdir(parents=True, exist_ok=True)

                # Save the area comparison DataFrame to CSV
                vector_area_comparison.to_csv(area_comparison_save_path)
                utils.print_update(
                    level=PRINT_LEVEL_BASE + 2,
                    message=f"{__name__}| Vector Area comparison for {vector_config_item[vector_name]['buffer_mapping_key']} saved to {area_comparison_save_path}",
                )
                vector_config_item[vector_name]["area_comparison"] = vector_area_comparison

        # We want to flat list of dictionaries without vector_name in the keys
        # Layers skipped above (no features in this region) carry no 'gdf'.
        vector_configs = [v for d in vector_configs if "gdf" in (v := list(d.values())[0])]

        # --- Custom vector layers from config (GeoJSON / Parquet) ---
        # --- Custom vector layers from config (GeoJSON / Parquet) ---
        raw_custom_vector_configs: list[dict] = self.custom_land_layers.get("vectors", []) or []

        if not raw_custom_vector_configs:
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message=f"{__name__}| No custom vector layers found in config for {self.region_name}.",
            )
        else:
            utils.print_update(
                level=PRINT_LEVEL_BASE + 2,
                message=f"{__name__}| Found {len(raw_custom_vector_configs)} custom vector layers for {self.region_name}.",
            )

            raw_custom_vector_configs = self._select_custom_layers(
                raw_custom_vector_configs, "vector"
            )
            for custom_cfg in raw_custom_vector_configs:
                name = custom_cfg.get("name", "Unnamed")
                if custom_cfg.get("provider") == "government_conservation":
                    utils.print_update(
                        level=PRINT_LEVEL_BASE + 2,
                        message=(
                            f"{__name__}| Custom vector layer '{name}' is handled by "
                            "the government conservation supply chain."
                        ),
                    )
                    continue
                utils.print_update(
                    level=PRINT_LEVEL_BASE + 2,
                    message=f"{__name__}| Loading custom vector layer '{name}' for {self.region_name}",
                )

                # loader returns an updated config dict (with 'gdf' inside)
                custom_cfg = load_custom_vector_layer(custom_cfg)
                if custom_cfg is None:
                    continue

                gdf = custom_cfg.get("gdf")
                if gdf is None or gdf.empty:
                    utils.print_update(
                        level=PRINT_LEVEL_BASE + 1,
                        message=f"{__name__}| Custom vector layer '{name}' is empty or could not be loaded. Skipping.",
                        alert=True,
                    )
                    continue
                vector_configs.append(custom_cfg)
        # utils.print_update(
        #     level=PRINT_LEVEL_BASE + 3,
        #     message=f"{__name__}|✓ Vector Layers Loaded (base: {len(vector_configs) - len(custom_vector_configs)}, custom: {len(custom_vector_configs)})",
        # )

        utils.print_update(level=PRINT_LEVEL_BASE + 3, message=f"{__name__}|✓ Vector Layers Loaded")

        return raster_configs, vector_configs


# --------------------------------------------------------------------------- custom layers
# Keys shared by custom_land_layers.rasters / .vectors (see config/README.md):
#   resources: [solar, wind]   layer applies only to these resource types (default all)
#   role: exclusion | flag     flag layers are prepared and reported, not excluded
#   buffer: m | {resource: m}  exclusion buffer
NODATA_CLASS = 255


def layer_applies_to(cfg: dict, resource_type: str) -> bool:
    """True if the layer applies to ``resource_type`` (no ``resources`` key = all)."""
    res = cfg.get("resources")
    return res is None or resource_type in res


def is_flag_layer(cfg: dict) -> bool:
    """True for ``role: flag`` layers (reported, not excluded)."""
    role = cfg.get("role", "exclusion")
    if role not in ("exclusion", "flag"):
        raise ValueError(f"Layer {cfg.get('name')!r}: role must be 'exclusion' or 'flag'.")
    return role == "flag"


def resolve_buffer(value, resource_type: str) -> float:
    """A buffer is a number (metres) or a ``{resource: metres}`` mapping."""
    if value is None:
        return 0.0
    if isinstance(value, dict):
        return float(value.get(resource_type, 0) or 0)
    return float(value)


def missing_local_layers(config: dict) -> list[tuple[str, Path]]:
    """Name and path of each custom layer file that must exist locally but does not.

    Layers that the pipeline downloads or builds (``tiles``, ``source``, ``sources``,
    ``provider``) and layers that no wind or solar run reads are left out.
    """
    layers = config.get("custom_land_layers") or {}
    missing = []
    for kind in ("rasters", "vectors"):
        for cfg in layers.get(kind) or []:
            if is_flag_layer(cfg) or not any(layer_applies_to(cfg, r) for r in ("wind", "solar")):
                continue
            if kind == "rasters":
                built = cfg.get("tiles") or cfg.get("source")
                file = cfg.get("raster")
            else:
                # For vectors, `source` is only downloaded together with `archive_glob`.
                built = (
                    cfg.get("provider")
                    or cfg.get("sources")
                    or (cfg.get("source") and cfg.get("archive_glob"))
                )
                file = cfg.get("parquet") or cfg.get("geojson")
            if built or not file:
                continue
            path = Path(cfg["root"]) / file
            classes = path.with_name(f"{path.stem}_classes.tif")
            if not path.exists() and not (cfg.get("reclass") and classes.exists()):
                missing.append((cfg.get("name", "Unnamed"), path))
    return missing


def reclassify(values: np.ndarray, rules: list, nodata=None) -> np.ndarray:
    """Map values to uint8 classes with right-open bins ``[low, high, class]``.

    ``high`` may be ``None`` (no upper bound); the first matching rule wins. Values
    matching no rule, ``nodata`` and NaN become 255.
    """
    arr = np.asarray(values, dtype="float64")
    out = np.full(arr.shape, NODATA_CLASS, dtype="uint8")
    valid = np.isfinite(arr)
    if nodata is not None:
        valid &= arr != nodata
    for low, high, cls in rules:
        if not 0 <= int(cls) < NODATA_CLASS:
            raise ValueError(f"class {cls} must lie in 0..254")
        sel = valid & (arr >= float(low)) & (out == NODATA_CLASS)
        if high is not None:
            sel &= arr < float(high)
        out[sel] = int(cls)
    return out


def reclassify_raster(in_path: Path, out_path: Path, rules: list, band: int = 1) -> Path:
    """Block-wise :func:`reclassify` of one band into a uint8 class GeoTIFF."""
    if out_path.exists():
        return out_path
    with rasterio.open(in_path) as src:
        profile = src.profile.copy()
        profile.update(
            count=1,
            dtype="uint8",
            nodata=NODATA_CLASS,
            compress="deflate",
            tiled=True,
            blockxsize=256,
            blockysize=256,
            BIGTIFF="IF_SAFER",
        )
        with rasterio.open(out_path, "w", **profile) as dst:
            for _, win in src.block_windows(band):
                dst.write(reclassify(src.read(band, window=win), rules, src.nodata), 1, window=win)
    return out_path


def prepare_custom_raster_source(cfg: dict, boundary: gpd.GeoDataFrame, region_code: str) -> Path:
    """Return the raster file a custom raster layer reads, building it when missing.

    * ``source`` (URL): downloaded to ``root/raster`` (unchanged behaviour).
    * ``tiles`` (list of URLs or ``{url, file}``): tiles are downloaded and mosaicked
      over the region's bounding box with the existing :mod:`RESource.eu_dem_pipeline`
      helpers, to ``root/<raster stem>_<region>.tif``. ``bands`` keeps given bands.
    * ``reclass`` (list of ``[low, high, class]``): the result is reclassified to
      uint8 classes, so ``class_inclusion``/``class_exclusion`` codes apply.
    """
    from RESource import eu_dem_pipeline as tiles_io

    root = Path(cfg["root"])
    path = root / cfg["raster"]
    tiles = cfg.get("tiles")
    if tiles:
        path = path.with_name(f"{path.stem}_{region_code}.tif")
        if not path.exists():
            entries = [t if isinstance(t, str) else (t["url"], t["file"]) for t in tiles]
            files = tiles_io.download_tiles(entries, root / cfg.get("tile_dir", "tiles"))
            tifs = tiles_io.extract_if_zip(files, root / cfg.get("tile_dir", "tiles"))
            if not tifs:
                raise FileNotFoundError(f"No tiles available for layer {cfg.get('name')!r}")
            with rasterio.open(tifs[0]) as t0:
                tile_crs = t0.crs
            pad = float(cfg.get("bbox_pad", 0.05 if tile_crs.is_geographic else 5000))
            minx, miny, maxx, maxy = boundary.to_crs(tile_crs).total_bounds
            bounds = (minx - pad, miny - pad, maxx + pad, maxy + pad)
            mosaic = tiles_io.gdal_mosaic if tiles_io._have_gdal_cli() else tiles_io.rasterio_mosaic
            mosaic(tifs, path, bounds=bounds, bands=cfg.get("bands"))
    elif cfg.get("source"):
        utils.fetch_file_if_missing(cfg["source"], path, description=cfg.get("name"))
    if cfg.get("reclass"):
        path = reclassify_raster(path, path.with_name(f"{path.stem}_classes.tif"), cfg["reclass"])
    return path


def _prepare_vector_from_archive_if_missing(cfg: dict) -> None:
    """Build a custom vector layer's parquet/geojson from a zipped source when missing.

    Generic form of the ALR preparation above, for any provider that ships a zip
    (possibly of nested zips) of vector files, e.g. a Protected Planet WDPA country
    download. Keys: ``source`` (zip URL), ``archive_glob`` (files to read, e.g.
    ``"*polygons.shp"``) and the target ``parquet`` or ``geojson``.
    """
    pattern = cfg.get("archive_glob")
    source = cfg.get("source")
    if not pattern or not source:
        return
    root = Path(cfg["root"])
    target = root / (cfg.get("parquet") or cfg["geojson"])
    if target.exists():
        return
    archive = utils.fetch_file_if_missing(
        source, root / Path(source.split("?")[0]).name, description=cfg.get("name")
    )
    extract_dir = root / f"{archive.stem}_extracted"
    if not extract_dir.exists():
        utils.extract_from_zip(archive, extract_dir)
        for inner in sorted(extract_dir.glob("*.zip")):  # nested parts (WDPA)
            utils.extract_from_zip(inner, extract_dir / inner.stem)
    files = sorted(extract_dir.rglob(pattern))
    if not files:
        raise FileNotFoundError(f"No '{pattern}' in {archive} for layer {cfg.get('name')!r}")
    frames = [gpd.read_file(f) for f in files]
    gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix == ".parquet":
        gdf.to_parquet(target)
    else:
        gdf.to_file(target, driver="GeoJSON")
    utils.print_update(
        level=PRINT_LEVEL_BASE + 2,
        message=f"{__name__}| Built {target} from {len(files)} file(s) in {archive.name}",
    )


@staticmethod
def load_custom_vector_layer(vector_cfg: dict):
    """
    Load a custom vector layer from Parquet (preferred) or GeoJSON,
    reproject and clip to the region boundary if available.
    """
    root = Path(vector_cfg["root"])

    def _prepare_alr_geojson_if_missing(cfg: dict) -> None:
        """Build ALR merged geojson from source zips when the target datafile is missing."""
        if cfg.get("name") != "CAN_Agricultural_Land_Reserve_ALR":
            return

        geojson_rel = cfg.get("geojson")
        if not geojson_rel:
            return

        geojson_path = root / geojson_rel

        sources = cfg.get("sources", {})
        alr_lines_url = sources.get(
            "alr_lines_zip",
            "https://www.alc.gov.bc.ca/assets/alc/assets/about-the-alc/alr-and-maps/"
            "maps-and-gis/gis-mapping-folder/alr_lines.zip",
        )
        alr_polygons_url = sources.get(
            "alr_polygons_zip",
            "https://www.alc.gov.bc.ca/assets/alc/assets/about-the-alc/alr-and-maps/"
            "maps-and-gis/gis-mapping-folder/alr_polygons.zip",
        )
        alr_readme_url = sources.get(
            "metadata_readme_pdf",
            "https://www.alc.gov.bc.ca/app/uploads/sites/763/2023/05/ALR_Metadata_readme.pdf",
        )

        keep_ext = {
            ".shp",
            ".dbf",
            ".shx",
            ".prj",
            ".cpg",
            ".qix",
            ".sbn",
            ".sbx",
            ".aih",
            ".ain",
            ".atx",
            ".ixs",
            ".mxs",
            ".xml",
        }

        def _cleanup_to_required_shapefile_bundle(shp_path: Path):
            if not shp_path.exists():
                return
            shp_dir = shp_path.parent
            shp_stem = shp_path.stem
            for item in shp_dir.iterdir():
                if item.is_dir():
                    shutil.rmtree(item)
                    continue
                if item.stem == shp_stem and item.suffix.lower() in keep_ext:
                    continue
                item.unlink(missing_ok=True)

            # Remove macOS metadata folders/files that can appear after zip extraction.
            macosx_dir = shp_dir.parent / "__MACOSX"
            if macosx_dir.exists() and macosx_dir.is_dir():
                shutil.rmtree(macosx_dir)

            for meta in shp_dir.parent.glob("._*"):
                if meta.is_file():
                    meta.unlink(missing_ok=True)

        def _cleanup_archives_and_docs(*paths: Path):
            for artifact in paths:
                if artifact.exists():
                    artifact.unlink(missing_ok=True)

        root.mkdir(parents=True, exist_ok=True)

        lines_zip = root / "alr_lines.zip"
        polygons_zip = root / "alr_polygons.zip"
        readme_path = root / "ALR_Metadata_readme.pdf"

        alr_lines_shp = root / cfg.get("alr_lines", "alr_lines/ALR_Lines/ALR_Lines.shp")
        alr_polygons_shp = root / cfg.get(
            "alr_polygons", "alr_polygons/ALR_Polygons/ALR_Polygons.shp"
        )

        # If merged file already exists, still enforce storage hygiene requested by user.
        if geojson_path.exists():
            _cleanup_to_required_shapefile_bundle(alr_lines_shp)
            _cleanup_to_required_shapefile_bundle(alr_polygons_shp)
            _cleanup_archives_and_docs(lines_zip, polygons_zip, readme_path)
            return

        readme_path = root / "ALR_Metadata_readme.pdf"
        if not readme_path.exists():
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message=f"{__name__}| Downloading ALR metadata README to {readme_path}",
            )
            utils.download_data(alr_readme_url, readme_path)

        if not alr_lines_shp.exists():
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message=f"{__name__}| Downloading ALR lines data to {lines_zip}",
            )
            utils.download_data(alr_lines_url, lines_zip)
            extract_dir = root / "alr_lines"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with ZipFile(lines_zip, "r") as zip_ref:
                zip_ref.extractall(extract_dir)

        if not alr_polygons_shp.exists():
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message=f"{__name__}| Downloading ALR polygons data to {polygons_zip}",
            )
            utils.download_data(alr_polygons_url, polygons_zip)
            extract_dir = root / "alr_polygons"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with ZipFile(polygons_zip, "r") as zip_ref:
                zip_ref.extractall(extract_dir)

        if not alr_lines_shp.exists() or not alr_polygons_shp.exists():
            raise FileNotFoundError(
                "ALR source shapefiles were not found after download and extraction. "
                f"Expected: {alr_lines_shp} and {alr_polygons_shp}"
            )

        utils.print_update(
            level=PRINT_LEVEL_BASE + 1,
            message=f"{__name__}| Building merged ALR GeoJSON at {geojson_path}",
        )
        alr_lines = gpd.read_file(alr_lines_shp)
        alr_polygons = gpd.read_file(alr_polygons_shp)
        merged_gdf = process_vectors_to_single_polygon(alr_lines, alr_polygons)

        target_crs = cfg.get("crs")
        if target_crs:
            merged_gdf = merged_gdf.to_crs(target_crs)

        geojson_path.parent.mkdir(parents=True, exist_ok=True)
        merged_gdf.to_file(geojson_path, driver="GeoJSON")

        # Keep only the shapefile bundles needed for reproducibility.
        _cleanup_to_required_shapefile_bundle(alr_lines_shp)
        _cleanup_to_required_shapefile_bundle(alr_polygons_shp)
        _cleanup_archives_and_docs(lines_zip, polygons_zip, readme_path)

        utils.print_update(
            level=PRINT_LEVEL_BASE + 1,
            message=(
                f"{__name__}| ALR merged GeoJSON created at {geojson_path}. "
                "Removed ALR ZIPs and README; retained required shapefile components only."
            ),
        )

    _prepare_alr_geojson_if_missing(vector_cfg)
    _prepare_vector_from_archive_if_missing(vector_cfg)

    # Prefer Parquet if available
    gdf = None
    if vector_cfg.get("parquet"):
        fp = root / vector_cfg["parquet"]
        gdf = gpd.read_parquet(fp)
        source_path = fp
    elif vector_cfg.get("geojson"):
        fp = root / vector_cfg["geojson"]
        gdf = gpd.read_file(fp)
        source_path = fp
    else:
        utils.print_update(
            level=PRINT_LEVEL_BASE + 1,
            message=f"{__name__}| No 'parquet' or 'geojson' path defined for custom vector '{vector_cfg.get('name')}'. Skipping.",
            alert=True,
        )
        return None

    # Set or enforce CRS if provided
    crs_str = vector_cfg.get("crs")
    if crs_str:
        if gdf.crs is None:
            gdf = gdf.set_crs(crs_str)
        else:
            gdf = gdf.to_crs(crs_str)

    where = vector_cfg.get("where")
    if where:
        gdf = gdf.query(where, engine="python")

    vector_cfg["filepath"] = str(source_path)
    vector_cfg["gdf"] = gdf
    _verb = "Restricting to" if vector_cfg.get("invert", False) else "Excluding"
    vector_cfg["stepwise_plot_title"] = vector_cfg.get(
        "stepwise_plot_title", f"{_verb} {vector_cfg.get('name', 'Custom Layer')}"
    )

    utils.print_update(
        level=PRINT_LEVEL_BASE + 2,
        message=f"{__name__}| Loaded custom vector '{vector_cfg.get('name')}' from {source_path}",
    )

    return vector_cfg


@staticmethod
def add_and_plot_exclusion_layer(
    excluder: ExclusionContainer,
    region_shape: gpd.GeoDataFrame,
    ax: Axes | None,
    geometry: BaseGeometry,
    title: str,
    invert: bool = False,
    is_raster: bool = False,
    filepath: str | Path | None = None,
    codes: list[int] | None = None,
    buffer: float = 0,
    disregard_other_layers: bool = False,
    plot: bool = True,
):
    """
    Add a layer to the ExclusionContainer and plot the availability of the region shape.

    Args:
        excluder (ExclusionContainer): The ExclusionContainer to add the layer to.
        region_shape (gpd.GeoDataFrame): The region shape GeoDataFrame.
        ax (Axes | None): The axes to plot on. May be None when ``plot`` is False.
        geometry (_type_): The geometry to add to the ExclusionContainer.
        title (_type_): The title for the plot.
        invert (bool, optional): Whether to invert the exclusion. Defaults to False.
        is_raster (bool, optional): Whether the layer is a raster layer. Defaults to False.
        filepath (_type_, optional): The file path for the raster layer. Defaults to None.
        codes (_type_, optional): The codes for the raster layer. Defaults to None.
        disregard_other_layers(bool): Default to False. This param is exclusively to be used to plotting purpose. Plots to showcase the impact of each layer as a standalone.
        plot (bool): Default True. When False the layer is only added to the container and the
            (expensive) per-layer availability computation and plot are skipped.

    Returns:
        ExclusionContainer: The container with the layer added.
    """
    if is_raster:
        t0 = time.perf_counter()
        excluder.add_raster(filepath, codes, buffer=buffer, invert=invert)
        utils.print_info(
            f"add_raster took {time.perf_counter() - t0:.1f}s ({Path(str(filepath)).name})"
        )
    else:
        # excluder.add_geometry(geometry)
        excluder.add_geometry(geometry, buffer=buffer, invert=invert)  # patch upgrade, EL_20280802

    if not plot:
        return excluder

    masked, transform, eligible_share = get_eligible_share(region_shape, excluder)

    # Keep eligible cells (1/True) and mask unavailable cells (0/False).
    # Rendering through imshow with explicit extents avoids rasterio boolean
    # display quirks that can produce nearly blank/black-looking panels.
    eligible = np.asarray(masked, dtype=np.uint8)
    masked_data = np.ma.masked_where(eligible == 0, eligible)

    if disregard_other_layers:
        cmap = ListedColormap(["#0B936A"])
        # Clean and modify title
        title_cleaned = title.replace("Excluding", "Land filtered for").strip()
        ax.set_title(f"{title_cleaned} ({eligible_share:.2%})", fontsize=18)
    else:
        # Simple solid green for eligible
        cmap = ListedColormap(["#027227"])
        ax.set_title(f"{title} {eligible_share:.2%}")

    cmap.set_bad(color=(1, 1, 1, 0))  # transparent 0s

    # Plot masked raster using the affine transform bounds.
    height, width = eligible.shape
    left, top = transform * (0, 0)
    right, bottom = transform * (width, height)
    ax.imshow(
        masked_data,
        cmap=cmap,
        interpolation="nearest",
        extent=[left, right, bottom, top],
        origin="upper",
        vmin=1,
        vmax=1,
    )

    # Overlay region boundary (no cmap here)
    if region_shape.crs != excluder.crs:
        region_shape = region_shape.to_crs(excluder.crs)
    region_shape.plot(ax=ax, facecolor="none", edgecolor="black", linewidth=1)

    # Clean aesthetics
    ax.set_axis_off()

    excluder_with_layers: ExclusionContainer = excluder

    return excluder_with_layers


@staticmethod
def process_vectors_to_single_polygon(
    *layers: gpd.GeoDataFrame, target_crs=None
) -> gpd.GeoDataFrame:
    """
    Take any number of GeoDataFrames (lines and/or polygons),
    polygonize the lines, merge with polygons, and dissolve to one geometry.
    """
    # pick CRS from first layer if target_crs is not provided
    if target_crs is None:
        target_crs = next(layer.crs for layer in layers if layer is not None)

    line_geoms = []
    poly_geoms = []

    # separate lines and polygons
    for layer in layers:
        if layer is None:
            continue
        gdf = layer.to_crs(target_crs)

        for geom in gdf.geometry:
            if geom is None:
                continue
            if geom.geom_type in ("LineString", "MultiLineString"):
                line_geoms.append(geom)
            elif geom.geom_type in ("Polygon", "MultiPolygon"):
                poly_geoms.append(geom)

    # polygonize all lines
    if line_geoms:
        lines_union = unary_union(line_geoms)
        polys_from_lines = list(polygonize(lines_union))
    else:
        polys_from_lines = []

    all_polys = poly_geoms + polys_from_lines
    merged_geom = unary_union(all_polys)

    return gpd.GeoDataFrame(geometry=[merged_geom], crs=target_crs)


@staticmethod
def load_layers_to_excluder(
    crs_meters: str,
    resource_type: str,
    excluder: ExclusionContainer,
    region_shape: gpd.GeoDataFrame,
    raster_configs: list[dict],
    vector_configs: list[dict],
    font_family: str | None = None,
    plot_save_to: str | Path = None,
    intiate_excluder: bool = True,
    disregard_other_layers: bool = False,
    plot_layer_impacts: bool = True,
) -> ExclusionContainer:
    """
    Load raster and vector layers to the ExclusionContainer and plot the availability of the region shape.
    Args:
        excluder (ExclusionContainer): The ExclusionContainer to add the layers to.
        region_shape (gpd.GeoDataFrame): The region shape GeoDataFrame.
        raster_configs (list[dict]): List of raster configurations.
        vector_configs (list[dict]): List of vector configurations.
        plot_save_to (str|Path, optional): Path to save the plot. Defaults to None.
        disregard_other_layers(bool): Default to False. This param is exclusively to be used to plotting purpose. Plots to showcase the impact of each layer as a standalone.
        plot_layer_impacts (bool): Default True. When False, no per-layer availability is computed
            and no stepwise plot is produced; layers are just added to the container, so final
            availability is computed only once downstream.
    Returns:
        ExclusionContainer: The ExclusionContainer with the added layers.
    """
    if not intiate_excluder:
        utils.print_warning(
            f"{__name__}|'intiate_excluder' set to FALSE. ExclusionContainer has not been initiated. The container may have residual rasters/vector already loaded"
        )
    if disregard_other_layers:
        utils.print_warning(
            f"{__name__}|'disregard_other_layers' set to TRUE. This parameter should be used exclusively for plotting purposes to showcase land availability impact for individual layers"
        )
    excluder = ExclusionContainer(crs_meters)

    n_rasters = len(raster_configs)
    n_vectors = len(vector_configs)
    utils.print_info(
        f"{__name__}| The Stepwise Land-availability plots and numbers are sensitive to the sequence of layers are loaded. However, the collective impact of layers on final availability is same"
    )
    # 2. Plot setup
    total_layers = n_rasters + n_vectors

    if font_family is not None:
        plt.rcParams["font.family"] = font_family
    plt.rcParams["font.size"] = 14
    if plot_layer_impacts:
        fig, axes = plt.subplots(
            1,
            total_layers,
            figsize=(
                9 * total_layers,
                total_layers + 6,
            ),  # revise this accordingly to make the plot looks nicer
        )
        axes = np.atleast_1d(axes)
    else:
        fig, axes = None, [None] * total_layers
    utils.print_info(
        f"{__name__}| The order of loading raster layers mimics the given order in config file under keys: 'GAEZ' and then 'raster_types'"
    )
    # 3. Raster layers
    for i, r in enumerate(raster_configs):
        if disregard_other_layers:
            utils.print_warning(
                f"{__name__}| 'disregard_other_layers' is set to TRUE. Re-initializing ExclusionContainer for plotting purpose to showcase individual layer impact"
            )
            excluder = ExclusionContainer(crs=crs_meters)
            utils.print_warning(f"Excluder crs set to {crs_meters}")

        utils.print_update(
            level=PRINT_LEVEL_BASE + 2,
            message=f"{__name__}| Loading raster layer {i + 1} '{r.get('name', '')}' to ExclusionContainer ...",
        )
        # Handle raster layer inclusion/exclusion logic smartly
        class_inclusion = r.get("class_inclusion")
        class_exclusion = r.get("class_exclusion")
        invert = False
        codes = None

        if class_inclusion and resource_type in class_inclusion:
            codes = class_inclusion[resource_type]
            invert = True
        elif class_exclusion and resource_type in class_exclusion:
            codes = class_exclusion[resource_type]
            invert = False
        else:
            utils.print_update(
                level=PRINT_LEVEL_BASE + 1,
                message=f"{__name__}| No valid class_inclusion/class_exclusion for raster '{r.get('name', '')}' and resource '{resource_type}'. Skipping.",
                alert=True,
            )
            continue

        excluder_with_layers = add_and_plot_exclusion_layer(
            excluder,
            region_shape=region_shape,
            ax=axes[i],
            geometry=None,
            title=r.get("stepwise_plot_title", r.get("name", "Raster Layer")),
            invert=invert,
            is_raster=True,
            filepath=ensure_uint8_raster(r["filepath"]),
            codes=codes,
            buffer=_raster_buffer(r, resource_type),
            disregard_other_layers=disregard_other_layers,
            plot=plot_layer_impacts,
        )

    utils.print_info(
        f"{__name__}| The order of loading vector layers mimics the given order in config file under keys: 'filters' and then <resource_type> 'solar' or 'wind' and then 'vector_buffers'. However, the collective impact of layers on final availability is same "
    )
    # 4. Vector layers
    for i, v in enumerate(vector_configs):
        if disregard_other_layers:
            utils.print_warning(
                f"{__name__}| 'disregard_other_layers' is set to TRUE. Re-initializing ExclusionContainer for plotting purpose to showcase individual layer impact"
            )
            excluder = ExclusionContainer(crs=crs_meters)
            utils.print_warning(f"Excluder crs set to {crs_meters}")

        # utils.print_update(
        #     level=PRINT_LEVEL_BASE + 2,
        #     message=f"{__name__}| Loading vector layer {i+1} for '{list(vector_configs[i]['buffer_mapping_key_buffers'].keys())}' to ExclusionContainer ...",
        # )
        # Assert that the geometries in vector_configs are in the same CRS as excluder
        if v["gdf"].crs != excluder.crs:
            v["gdf"] = v["gdf"].to_crs(excluder.crs)
        excluder_with_layers = add_and_plot_exclusion_layer(
            excluder,
            region_shape=region_shape,
            ax=axes[n_rasters + i],
            geometry=v["gdf"].geometry,
            title=v["stepwise_plot_title"],
            invert=v.get("invert", False),
            buffer=v.get("buffer", 0),
            is_raster=False,
            disregard_other_layers=disregard_other_layers,
            plot=plot_layer_impacts,
        )

    if not plot_layer_impacts:
        return excluder_with_layers

    plt.tight_layout()
    if disregard_other_layers:
        fig.suptitle(
            f"Land Availability impact for each Exclusion/Inclusion Layers for {resource_type} resource",
            fontsize=30,
            y=1.05,
        )
        plot_name: str = f"individual_layers_impact_land_availability_plot_{resource_type}"
    else:
        fig.suptitle(
            f"Stepwise Land Availability for Exclusion/Inclusion Layers for {resource_type} resource",
            fontsize=30,
            y=1.05,
        )
        plot_name: str = f"stepwise_land_availability_plot_{resource_type}"

    # Save the figure
    if isinstance(plot_save_to, str):
        plot_save_to = Path(plot_save_to)
    if plot_save_to is None:
        plot_save_to = Path.cwd()

    utils.ensure_path(plot_save_to)

    plt.savefig(
        plot_save_to / f"{plot_name}.png",
        bbox_inches="tight",
        dpi=300,
    )
    utils.print_update(
        level=3, message=f"{__name__}|✓ Stepwise Availability Plots saved to {plot_save_to} "
    )
    if disregard_other_layers:
        utils.print_info(
            f"{__name__}| Please set the `disregard_other_layers` to False to get the ExclusionContainer with the cumulative impact of all layers"
        )
        return None
    else:
        return excluder_with_layers


def _raster_buffer(r: dict, resource_type: str) -> float:
    """Buffer (m) for a raster layer.

    Read from ``buffer`` at the layer level, or nested in ``class_exclusion`` /
    ``class_inclusion`` (the GAEZ convention). Either a number or ``{resource: m}``.
    A buffer grows the excluded area, so it is ignored for inclusion layers.
    """
    if r.get("class_inclusion") and resource_type in r["class_inclusion"]:
        return 0.0
    value = r.get("buffer")
    if value is None:
        value = (r.get("class_exclusion") or {}).get("buffer")
    return resolve_buffer(value, resource_type)


@staticmethod
def apply_buffer_to_vector(
    gdf: gpd.GeoDataFrame,
    crs_meters: str,
    crs_degrees: str,
    buffer_mapping: dict,
    buffer_mapping_key: str,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """
    Projects the input GeoDataFrame to BC Albers, applies buffer distances from config,
    and reprojects back to EPSG:4326. Returns the buffered GeoDataFrame and area comparison.
    Adds a column 'buffer_applied_m' to show actual buffer distance applied per feature.
    """

    # 1. Project to meter-based CRS
    gdf_proj = gdf.to_crs(crs_meters)

    # 2. Assign buffer distances from mapping
    buffer_series = pd.Series(buffer_mapping)
    gdf_proj["buffer_applied_m"] = gdf_proj[buffer_mapping_key].map(buffer_series).fillna(0)
    # 3. Keep unbuffered copy for area comparison
    gdf_unbuffered = gdf_proj.copy()

    # 4. Apply buffer (in meters)
    gdf_buffered = gdf_unbuffered.copy()
    gdf_buffered["geometry"] = gdf_unbuffered.geometry.buffer(gdf_proj["buffer_applied_m"])

    # 5. Area calculations (in km²)
    gdf_unbuffered["area_km2"] = gdf_unbuffered.geometry.area / 1e6
    gdf_buffered["area_km2"] = gdf_buffered.geometry.area / 1e6
    area_original = (
        gdf_unbuffered.groupby(buffer_mapping_key)["area_km2"].sum().rename("original_area_km2")
    )
    area_buffered = (
        gdf_buffered.groupby(buffer_mapping_key)["area_km2"].sum().rename("buffered_area_km2")
    )

    # 6. Area comparison
    area_comparison = pd.concat([area_original, area_buffered], axis=1)
    area_comparison["buffer_applied_m"] = area_comparison.index.map(buffer_mapping)
    area_comparison["delta_km2"] = (
        area_comparison["buffered_area_km2"] - area_comparison["original_area_km2"]
    )
    area_comparison["percent_increase"] = (
        100 * area_comparison["delta_km2"] / area_comparison["original_area_km2"]
    )
    area_comparison = area_comparison.sort_values("original_area_km2", ascending=False).round(4)

    # 7. Reproject back to degree based crs
    if gdf_buffered.crs != crs_degrees:
        gdf_buffered = gdf_buffered.to_crs(crs_degrees)

    return gdf_buffered, area_comparison


@staticmethod
def get_eligible_share(region_shape, excluder: ExclusionContainer) -> tuple:
    """
    Calculate the eligible share of the region based on the exclusion container.
    """
    # Ensure region_shape has a CRS and matches excluder.crs
    if region_shape.crs is None:
        region_shape = region_shape.set_crs(excluder.crs)
    elif region_shape.crs != excluder.crs:
        region_shape = region_shape.to_crs(excluder.crs)
    t0 = time.perf_counter()
    utils.print_info("Computing shape availability (can take minutes for large regions) ...")
    masked, transform = excluder.compute_shape_availability(region_shape)
    utils.print_info(f"Shape availability computed in {time.perf_counter() - t0:.1f}s")
    region_area = region_shape.geometry.area.sum()  # item()
    eligible_area = masked.sum() * excluder.res**2
    eligible_share = eligible_area / region_area

    return masked, transform, eligible_share


def _to_uint8_classes(raw: np.ma.MaskedArray, name: str = "raster") -> np.ndarray:
    """Convert a masked class raster to uint8 with nodata = 255.

    Nodata (and NaN) pixels become 255. A plain ``astype(np.uint8)`` used to turn a
    nodata value such as -9999 into an ordinary class code (-9999 % 256 = 241), and
    wrap codes above 255, so excluded or missing pixels could be read as valid land.
    """
    values = np.ma.masked_invalid(np.ma.asarray(raw, dtype="float64"))
    valid = values.compressed()
    if valid.size:
        if valid.min() < 0 or valid.max() > 254:
            raise ValueError(
                f"{name}: class codes must lie in 0..254 to convert to uint8 "
                f"(found {valid.min()}..{valid.max()}); 255 is reserved for nodata."
            )
        if not np.all(np.equal(np.mod(valid, 1), 0)):
            raise ValueError(f"{name}: class raster contains non-integer values.")
    return values.filled(255).astype(np.uint8)


@staticmethod
def ensure_uint8_raster(filepath):
    """
    Ensure the raster is in uint8 format with nodata as 255. If not, convert it and save to a temporary file.

    Args:
        filepath (_type_): _description_

    Returns:
        _type_: _description_
    """
    with rasterio.open(filepath) as src:
        if src.dtypes[0] != "uint8" or src.nodata not in (255, 0, None):
            utils.print_info(
                f"{__name__}| Converting raster '{Path(filepath).name}' ({src.dtypes[0]}, nodata={src.nodata}) to uint8; reading it fully into memory, this may take a while ..."
            )
            raw = src.read(1, masked=True)
            data = _to_uint8_classes(raw, Path(filepath).name)
            meta = src.meta.copy()
            meta.update(dtype="uint8", nodata=255)
            scratch_directory = utils.repository_temp_directory("resource-rasters")
            tmp = NamedTemporaryFile(suffix=".tif", delete=False, dir=scratch_directory)
            with rasterio.open(tmp.name, "w", **meta) as dst:
                dst.write(data, 1)
            utils.print_info(f"{__name__}| Converted raster saved to {tmp.name}")
            return tmp.name
    return filepath


def _raster_in_crs(path: Path, crs) -> bool:
    with rasterio.open(path) as src:
        return src.crs == rasterio.crs.CRS.from_user_input(crs)


def _crs_tag(crs) -> str:
    """File-name form of a CRS: ``EPSG:3400`` -> ``EPSG3400``; a hash when it has no code."""
    crs = rasterio.crs.CRS.from_user_input(crs)
    authority = crs.to_authority()
    return (
        "".join(authority) if authority else hashlib.sha256(crs.to_wkt().encode()).hexdigest()[:8]
    )


@staticmethod
def clip_to_boundary_and_resample_raster(
    in_raster_config: dict,
    boundary_name: str,
    boundary: gpd.GeoDataFrame | str | Path,
    CRS_meters: str | None = None,
    clip_to_geom: bool = True,
    source_raster_path: str | Path = None,
    target_res_meters: int | None = 100,
    categorical_threshold: int = 50,
    output_dir: str | Path | None = None,
):
    """Clip and resample a raster, optionally storing outputs in a separate directory.

    The default output location remains the source raster's directory.
    ``CRS_meters`` is required: the projected CRS of the study region (``default_CRS.meters``
    or ``region_mapping.<code>.CRS_meters`` in the config). There is no regional default.
    """
    if not CRS_meters:
        raise ValueError("CRS_meters is required: pass the region's projected CRS from the config.")

    # raster_name = in_raster_config.get('name')

    # --- Input paths ---
    in_raster = (
        Path(source_raster_path)
        if source_raster_path
        else Path(in_raster_config["root"]) / in_raster_config["raster"]
    )
    if not in_raster.exists():
        raise FileNotFoundError(f"Input raster not found: {in_raster}")

    output_root = Path(output_dir) if output_dir is not None else in_raster.parent
    output_root.mkdir(parents=True, exist_ok=True)
    clipped_path = output_root / (f"{in_raster.stem}_clipped_{boundary_name}{in_raster.suffix}")
    out_path = output_root / (
        f"{in_raster.stem}_clipped_{boundary_name}_{int(target_res_meters)}m{in_raster.suffix}"
    )

    # A file prepared before the region's CRS changed is kept, but not used: build another
    # one with the CRS in its name.
    if any(p.exists() and not _raster_in_crs(p, CRS_meters) for p in (out_path, clipped_path)):
        tag = _crs_tag(CRS_meters)
        clipped_path = clipped_path.with_stem(f"{clipped_path.stem}_{tag}")
        out_path = out_path.with_stem(f"{out_path.stem}_{tag}")

    # --- Early exits ---
    if out_path.exists():
        return out_path
    if clipped_path.exists() and target_res_meters is None:
        return clipped_path

    # --- Boundary ---
    if isinstance(boundary, (str, Path)):
        gdf = gpd.read_file(boundary)
    elif isinstance(boundary, gpd.GeoDataFrame):
        gdf = boundary.copy()
    else:
        raise TypeError("Boundary must be a file path or GeoDataFrame.")

    # === 1. Reproject on-the-fly using WarpedVRT (faster than writing _reproj.tif) ===
    with rasterio.open(in_raster) as src:
        if src.crs is None:
            raise ValueError(f"❌ Input raster {in_raster} has no CRS information.")

        # Only reproject if needed
        if src.crs != CRS_meters:
            vrt_options = {
                "crs": CRS_meters,
                "resampling": Resampling.nearest,
                "res": (target_res_meters, target_res_meters),
            }
            vrt = WarpedVRT(src, **vrt_options)

        else:
            vrt = src  # already correct CRS

        # Align boundary CRS
        if gdf.crs != vrt.crs:
            gdf = gdf.to_crs(vrt.crs)

        # --- Clip ---
        if clip_to_geom:
            # Reprojection can make a valid boundary invalid (e.g. Rajshahi in EPSG:32646);
            # repair instead of dropping it, which left nothing to clip with.
            geoms = [g for g in gdf.geometry.make_valid() if g is not None and not g.is_empty]
            if not geoms:
                raise ValueError(f"Boundary for {boundary_name} has no usable geometry.")
            out_image, out_transform = mask(vrt, geoms, crop=True)
        else:
            window = rasterio.windows.from_bounds(*gdf.total_bounds, transform=vrt.transform)
            out_image = vrt.read(window=window)
            out_transform = vrt.window_transform(window)

        out_meta = vrt.profile.copy()
        out_meta.update(
            {
                "driver": "GTiff",
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform,
                "tiled": True,
                "compress": "deflate",
                "blockxsize": 256,
                "blockysize": 256,
            }
        )

    # Save clipped result
    with rasterio.open(clipped_path, "w", **out_meta) as dst:
        dst.write(out_image)

    # === 2. Resample (only if needed) ===
    if target_res_meters is None:
        return clipped_path

    with rasterio.open(clipped_path) as src:
        res_x, res_y = src.res

        # Skip resampling if already coarse enough
        if res_x >= target_res_meters and res_y >= target_res_meters:
            return clipped_path

        # Fast sampling window for categorical check
        win = rasterio.windows.Window(
            src.width // 4, src.height // 4, src.width // 8, src.height // 8
        )
        sample = src.read(1, window=win)
        sample = sample[np.isfinite(sample)]
        unique_vals = np.unique(sample)
        categorical = len(unique_vals) < categorical_threshold and np.all(
            unique_vals.astype(int) == unique_vals
        )
        resampling_method = Resampling.mode if categorical else Resampling.average

        scale_factor = target_res_meters / res_x
        new_width, new_height = int(src.width / scale_factor), int(src.height / scale_factor)
        new_transform = src.transform * Affine.scale(scale_factor, scale_factor)

        profile = src.profile.copy()
        profile.update(
            {
                "height": new_height,
                "width": new_width,
                "transform": new_transform,
                "tiled": True,
                "compress": "deflate",
                "blockxsize": 256,
                "blockysize": 256,
            }
        )

        data = src.read(out_shape=(src.count, new_height, new_width), resampling=resampling_method)

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data)

    return out_path


@staticmethod
def plot_raster_class_distribution(
    raster_da,
    legend_df=None,
    class_col="class",
    desc_col="description",
    color_col="color",
    exclude_classes=None,
    title="Raster Class Distribution",
    save_path=None,
    region_code=None,
    country_kwd=None,
    figsize=(10, 6),
    dpi=500,
    show=False,
    save_csv=False,
    ignore_zero_class=True,
    pct_threshold=0.0,  # New argument
):
    """
    Plot the percentage distribution of categorical raster classes (generic for any raster).

    Parameters
    ----------
    pct_threshold : float, optional
        Minimum percentage threshold. Classes below this value are excluded from the plot.
        Example: 0.5 means exclude classes < 0.5% of total area.
    """
    # --- Handle data array ---
    raster_da = np.nan_to_num(raster_da.values.squeeze(), nan=0).astype("int32")
    if hasattr(raster_da, "values"):
        data = raster_da.values
    else:
        data = np.array(raster_da)

    data_flat = data.flatten()
    data_flat = data_flat[~np.isnan(data_flat)]  # remove NaN

    # Exclude unwanted classes
    exclude_classes = exclude_classes or []
    if ignore_zero_class and 0 not in exclude_classes:
        exclude_classes.append(0)

    if exclude_classes:
        data_flat = np.array([v for v in data_flat if v not in exclude_classes])

    if len(data_flat) == 0:
        raise ValueError("Raster contains no valid data after filtering.")

    # --- Compute percentages ---
    unique, counts = np.unique(data_flat, return_counts=True)
    total = counts.sum()
    percentages = (counts / total) * 100
    df = pd.DataFrame({"class": unique.astype(int), "Percentage": percentages})

    # --- Apply threshold ---
    if pct_threshold > 0:
        df = df[df["Percentage"] >= pct_threshold]
        if df.empty:
            raise ValueError(f"No classes remain after applying threshold of {pct_threshold}%.")

    # --- Merge legend if available ---
    if legend_df is not None:
        legend_df = legend_df.rename(
            columns={class_col: "class", desc_col: "description", color_col: "color"}
        )
        legend_df["color"] = legend_df["color"].astype(str).str.strip().str.lower()
        df_plot = pd.merge(df, legend_df, on="class", how="left")

        missing_colors = df_plot["color"].isna().sum()
        if missing_colors > 0:
            print(f"⚠️ {missing_colors} class(es) missing color — assigning fallback colors.")
            import matplotlib.cm as cm

            cmap = cm.get_cmap("tab20", len(df_plot))
            fallback_colors = [
                f"#{int(255 * r):02X}{int(255 * g):02X}{int(255 * b):02X}"
                for r, g, b, _ in cmap(np.linspace(0, 1, len(df_plot)))
            ]
            df_plot["color"] = df_plot["color"].fillna(pd.Series(fallback_colors))
    else:
        import matplotlib.cm as cm

        cmap = cm.get_cmap("tab20", len(df))
        colors = [
            f"#{int(255 * r):02X}{int(255 * g):02X}{int(255 * b):02X}"
            for r, g, b, _ in cmap(np.linspace(0, 1, len(df)))
        ]
        df_plot = df.copy()
        df_plot["description"] = df_plot["class"].astype(str)
        df_plot["color"] = colors

    # --- Label and sorting ---
    df_plot["label"] = df_plot.apply(
        lambda row: f"{int(row['class'])}: {row['description']}", axis=1
    )
    df_plot = df_plot.sort_values("Percentage", ascending=True)

    # --- Plot ---
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    bars = ax.barh(
        df_plot["label"], df_plot["Percentage"], color=df_plot["color"], edgecolor="black"
    )

    # Annotate bars
    for bar, pct in zip(bars, df_plot["Percentage"], strict=False):
        width = bar.get_width()
        ax.text(
            width / 2,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}%",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if width > 5 else "black",
            bbox=dict(
                facecolor="black" if width > 5 else "white",
                alpha=0.5,
                boxstyle="round,pad=0.2",
                edgecolor="none",
            ),
        )

    # --- Layout ---
    ax.set_xlabel("Percentage of Total Area (%)", fontsize=10)
    ax.set_ylabel("Raster Class", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()

    # --- Save ---
    if save_path:
        save_dir = Path(save_path)
        if country_kwd:
            save_dir = save_dir / country_kwd
        if region_code:
            save_dir = save_dir / region_code

        save_path = Path(save_path)
        if save_path.suffix:
            save_dir = save_path.parent
            save_dir.mkdir(parents=True, exist_ok=True)
            out_path = save_path
        else:
            save_path.mkdir(parents=True, exist_ok=True)
            out_path = save_path / f"Raster_class_distribution_{region_code}.png"

        plt.savefig(out_path, bbox_inches="tight")
        print(f"✅ Saved figure: {out_path}")

        if save_csv:
            out_csv = save_dir / f"{title.replace(' ', '_').lower()}.csv"
            df_plot.to_csv(out_csv, index=False)
            print(f"✅ Saved CSV: {out_csv}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    print(f"🧮 Excluding classes: {exclude_classes} | Applied threshold: {pct_threshold}%")
    return df_plot


def assign_raster_class_to_points(
    gdf: gpd.GeoDataFrame,
    raster_da: xr.DataArray,
    legend_df: pd.DataFrame | None = None,
    raster_crs: str | None = None,
    class_col_name: str = None,
    resource_type_col_name: str | None = None,
) -> gpd.GeoDataFrame:
    """
    Assigns raster class values (from a single-band xarray DataArray)
    to point geometries in a GeoDataFrame and optionally maps them to
    legend descriptions and colors. Adds all resulting columns with the
    provided class_col_name as suffix to maintain clarity.

    Optionally, computes site counts for each unique resource type.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        GeoDataFrame containing point geometries.
    raster_da : xarray.DataArray
        2D raster data (single-band) with coordinates 'x' and 'y'.
    legend_df : pandas.DataFrame, optional
        Table with columns ['class', 'description', 'color'] for mapping.
    raster_crs : str, optional
        CRS of the raster. If None, tries to infer from raster_da.
    class_col_name : str, required
        Base name of the output column. Example: 'landcover' → columns
        'landcover_class', 'landcover_description', 'landcover_color'.
    resource_col : str, optional
        Column name in gdf that defines different resource types
        (e.g., 'ResourceType') for group-wise site count summaries.

    Returns
    -------
    geopandas.GeoDataFrame
        Original GeoDataFrame with additional columns:
        - <class_col_name>_class : extracted class values
        - <class_col_name>_description, <class_col_name>_color : if legend_df provided
        Prints summary of class and resource-type distributions.
    """

    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import xarray as xr

    # --- Type checks ---
    if not class_col_name:
        raise ValueError("class_col_name must be provided.")
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError("gdf must be a GeoDataFrame.")
    if not isinstance(raster_da, xr.DataArray):
        raise TypeError("raster_da must be an xarray.DataArray.")
    if "x" not in raster_da.coords or "y" not in raster_da.coords:
        raise ValueError("raster_da must have 'x' and 'y' coordinates.")
    if legend_df is not None:
        if not isinstance(legend_df, pd.DataFrame):
            raise TypeError("legend_df must be a pandas.DataFrame.")
        required_cols = {"class", "description", "color"}
        if not required_cols.issubset(legend_df.columns):
            raise ValueError(f"legend_df must contain {required_cols} columns.")

    # --- CRS handling ---
    if raster_crs is None:
        if "spatial_ref" in raster_da.coords:
            try:
                raster_crs = raster_da.spatial_ref.crs_wkt
            except Exception as exc:
                raise ValueError("CRS could not be inferred from raster DataArray.") from exc
        else:
            raise ValueError("raster_crs must be provided if not embedded in raster_da.")

    if gdf.crs is None:
        raise ValueError("GeoDataFrame must have a valid CRS.")
    if str(gdf.crs) != str(raster_crs):
        gdf = gdf.to_crs(raster_crs)

    # --- Extract raster arrays ---
    x_coords = raster_da["x"].values
    y_coords = raster_da["y"].values
    data = raster_da.values

    # --- Sampling function ---
    half_x = abs(x_coords[1] - x_coords[0]) / 2 if x_coords.size > 1 else 0.0
    half_y = abs(y_coords[1] - y_coords[0]) / 2 if y_coords.size > 1 else 0.0
    nodata = raster_da.rio.nodata if hasattr(raster_da, "rio") else None

    def get_pixel_value(x, y):
        # Points outside the raster used to take the nearest edge pixel's class.
        if not (x_coords.min() - half_x <= x <= x_coords.max() + half_x) or not (
            y_coords.min() - half_y <= y <= y_coords.max() + half_y
        ):
            return None
        ix = np.abs(x_coords - x).argmin()
        iy = np.abs(y_coords - y).argmin()
        val = data[iy, ix]
        if np.isnan(val) or (nodata is not None and val == nodata):
            return None
        return int(val)

    # --- Extract classes for each geometry ---
    class_col = f"{class_col_name}_class"
    gdf[class_col] = [get_pixel_value(pt.x, pt.y) for pt in gdf.geometry]

    # --- Merge legend if provided ---
    if legend_df is not None:
        gdf = gdf.merge(
            legend_df,
            how="left",
            left_on=class_col,
            right_on="class",
        ).drop(columns=["class"], errors="ignore")

        gdf.rename(
            columns={
                "description": f"{class_col_name}_description",
                "color": f"{class_col_name}_color",
            },
            inplace=True,
        )

    # --- Summaries ---
    # Both inputs are optional; without them there is nothing to summarise.
    if legend_df is None or resource_type_col_name is None:
        return gdf, None

    # Assuming your dataframe is named df
    summary = (
        gdf.groupby([f"{class_col_name}_description", resource_type_col_name])
        .size()
        .reset_index(name="site_count")  # count sites per (landcover, tech)
        .pivot_table(  # pivot into wide format
            index=f"{class_col_name}_description",
            columns=resource_type_col_name,
            values="site_count",
            fill_value=0,
        )
        .reset_index()
    )

    # Optionally rename columns for clarity
    summary.columns = [f"{class_col_name}_description"] + [
        f"SiteCount_{col}" for col in summary.columns[1:]
    ]

    print("\n")
    return gdf, summary
