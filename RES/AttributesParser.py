"""
# Key Changes and Benefits over v1
    The @dataclass decorator simplifies class creation and automatically generates the __init__, __repr__, and other methods.

## Field Initialization:
    Attributes that require processing during initialization (like reading configurations) are defined with init=False and processed in the __post_init__ method.

## Default Values:
    The resource_type has a default value specified directly in the field declaration, which simplifies the __init__ method.

## Type Annotations:
    Type hints enhance code readability and help with type checking tools.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict
import RES.utility as utils

import yaml


@dataclass
class AttributesParser:
    """Configuration parser and attribute manager for RESource renewable energy analysis framework.
    
    Centralized configuration management system that loads, validates, and provides structured
    access to user configuration parameters for renewable energy resource assessment workflows.
    Handles region-specific settings, coordinate reference systems, data paths, and processing
    parameters across different analysis modules.
    
    The parser supports multi-country and sub-national analysis configurations, automatically
    setting up data storage paths, coordinate systems, and region-specific parameters based
    on user-provided configuration files.
    
    Attributes:
        config_file_path (Path): Path to the main YAML configuration file
        region_short_code (str): Two-letter region identifier (e.g., 'BC', 'ON')
        resource_type (str): Type of renewable resource ('solar', 'wind', 'bess')
        config (Dict[str, dict]): Complete loaded configuration dictionary
        store (Path): HDF5 data store file path for processed results
        country (str): Country name extracted from configuration
        crs_d (str): Coordinate reference system for degree-based operations
        crs_m (str): Coordinate reference system for meter-based operations
        results_save_to (Path): Directory path for saving analysis results
        vis_root (Path): Directory path for visualization outputs
        
    Examples:
        >>> parser = AttributesParser(
        ...     config_file_path=Path('config/config_CAN.yaml'),
        ...     region_short_code='BC',
        ...     resource_type='solar'
        ... )
        >>> solar_config = parser.get_resource_disaggregation_config()
        >>> cutout_params = parser.get_cutout_config()
        >>> atb_settings = parser.get_atb_config()
        
    Raises:
        ValueError: If region_short_code is None or invalid
        FileNotFoundError: If configuration file cannot be found
        yaml.YAMLError: If configuration file contains invalid YAML syntax
    """
    # Attributes that are required as Args.
    
    config_file_path: Path = field(default=None)
    region_short_code: str = field(default=None)
    resource_type: str = field(default=None)
    
    def __post_init__(self):
        """Initialize configuration parser and set up analysis environment.
        
        Performs complete configuration loading, validation, and environment setup
        including region validation, coordinate system configuration, data storage
        paths, and analysis-specific parameters. Automatically called after
        dataclass initialization.
        
        Raises:
            ValueError: If region_short_code is None or not found in configuration
            FileNotFoundError: If configuration file cannot be accessed
            KeyError: If required configuration sections are missing
            
        Side Effects:
            - Loads and validates complete configuration from YAML file
            - Creates necessary directory structures for data storage and results
            - Sets up HDF5 data store with region and run-specific naming
            - Validates region code against available mappings
            - Configures coordinate reference systems for spatial operations
        """
        self.site_index='cell'


        # Convert region_short_code to uppercase to handle user types regarding case-sensitive letter inputs.
        if self.region_short_code is not None:
            self.region_short_code = self.region_short_code.upper()
        else:
            raise ValueError("region_short_code is required and cannot be None")
        
        # Load the user configuration master file by using the method
        self.config:Dict[str,dict] = self.load_config(self.config_file_path)
        self.disaggregation_config:Dict[str,dict] = self.config.get('capacity_disaggregation','')
        self.resource_disaggregation_config=self.get_resource_disaggregation_config()
        self.region_code_validity=self.is_region_code_valid()
        self.sub_national_unit_tag=self.get_gadm_config().get('datafield_mapping', {}).get('NAME_1', 'NAME_1')
        self.multi_country_flag = self.get_multi_country_flag  # This will set the multi_country_flag based on the config file.
        self.RUN_ID=self.get_RUN_ID() 
        self.country=self.get_country()
        self.country_kwd=self.country.replace(' ','')
        self.results_save_to=self.get_results_save_to_path()


        # Define the store file path and filename
        self.store = Path(f"data/store/resources_{self.country.replace(' ', '')}_{self.region_short_code}_{self.RUN_ID}.h5")
        self.store.parent.mkdir(parents=True, exist_ok=True)
        self.default_crs_cfg:dict=self.config.get('default_CRS',None)
        self.crs_d,self.crs_m=self.get_CRS()
        self.vis_root=self.get_vis_dir()
    
    def get_CRS(self):
        """Retrieve coordinate reference systems for spatial data processing.
        
        Determines appropriate coordinate reference systems for both degree-based
        (geographic) and meter-based (projected) spatial operations. Prioritizes
        region-specific CRS settings when available, falling back to configured
        defaults or hardcoded fallbacks for robustness.
        
        The selection hierarchy is:
        1. Region-specific CRS from configuration mapping
        2. Default CRS from global configuration
        3. Fallback CRS (EPSG:4326 for degrees, EPSG:3347 for meters)
        
        Returns:
            tuple[str, str]: Coordinate reference systems as (degrees_CRS, meters_CRS)
                            where degrees_CRS is for geographic operations and
                            meters_CRS is for projected/distance-based operations
        
        Examples:
            >>> parser = AttributesParser(config_file_path=config_path, region_short_code='BC')
            >>> crs_deg, crs_m = parser.get_CRS()
            >>> print(f"Geographic CRS: {crs_deg}, Projected CRS: {crs_m}")
            Geographic CRS: EPSG:4326, Projected CRS: EPSG:3005
        """
        # Load defaults from config
        self.crs_d_default = self.default_crs_cfg.get('degrees') if self.default_crs_cfg else None
        self.crs_m_default = self.default_crs_cfg.get('meters') if self.default_crs_cfg else None

        # If missing, set fallbacks
        if self.crs_d_default is None or self.crs_m_default is None:
            utils.print_warning("Default CRS not fully configured. Using EPSG:4326 for degrees and EPSG:3347 for meters.")
            self.crs_d_default = 'EPSG:4326'
            self.crs_m_default = 'EPSG:3347'
        
        # Check for region-specific CRS in config, else use defaults
        self.crs_d = (self.config.get('region_mapping', {})
                        .get(self.region_short_code, {})
                        .get('CRS_degrees', None))
        if self.crs_d is None:
            self.crs_d = self.crs_d_default
        
        self.crs_m = (self.config.get('region_mapping', {})
                        .get(self.region_short_code, {})
                        .get('CRS_meters', None))
        if self.crs_m is None:
            self.crs_m = self.crs_m_default
        
        return self.crs_d,self.crs_m

        
    def load_config(self, config_file_path):
        """Load and parse YAML configuration file into structured dictionary.
        
        Reads the main configuration file and converts it into a Python dictionary
        for structured access to all analysis parameters, data sources, and 
        processing settings.
        
        Args:
            config_file_path (Path): Path to the YAML configuration file
            
        Returns:
            dict: Complete configuration dictionary with nested structure
                  containing all analysis parameters and settings
        
        Raises:
            FileNotFoundError: If configuration file path is invalid
            yaml.YAMLError: If YAML file contains syntax errors
            PermissionError: If file cannot be read due to permissions
        """
        with open(config_file_path, 'r') as file:
            data = yaml.safe_load(file)
        return data
    
    def get_results_save_to_path(self):
        """Generate standardized results directory path for analysis outputs.
        
        Creates a hierarchical directory structure for organizing analysis results
        based on country, region, and run ID. Ensures consistent file organization
        across different analysis scenarios and regions.
        
        Returns:
            Path: Directory path following structure 'results/{country}/{region}/{run_id}'
                  with directories created if they don't exist
                  
        Examples:
            >>> parser.country_kwd = 'Canada'
            >>> parser.region_short_code = 'BC'  
            >>> parser.RUN_ID = 'baseline_2024'
            >>> path = parser.get_results_save_to_path()
            >>> print(path)
            results/Canada/BC/baseline_2024
        """
        results_save_to=utils.ensure_path(f"results/{self.country_kwd}/{self.region_short_code}/{self.RUN_ID}")
        
        return results_save_to
    
    @property
    def get_multi_country_flag(self) -> bool:
        """Determine if analysis covers multiple countries or sub-national regions.
        
        Indicates the geographic scope of the analysis to configure appropriate
        data handling, administrative boundaries, and regional processing logic.
        
        Returns:
            bool: True if analysis spans multiple countries (regions are nations),
                  False if analysis is within single country (regions are sub-national)
                  
        Examples:
            >>> # For Western Balkans analysis (multi-country)
            >>> parser.get_multi_country_flag  # Returns True
            >>> # For Canadian provincial analysis (sub-national)  
            >>> parser.get_multi_country_flag  # Returns False
        """
        return self.config.get('multi_country_flag', False)
    
    
    def is_region_code_valid(self) -> bool:
        """Validate region code against configured region mappings.
        
        Verifies that the provided region short code exists in the configuration
        region mapping. If invalid, displays available region codes with their
        full names to help users select correct codes.
        
        Returns:
            bool: True if region code is valid and configured,
                  False if region code is not found in configuration
                  
        Side Effects:
            - Prints error message and available region list if code is invalid
            - Loads region mapping configuration for validation
            
        Examples:
            >>> parser.region_short_code = 'BC'
            >>> parser.is_region_code_valid()  # Returns True
            >>> parser.region_short_code = 'ZZ' 
            >>> parser.is_region_code_valid()  # Returns False, prints available codes
        """
        self.region_mapping=self.get_region_mapping()
        
        if self.region_short_code not in self.region_mapping:
            print(f"!!! ERROR !!! \nRecheck the region code.\n{60 * '_'}")
            print("\nPlease provide a CANADIAN region CODE (2 letters) from the following list: \n ")
            # display(self.region_mapping.keys())
            for key, value in self.region_mapping.items():
                # Assuming you want to show the first item in the value (e.g., the first name or detail)
                name = value.get('name', 'N/A')  # Change 'name' to the actual key you want to display
                print(f"• {key}: {name}")
            return False  # Exit the function if the region code is invalid
        else:
            return True

    def get_RUN_ID(self) -> str:
        """Extract unique run identifier for analysis scenario tracking.
        
        Retrieves the run ID from scenario configuration to uniquely identify
        analysis runs. Essential for organizing outputs, comparing scenarios,
        and maintaining analysis provenance across multiple parameter variations.
        
        Returns:
            str: Unique run identifier from scenario configuration
            
        Raises:
            KeyError: If 'Scenario' or 'run_id' keys are missing from configuration
            
        Examples:
            >>> # Configuration contains: Scenario: {run_id: 'baseline_2024'}
            >>> parser.get_RUN_ID()
            'baseline_2024'
        """
        return self.config.get('Scenario').get('run_id')
    
    def load_snapshot(self) -> tuple:
        """Extract temporal snapshot boundaries for climate data cutout.
        
        Retrieves start and end dates for climate data extraction from ERA5 or
        other meteorological datasets. Defines the temporal scope for renewable
        energy resource assessment and capacity factor calculations.
        
        Returns:
            tuple[str, str]: Start and end dates as (start_date, end_date)
                            formatted according to cutout configuration
                            
        Examples:
            >>> parser.load_snapshot()
            ('2019-01-01', '2019-12-31')
        """
        start_date = self.config.get('cutout', {}).get('snapshots', {}).get('start', [[]])[0]
        end_date = self.config.get('cutout', {}).get('snapshots', {}).get('end', [[]])[0]
        return start_date, end_date
    
    def get_conserved_lands_CAN_args(self) -> dict:
        """Generate arguments for Canadian conservation lands data processing.
        
        Provides configuration parameters specifically for accessing and processing
        Canadian Protected and Conserved Areas Database (CPCAD) when analyzing
        land use constraints for renewable energy development in Canada.
        
        Returns:
            dict: Configuration arguments for conservation lands processing with keys:
                  - config_file_path: Path to configuration file
                  - region_short_code: Canadian region identifier  
                  - resource_type: Renewable resource type
            None: If country is not Canada (conservation data not available)
            
        Examples:
            >>> # For Canadian analysis
            >>> args = parser.get_conserved_lands_CAN_args()
            >>> print(args)
            {'config_file_path': Path('config.yaml'), 'region_short_code': 'BC', 'resource_type': 'solar'}
        """
        if self.country=='Canada':
            return {
            "config_file_path": self.config_file_path,
            "region_short_code": self.region_short_code,
            "resource_type": self.resource_type
            }
        else:
            print("Conservation Lands data supply chain is configured for Canada only")
            return None

    @property
    def default_font_size(self):
        return 14

    @property
    def default_font_family(self):
       return 'serif'

# Methods for dynamically fetching data from the config

    def get_region_mapping(self) -> Dict[str, dict]:
        """Retrieve complete region mapping configuration.
        
        Returns:
            Dict[str, dict]: Region mapping containing region codes, names,
                            coordinate systems, and regional parameters
        """
        return self.config.get('region_mapping', {})
    
    def get_region_name(self) -> str:
        """Retrieve full region name for the configured region code.
        
        Returns:
            str: Complete region name corresponding to the region short code
        """
        return self.config.get('region_mapping', {}).get(self.region_short_code,{}).get('name',{})

    def get_resource_disaggregation_config(self) -> Dict[str, dict]:
        """Retrieve resource-specific capacity disaggregation configuration.
        
        Extracts configuration parameters for technology-specific capacity modeling
        including turbine specifications, land use intensities, cost data paths,
        and performance characteristics for the specified resource type.
        
        Returns:
            Dict[str, dict]: Resource-specific configuration containing:
                            - Technology specifications (turbine types, panel specs)
                            - Land use intensity factors
                            - Cost data file paths  
                            - Performance parameters
                            - Regional adjustments
            Empty dict if resource type is None or not configured
            
        Examples:
            >>> parser.resource_type = 'solar'
            >>> config = parser.get_resource_disaggregation_config()
            >>> print(config.keys())
            dict_keys(['NREL_ATB_type', 'landuse_intensity', 'cost_data'])
        """
       # Access 'capacity_disaggregation' and then the specific resource type (e.g., 'solar' or 'wind')
    
        return self.config.get('capacity_disaggregation', {}).get(self.resource_type, {})
    
    def get_vis_dir(self) -> Path:
        """Generate standardized visualization output directory path.
        
        Creates hierarchical directory structure for organizing visualization outputs
        including maps, plots, and interactive charts. Organizes by country, region,
        run ID, and resource type for systematic file management.
        
        Returns:
            Path: Directory path for visualization outputs following structure:
                  'vis/{country}/{region}/{run_id}/{resource_type}' or
                  'vis/{country}/{region}/{run_id}/misc/{region}' if no resource type
                  
        Side Effects:
            - Creates directory structure if it doesn't exist
            
        Examples:
            >>> parser.country_kwd = 'Canada'
            >>> parser.region_short_code = 'BC'
            >>> parser.RUN_ID = 'baseline_2024'  
            >>> parser.resource_type = 'solar'
            >>> path = parser.get_vis_dir()
            >>> print(path)
            vis/Canada/BC/baseline_2024/solar
        """
        vis_path = Path(
            f"vis/{self.country_kwd}/{self.region_short_code}/{self.RUN_ID}/"
            f"{self.resource_type if self.resource_type else f'misc/{self.region_short_code}'}"
        )

        utils.ensure_path(vis_path)
        return vis_path
    
    def get_CLC_raster_config(self) -> Dict[str, dict]:
        """Retrieve CORINE Land Cover dataset configuration parameters.
        
        Returns:
            Dict[str, dict]: CORINE configuration including data sources,
                            legend mappings, and processing parameters
        """
        return self.config.get('CORINE', {})

    def get_gaez_data_config(self) -> Dict[str, dict]:
        """Retrieve Global Agro-Ecological Zones (GAEZ) dataset configuration.
        
        Returns:
            Dict[str, dict]: GAEZ configuration including data sources,
                            slope categories, and agricultural suitability parameters
        """
        return self.config.get('GAEZ', {})

    def get_atb_config(self) -> Dict[str, dict]:
        """Retrieve NREL Annual Technology Baseline (ATB) configuration parameters.
        
        Returns:
            Dict[str, dict]: ATB configuration including data source URLs,
                            local file paths, and cost processing parameters
        """
        return self.config.get('NREL', {}).get('ATB', {})
    
    def get_cutout_config(self) -> Dict[str, dict]:
        """Retrieve climate data cutout configuration for meteorological data extraction.
        
        Returns:
            Dict[str, dict]: Cutout configuration including temporal snapshots,
                            spatial boundaries, and ERA5 data parameters
        """
        return self.config.get('cutout', {})
    
    def get_gadm_config(self) -> Dict[str, dict]:
        """Retrieve Global Administrative Areas (GADM) boundary configuration.
        
        Returns:
            Dict[str, dict]: GADM configuration including administrative levels,
                            field mappings, and boundary data sources
        """
        return self.config.get('GADM', {})
    
    def get_country(self) -> str:
        """Extract country name from configuration.
        
        Returns:
            str: Country name for the analysis region
        """
        return self.config.get('country', None)
    
    def get_custom_land_layers(self):
        """Retrieve custom land use layer configuration for specialized constraints.
        
        Returns:
            dict: Custom land layer definitions including exclusion zones,
                  protected areas, and region-specific land use constraints
        """
        return self.config.get('custom_land_layers', {})
    
    def get_osm_config(self):
        """Retrieve OpenStreetMap data configuration for infrastructure mapping.
        
        Returns:
            dict: OSM configuration including data sources, feature queries,
                  and processing parameters for roads, power lines, and other infrastructure
        """
        return self.config['OSM_data']
    
    def get_region_timezone(self):
        """Retrieve timezone configuration for temporal data processing.
        
        Returns:
            str: Timezone identifier for converting UTC climate data to local time
        """
        return self.config['region_mapping'][self.region_short_code]['timezone_convert']
    
    def get_cell_resolution(self):
        """Retrieve spatial grid cell resolution for analysis grid.
        
        Returns:
            dict: Grid resolution parameters for spatial discretization
                  of renewable energy resource assessment
        """
        return self.config.get('grid_cell_resolution',{})
    
    def get_buses_path(self):
        """Generate standardized path for electrical network bus data.
        
        Returns:
            Path: Directory path for processed electrical network data
                  including bus locations and transmission infrastructure
        """
        return utils.ensure_path('data/processed_data/network')
    
    def get_turbines_config(self):
        """Retrieve wind turbine technology specifications.
        
        Returns:
            dict: Turbine configuration including power curves, hub heights,
                  rotor diameters, and NREL ATB technology classifications
        """
        return self.resource_disaggregation_config['turbines']
    
    def get_gwa_config(self):
        """Retrieve Global Wind Atlas (GWA) dataset configuration.
        
        Returns:
            dict: GWA configuration including data sources, wind speed parameters,
                  and processing settings for wind resource mapping
        """
        return self.config.get('GWA',{})
    
    def get_resource_landuse_intensity(self):
        """Retrieve land use intensity factor for renewable energy technology.
        
        Returns:
            float: Land use intensity in MW/km² for the configured resource type,
                   used for capacity calculations and land area requirements
        """
        self.resource_disaggregation_config:dict=self.get_resource_disaggregation_config()
        return self.resource_disaggregation_config['landuse_intensity']
    
    def get_wcss_tolerance(self):
        """Retrieve Within-Cluster Sum of Squares (WCSS) tolerance for clustering analysis.
        
        Returns:
            float: WCSS tolerance threshold for k-means clustering convergence
                   in renewable energy resource clustering. Defaults to 0.01.
        """
        self.resource_disaggregation_config:dict=self.get_resource_disaggregation_config()
        return self.resource_disaggregation_config.get('WCSS_tolerance',0.01)
    
    def get_grid_proximity_km(self):
        """Retrieve transmission grid proximity threshold for renewable energy siting.
        
        Returns:
            float: Maximum distance in kilometers from existing transmission infrastructure
                   for renewable energy project feasibility assessment. Defaults to 100 km.
        """
        return self.config.get('capacity_disaggregation').get('transmission', {}).get('grid_proximity_km', 100)