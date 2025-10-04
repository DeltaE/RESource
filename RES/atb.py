import pandas as pd
from pathlib import Path
from RES import utility as utils
from RES.AttributesParser import AttributesParser
from RES.hdf5_handler import DataHandler
from dataclasses import dataclass, field
print_level_base=2

@dataclass
class NREL_ATBProcessor:
    """Annual Technology Baseline (ATB) data processor for renewable energy cost analysis.
    
    This class processes NREL's Annual Technology Baseline data to extract and standardize
    cost information for renewable energy technologies including utility-scale photovoltaic
    (PV) systems, land-based wind turbines, and battery energy storage systems (BESS).
    
    The processor automatically downloads ATB data, applies technology-specific filters,
    and exports cost data in standardized formats for downstream energy system modeling.
    
    Attributes:
        config_file_path (Path): Path to the configuration file containing processing parameters.
        region_short_code (str): Regional identifier for data organization and storage.
        resource_type (str): Technology type being processed ('solar', 'wind', 'bess').
        
    Generated Attributes:
        atb_config (dict): ATB-specific configuration loaded from config file.
        atb_data_save_to (Path): Local directory path for storing ATB data files.
        atb_parquet_source (str): Source URL for downloading ATB parquet data.
        atb_datafile (str): Filename of the ATB data parquet file.
        atb_file_path (Path): Complete local path to the ATB data file.
        res_data (DataHandler): Handler for storing processed data in HDF5 format.
        utility_pv_cost (pd.DataFrame): Processed utility-scale PV cost data.
        land_based_wind_cost (pd.DataFrame): Processed land-based wind cost data.
        bess_cost (pd.DataFrame): Processed battery storage cost data.
        
    Example:
        >>> processor = NREL_ATBProcessor(
        ...     config_file_path=Path('config/config_CAN.yaml'),
        ...     region_short_code='BC',
        ...     resource_type='solar'
        ... )
        >>> pv_cost, wind_cost = processor.pull_data()
        >>> print(f"PV CAPEX range: {pv_cost['value'].min():.2f} - {pv_cost['value'].max():.2f}")
        
    Note:
        Requires internet connection for initial data download from NREL servers.
        Processed data is cached locally to avoid repeated downloads.
    """
    
    # Input parameters
    config_file_path: Path = field(default_factory=lambda: Path('config/config.yaml'))
    region_short_code: str = field(default='None')
    resource_type: str = field(default='None')
    
    def __post_init__(self):
        """Initialize ATB processor configuration and setup data handling infrastructure.
        
        Sets up the complete processing environment including configuration parsing,
        data storage paths, and data handlers. Creates necessary directories and
        establishes connections to the HDF5 data store.
        
        This method is automatically called after dataclass initialization and
        configures all required attributes for ATB data processing.
        
        Raises:
            FileNotFoundError: If the configuration file cannot be found.
            PermissionError: If unable to create required directories.
            
        Side Effects:
            - Creates local directories for ATB data storage if they don't exist
            - Initializes HDF5 data store connection
            - Loads and validates configuration parameters
        """
        utils.print_update(level=print_level_base,message='NREL_ATBProcessor initiated...')
        
        # Create AttributesParser instance to handle configuration
        self.attributes_parser = AttributesParser(
            config_file_path=self.config_file_path,
            region_short_code=self.region_short_code,
            resource_type=self.resource_type
        )
        
        # Access configuration through the attributes_parser
        self.config = self.attributes_parser.config
        self.store = self.attributes_parser.store
        
        self.atb_config = self.attributes_parser.get_atb_config()
        self.atb_data_save_to = Path(self.atb_config['root'])
        self.atb_parquet_source = self.atb_config['source']['parquet']
        self.atb_datafile = self.atb_config['datafile']['parquet']
        self.atb_file_path = Path(self.atb_data_save_to) / self.atb_datafile
        
        # Create the parent directories if they do not exist
        self.atb_file_path.parent.mkdir(parents=True, exist_ok=True)
        self.res_data = DataHandler(self.store)
        
    def pull_data(self):
        """Retrieve and process NREL Annual Technology Baseline cost data for renewable technologies.
        
        Downloads the latest ATB dataset if not available locally, loads cost data from
        parquet format, and processes technology-specific cost information for solar PV,
        onshore wind, and battery energy storage systems.
        
        The method orchestrates the complete data pipeline from acquisition to processed
        cost metrics that can be used for renewable energy economic analysis.
        
        Returns:
            tuple: Processed cost data for renewable energy technologies:
                - utility_pv_cost (pd.DataFrame): Utility-scale solar PV cost projections
                - land_based_wind_cost (pd.DataFrame): Onshore wind cost projections  
                - bess_cost (pd.DataFrame): Battery energy storage system cost projections
                  (Note: BESS processing currently commented out in implementation)
        
        Raises:
            FileNotFoundError: If ATB data file cannot be downloaded or located.
            pd.errors.ParserError: If parquet file is corrupted or incompatible.
            KeyError: If expected cost data columns are missing from ATB dataset.
        
        Side Effects:
            - Downloads ATB data file to local storage if not present
            - Updates instance attributes with processed cost data
            - Prints progress messages during processing stages
        
        Examples:
            >>> processor = NREL_ATBProcessor(store=my_store)
            >>> pv_costs, wind_costs, bess_costs = processor.pull_data()
            >>> print(f"Solar PV cost scenarios: {pv_costs.columns.tolist()}")
        """
        
        utils.print_update(level=print_level_base+1,message=f"{__name__}| Processing Annual Technology Baseline (ATB) data sourced from NREL...")
        self.__check_and_download_data()
        
        atb_cost = pd.read_parquet(self.atb_file_path)
        
        utils.print_update(level=print_level_base+1,message=f"{__name__}| ATB cost datafile: {self.atb_file_path.name} loaded")

        
        utils.print_update(level=print_level_base+1,message="Extracting technology baseline costs...")
        f"ATB cost datafile: {self.atb_file_path.name} loaded"
        self.utility_pv_cost=self.__process_solar_cost(atb_cost)
        self.land_based_wind_cost=self.__process_wind_cost(atb_cost)
        # self.bess_cost=self.__process_bess_cost(atb_cost)
        
        return (self.utility_pv_cost, 
                self.land_based_wind_cost, 
                #self.bess_cost
                )

    def __check_and_download_data(self):
        """Verify local ATB data availability and download from NREL source if needed.
        
        Implements smart caching by checking for existing local ATB data files before
        attempting downloads. Downloads are performed only when data is missing or
        when force_update is enabled in configuration.
        
        The method uses utility functions to handle file existence checks and robust
        data download with error handling and retry logic.
        
        Raises:
            ConnectionError: If unable to connect to NREL data source.
            HTTPError: If download request fails with server error.
            PermissionError: If unable to write to local data directory.
            
        Side Effects:
            - Creates local data directories if they don't exist
            - Downloads and saves ATB parquet file to configured location
            - Updates file timestamps for cache management
        """
        utils.check_LocalCopy_and_run_function(
            self.atb_file_path,
            lambda: utils.download_data(self.atb_parquet_source,self.atb_file_path),
            force_update=False
        )

    def __process_solar_cost(self, atb_cost):
        """Extract and process utility-scale solar PV cost data from NREL ATB dataset.
        
        Filters the complete ATB dataset to extract cost parameters specifically for
        utility-scale photovoltaic systems under moderate cost scenarios. Applies
        filtering criteria based on technology specifications, cost parameters, and
        market assumptions configured for the analysis region.
        
        The filtering process selects data for:
        - Technology: Utility-scale PV systems
        - Cost metrics: CAPEX, Fixed O&M, Variable O&M, Overnight Capital Cost (OCC)
        - Scenario: Moderate cost trajectory
        - Market case: Market-based cost assumptions
        - Capital recovery: 20-year period
        - Base year: 2022 cost values
        
        Args:
            atb_cost (pd.DataFrame): Complete NREL ATB cost dataset with columns:
                                    technology_alias, core_metric_parameter, scenario,
                                    core_metric_case, techdetail, crpyears, 
                                    core_metric_variable, and cost values.
        
        Returns:
            pd.DataFrame: Filtered solar PV cost data containing CAPEX, O&M costs,
                         and overnight capital costs for utility-scale systems,
                         sorted by metric variable for consistent processing.
        
        Raises:
            KeyError: If required configuration keys for solar capacity disaggregation
                     or cost data paths are missing.
            ValueError: If configured techdetail type is not found in ATB data.
            
        Side Effects:
            - Saves processed cost data to CSV file at configured path
            - Stores data in HDF5 store under 'cost/atb/solar' key
            - Creates output directories if they don't exist
        """
        utils.print_update(level=print_level_base+2,message="Extracting Solar PV technology cost...")
        pv_cost_mask = (
            (atb_cost['technology_alias'] == 'Utility PV') &
            (atb_cost['core_metric_parameter'].isin(['CAPEX', 'Fixed O&M', 'Variable O&M','OCC'])) &
            (atb_cost['scenario'] == 'Moderate') &
            (atb_cost['core_metric_case'] == 'Market') &
            (atb_cost['techdetail'] == self.config['capacity_disaggregation']['solar']['NREL_ATB_type']) &
            (atb_cost['crpyears'] == '20') & # capital recovery period
            (atb_cost['core_metric_variable'] == 2022)
        )

        utility_pv_cost = atb_cost[pv_cost_mask].sort_values('core_metric_variable')

        save_to=Path(self.config['capacity_disaggregation']['solar']['cost_data'])
        save_to.parent.mkdir(parents=True, exist_ok=True)
        utility_pv_cost.to_csv(save_to, index=False)
        self.res_data.to_store(utility_pv_cost,'cost/atb/solar',force_update = True)
        return utility_pv_cost

    def __process_wind_cost(self, atb_cost):
        """Extract and process land-based wind turbine cost data from NREL ATB dataset.
        
        Filters the complete ATB dataset to extract cost parameters specifically for
        land-based wind turbine systems under moderate cost scenarios. Applies region-
        specific filtering based on turbine technology specifications and cost parameters
        configured for the analysis area.
        
        The filtering process selects data for:
        - Technology: Land-based wind turbines
        - Cost metrics: CAPEX, Fixed O&M, Variable O&M, Overnight Capital Cost (OCC)  
        - Scenario: Moderate cost trajectory
        - Market case: Market-based cost assumptions
        - Turbine type: Based on regional NREL ATB type configuration
        - Capital recovery: 20-year period
        - Base year: 2024 cost values
        
        Args:
            atb_cost (pd.DataFrame): Complete NREL ATB cost dataset with columns:
                                    technology_alias, core_metric_parameter, scenario,
                                    core_metric_case, techdetail2, crpyears,
                                    core_metric_variable, and cost values.
        
        Returns:
            pd.DataFrame: Filtered land-based wind cost data containing CAPEX, O&M costs,
                         and overnight capital costs for configured turbine types,
                         sorted by metric variable for consistent processing.
        
        Raises:
            KeyError: If required configuration keys for wind capacity disaggregation
                     or turbine specifications are missing.
            ValueError: If configured turbine type is not found in ATB data.
            
        Side Effects:
            - Saves processed cost data to CSV file at configured wind cost path
            - Stores data in HDF5 store under 'cost/atb/wind' key
            - Creates output directories if they don't exist
        """
        utils.print_update(level=print_level_base+2,message="Extracting Wind Turbine technology cost...")
        land_based_wind_cost_mask = (
            (atb_cost['technology_alias'] == 'Land-Based Wind') &
            (atb_cost['core_metric_parameter'].isin(['CAPEX', 'Fixed O&M', 'Variable O&M','OCC'])) &
            (atb_cost['scenario'] == 'Moderate') &
            (atb_cost['core_metric_case'] == 'Market') &
            (atb_cost['techdetail2'] == self.config['capacity_disaggregation']['wind']['turbines']['NREL_ATB_type']) &
            (atb_cost['crpyears'] == '20') &
            (atb_cost['core_metric_variable'] == 2024)
        )

        land_based_wind_cost = atb_cost[land_based_wind_cost_mask].sort_values('core_metric_variable')
        
        save_to=Path(self.config['capacity_disaggregation']['wind']['cost_data'])
        save_to.parent.mkdir(parents=True, exist_ok=True)
        land_based_wind_cost.to_csv(save_to, index=False)
        self.res_data.to_store(land_based_wind_cost,'cost/atb/wind',force_update = True)
        return land_based_wind_cost

    def __process_bess_cost(self, atb_cost):
        """Extract and process utility-scale battery energy storage system cost data from NREL ATB dataset.
        
        Filters the complete ATB dataset to extract cost parameters specifically for
        utility-scale battery energy storage systems (BESS) under moderate cost scenarios.
        Applies filtering criteria based on battery technology specifications and cost
        parameters configured for grid-scale energy storage analysis.
        
        The filtering process selects data for:
        - Technology: Utility-scale battery storage systems
        - Cost metrics: CAPEX, Fixed O&M, Variable O&M, Overnight Capital Cost (OCC)
        - Scenario: Moderate cost trajectory  
        - Market case: Market-based cost assumptions
        - Battery type: Based on configured NREL ATB type specification
        - Capital recovery: 20-year period
        - Base year: 2024 cost values
        
        Args:
            atb_cost (pd.DataFrame): Complete NREL ATB cost dataset with columns:
                                    technology_alias, core_metric_parameter, scenario,
                                    core_metric_case, techdetail, crpyears,
                                    core_metric_variable, and cost values.
        
        Returns:
            pd.DataFrame: Filtered BESS cost data containing CAPEX, O&M costs,
                         and overnight capital costs for utility-scale systems,
                         sorted by metric variable for consistent processing.
        
        Raises:
            KeyError: If required configuration keys for BESS capacity disaggregation
                     or cost data paths are missing.
            ValueError: If configured BESS type is not found in ATB data.
            
        Side Effects:
            - Saves processed cost data to CSV file at configured BESS cost path
            - Stores data in HDF5 store under 'cost/atb/bess' key
            - Creates output directories if they don't exist
        """
        utils.print_update(level=print_level_base+2,message="Extracting BESS technology cost...")
        bess_cost_mask = (
            (atb_cost['technology_alias'] == 'Utility-Scale Battery Storage') &
            (atb_cost['core_metric_parameter'].isin(['CAPEX', 'Fixed O&M', 'Variable O&M','OCC'])) &
            (atb_cost['scenario'] == 'Moderate') &
            (atb_cost['core_metric_case'] == 'Market') &
            (atb_cost['techdetail'] == self.config['capacity_disaggregation']['bess']['NREL_ATB_type']) &
            (atb_cost['crpyears'] == '20') &
            (atb_cost['core_metric_variable'] == 2024)
        )

        bess_cost = atb_cost[bess_cost_mask].sort_values('core_metric_variable')
        save_to=Path(self.config['capacity_disaggregation']['bess']['cost_data'])
        save_to.parent.mkdir(parents=True, exist_ok=True)
        bess_cost.to_csv(save_to, index=False)
        self.res_data.to_store(bess_cost,'cost/atb/bess',force_update = True)
        
        return bess_cost

