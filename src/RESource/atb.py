from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from RESource import utility as utils
from RESource.AttributesParser import AttributesParser
from RESource.hdf5_handler import DataHandler

print_level_base = 2


# Defaults keep historic behaviour (solar 2022, wind 2024) for configs without the key.
def resolve_cost_year(resource_spec: dict, default: int) -> int:
    """Return the ATB ``core_metric_variable`` (cost year) for one technology.

    Reads ``technology.resource_specs.<tech>.cost_year``; falls back to ``default``.

    Raises:
        ValueError: if the configured value is not an integer year.
    """
    value = resource_spec.get("cost_year", default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"resource_specs.*.cost_year must be an integer year, got {value!r}")
    return value


@dataclass
class NREL_ATBProcessor:
    """
    NREL_ATBProcessor is a class from RESource module, designed to process the Annual Technology Baseline (ATB) data
    sourced from the National Renewable Energy Laboratory (NREL). This class provides methods
    to pull, process, and store cost data for various renewable energy technologies, including
    utility-scale photovoltaic (PV) systems, land-based wind turbines, and battery energy
    storage systems (BESS).

    Attributes:
        config_file_path (Path): Path to the configuration file.
        region_short_code (str): Short code for the region.
        resource_type (str): Type of resource being processed.
        atb_config (dict): Configuration dictionary containing paths and settings for ATB data.
        atb_data_save_to (Path): Path to the directory where ATB data will be saved.
        atb_parquet_source (str): Source URL or path for the ATB Parquet file.
        atb_datafile (str): Name of the ATB data file.
        atb_file_path (Path): Full path to the ATB data file.
        datahandler (DataHandler): Instance of DataHandler for storing processed data.

    Methods:
        __post_init__():
            Initializes the processor by loading configurations, setting up paths,
            and creating necessary directories.
        pull_data():
            Pulls and processes the ATB data, extracting cost data for utility-scale PV,
            land-based wind, and BESS. Returns the processed data as a tuple.
        _check_and_download_data():
            Checks for the existence of the ATB data file locally and downloads it if
            necessary.
        _process_solar_cost(atb_cost):
            Filters and processes solar cost data from the ATB dataset based on specific
            criteria. Saves the processed data to a CSV file and stores it in the data handler.
        _process_wind_cost(atb_cost):
            Filters and processes land-based wind cost data from the ATB dataset based on
            specific criteria. Saves the processed data to a CSV file and stores it in the
            data handler.
        _process_bess_cost(atb_cost):
            Filters and processes battery energy storage system (BESS) cost data from the
            ATB dataset based on specific criteria. Saves the processed data to a CSV file
            and stores it in the data handler.
    """

    # Input parameters
    config_file_path: Path = field(default_factory=lambda: Path("config/config.yaml"))
    region_short_code: str = field(default="None")
    resource_type: str = field(default="None")
    weather_year: int = field(default=2024)

    def __post_init__(self):
        """
        Post-initialization method for setting up ATB-related configurations and paths.

        This method performs the following tasks:
        - Creates an AttributesParser instance to handle configuration loading.
        - Retrieves the ATB configuration using `get_atb_config`.
        - Sets up paths for saving ATB data and accessing ATB parquet files.
        - Ensures that the directory for the ATB data file exists, creating it if necessary.
        - Initializes a `DataHandler` instance with the provided store.

        Attributes initialized:
        - attributes_parser: AttributesParser instance for configuration handling.
        - atb_config: Configuration dictionary for ATB settings.
        - atb_data_save_to: Path object representing the root directory for saving ATB data.
        - atb_parquet_source: Path to the source parquet file as specified in the configuration.
        - atb_datafile: Name of the ATB data parquet file as specified in the configuration.
        - atb_file_path: Full path to the ATB data file.
        - datahandler: Instance of `DataHandler` initialized with the provided store.

        """
        utils.print_update(level=print_level_base, message="NREL_ATBProcessor initiated...")

        # Create AttributesParser instance to handle configuration
        self.attributes_parser = AttributesParser(
            config_file_path=self.config_file_path,
            region_short_code=self.region_short_code,
            resource_type=self.resource_type,
            weather_year=self.weather_year,
        )

        # Access configuration through the attributes_parser
        self.config = self.attributes_parser.config
        self.store = self.attributes_parser.store

        self.atb_config = self.attributes_parser.get_atb_config()
        self.atb_data_save_to = Path(self.atb_config["root"])
        self.atb_parquet_source = self.atb_config["source"]["parquet"]
        self.atb_datafile = self.atb_config["datafile"]["parquet"]
        self.atb_file_path = Path(self.atb_data_save_to) / self.atb_datafile

        # Create the parent directories if they do not exist
        self.atb_file_path.parent.mkdir(parents=True, exist_ok=True)
        self.res_data = DataHandler(self.store)

    def pull_data(self):
        """
        Pulls and processes the Annual Technology Baseline (ATB) data sourced from NREL.

        Jobs:
            - Loads the config file, checks and downloads the required data file (from defined source url in config) if not already available.
            - Reads the ATB cost data from a Parquet file.
            - Processes the ATB cost data to extract -
                - Utility-scale photovoltaic (PV) cost.
                - Land-based wind cost.
                - Battery energy storage system (BESS) cost.

        Returns:
            tuple: A tuple containing the processed cost data for:
                - Utility-scale PV (self.utility_pv_cost)
                - Land-based wind (self.land_based_wind_cost)
                - BESS (self.bess_cost)
        """

        utils.print_update(
            level=print_level_base + 1,
            message=f"{__name__}| Processing Annual Technology Baseline (ATB) data sourced from NREL...",
        )
        self.__check_and_download_data()

        atb_cost = pd.read_parquet(self.atb_file_path)

        utils.print_update(
            level=print_level_base + 1,
            message=f"{__name__}| ATB cost datafile: {self.atb_file_path.name} loaded",
        )

        utils.print_update(
            level=print_level_base + 1, message="Extracting technology baseline costs..."
        )
        f"ATB cost datafile: {self.atb_file_path.name} loaded"
        self.utility_pv_cost = self.__process_solar_cost(atb_cost)
        self.land_based_wind_cost = self.__process_wind_cost(atb_cost)
        # self.bess_cost=self.__process_bess_cost(atb_cost)

        return (
            self.utility_pv_cost,
            self.land_based_wind_cost,
            # self.bess_cost
        )

    def __check_and_download_data(self):
        """
        Checks the existence of a local copy of the ATB data file and downloads it if necessary.

        This method ensures that the required ATB data file is available locally. If the file
        does not exist, it triggers a download from the specified source. The download is
        skipped if the file already exists and `force_update` is set to False.

        Uses:
            - `utils.check_LocalCopy_and_run_function` to verify the local copy and execute
              the download function if needed.
            - `utils.download_data` to handle the actual data download process.

        Parameters:
            None

        Returns:
            None
        """
        utils.check_LocalCopy_and_run_function(
            self.atb_file_path,
            lambda: utils.download_data(self.atb_parquet_source, self.atb_file_path),
            force_update=False,
        )

    def __process_solar_cost(self, atb_cost):
        """
        Processes solar cost data from the ATB (Annual Technology Baseline) dataset.

        This method filters the ATB cost data for utility-scale photovoltaic (PV) systems
        based on specific criteria such as technology alias, core metric parameters, scenario,
        core metric case, technology details, and other attributes. The filtered data is then
        saved to a specified file and stored using the data handler.

        Args:
            atb_cost (pd.DataFrame): The ATB cost dataset containing cost information
                                     for various technologies and scenarios.

        Returns:
            pd.DataFrame: A DataFrame containing the filtered and processed solar cost data.

        Raises:
            KeyError: If required keys are missing in the configuration dictionary.
            FileNotFoundError: If the specified save path is invalid or inaccessible.

        Notes:
            - The method assumes the configuration dictionary (`self.config`) contains
              the necessary keys and paths for filtering and saving the data.
            - The `self.datahandler.to_store` method is used to store the processed data
              for further use.
        """
        utils.print_update(
            level=print_level_base + 2, message="Extracting Solar PV technology cost..."
        )
        pv_cost_mask = (
            (atb_cost["technology_alias"] == "Utility PV")
            & (
                atb_cost["core_metric_parameter"].isin(
                    ["CAPEX", "Fixed O&M", "Variable O&M", "OCC"]
                )
            )
            & (atb_cost["scenario"] == "Moderate")
            & (atb_cost["core_metric_case"] == "Market")
            & (
                atb_cost["techdetail"]
                == self.config["technology"]["resource_specs"]["solar"]["NREL_ATB_type"]
            )
            & (atb_cost["crpyears"] == "20")  # capital recovery period
            & (
                atb_cost["core_metric_variable"]
                == resolve_cost_year(self.config["technology"]["resource_specs"]["solar"], 2022)
            )
        )

        utility_pv_cost = atb_cost[pv_cost_mask].sort_values("core_metric_variable")

        save_to = Path(self.config["technology"]["resource_specs"]["solar"]["cost_data"])
        save_to.parent.mkdir(parents=True, exist_ok=True)
        utility_pv_cost.to_csv(save_to, index=False)
        self.res_data.to_store(utility_pv_cost, "cost/atb/solar", force_update=True)
        return utility_pv_cost

    def __process_wind_cost(self, atb_cost):
        """
        Processes wind cost data from the ATB (Annual Technology Baseline) dataset
        and saves the filtered results to a CSV file and a data store.
        Args:
            atb_cost (pd.DataFrame): A DataFrame containing ATB cost data with
                various attributes such as technology alias, core metric parameters,
                scenarios, and more.
        Returns:
            pd.DataFrame: A filtered and sorted DataFrame containing land-based wind
            cost data based on the specified criteria.
        Filtering Criteria:
            - Technology alias is 'Land-Based Wind'.
            - Core metric parameter is one of ['CAPEX', 'Fixed O&M', 'Variable O&M', 'OCC'].
            - Scenario is 'Moderate'.
            - Core metric case is 'Market'.
            - Technology detail matches the NREL_ATB_type specified in the configuration.
            - CRP years is '20'.
            - Core metric variable is 2024.
        Side Effects:
            - Saves the filtered DataFrame to a CSV file at the path specified in
              the configuration under 'technology' -> 'resource_specs' -> 'wind' -> 'cost_data'.
            - Stores the filtered DataFrame in the data handler under the key
              'cost/atb/wind' with force update enabled.
        """
        utils.print_update(
            level=print_level_base + 2, message="Extracting Wind Turbine technology cost..."
        )
        land_based_wind_cost_mask = (
            (atb_cost["technology_alias"] == "Land-Based Wind")
            & (
                atb_cost["core_metric_parameter"].isin(
                    ["CAPEX", "Fixed O&M", "Variable O&M", "OCC"]
                )
            )
            & (atb_cost["scenario"] == "Moderate")
            & (atb_cost["core_metric_case"] == "Market")
            & (
                atb_cost["techdetail2"]
                == self.config["technology"]["resource_specs"]["wind"]["turbines"]["NREL_ATB_type"]
            )
            & (atb_cost["crpyears"] == "20")
            & (
                atb_cost["core_metric_variable"]
                == resolve_cost_year(self.config["technology"]["resource_specs"]["wind"], 2024)
            )
        )

        land_based_wind_cost = atb_cost[land_based_wind_cost_mask].sort_values(
            "core_metric_variable"
        )

        save_to = Path(self.config["technology"]["resource_specs"]["wind"]["cost_data"])
        save_to.parent.mkdir(parents=True, exist_ok=True)
        land_based_wind_cost.to_csv(save_to, index=False)
        self.res_data.to_store(land_based_wind_cost, "cost/atb/wind", force_update=True)
        return land_based_wind_cost

    def __process_bess_cost(self, atb_cost):
        """
        Processes the cost data for Utility-Scale Battery Storage (BESS) from the ATB dataset.

        This method filters the ATB cost data based on specific criteria such as technology alias,
        core metric parameters, scenario, core metric case, technology details, and other attributes.
        The filtered data is then sorted, saved to a CSV file, and stored in the data handler.

        Args:
            atb_cost (pd.DataFrame): The ATB cost dataset containing cost information for various technologies.

        Returns:
            pd.DataFrame: The filtered and processed cost data for Utility-Scale Battery Storage (BESS).

        Raises:
            KeyError: If required configuration keys are missing in `self.config`.
            FileNotFoundError: If the specified save path is invalid or inaccessible.

        Notes:
            - The method assumes that the configuration dictionary (`self.config`) contains the necessary
              keys and values for filtering and saving the data.
            - The filtered data is stored in the data handler under the key 'cost/atb/bess'.
        """
        utils.print_update(level=print_level_base + 2, message="Extracting BESS technology cost...")
        bess_cost_mask = (
            (atb_cost["technology_alias"] == "Utility-Scale Battery Storage")
            & (
                atb_cost["core_metric_parameter"].isin(
                    ["CAPEX", "Fixed O&M", "Variable O&M", "OCC"]
                )
            )
            & (atb_cost["scenario"] == "Moderate")
            & (atb_cost["core_metric_case"] == "Market")
            & (
                atb_cost["techdetail"]
                == self.config["technology"]["resource_specs"]["bess"]["NREL_ATB_type"]
            )
            & (atb_cost["crpyears"] == "20")
            & (atb_cost["core_metric_variable"] == 2024)
        )

        bess_cost = atb_cost[bess_cost_mask].sort_values("core_metric_variable")
        save_to = Path(self.config["technology"]["resource_specs"]["bess"]["cost_data"])
        save_to.parent.mkdir(parents=True, exist_ok=True)
        bess_cost.to_csv(save_to, index=False)
        self.res_data.to_store(bess_cost, "cost/atb/bess", force_update=True)

        return bess_cost
