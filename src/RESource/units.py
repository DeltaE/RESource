import csv
from dataclasses import dataclass
from importlib.resources import files

import pandas as pd

from RESource import utility as utils
from RESource.AttributesParser import AttributesParser
from RESource.hdf5_handler import DataHandler

# Units written to the store's ``units`` table. LCOE (score.py) is USD/MWh.
# Source of truth: the packaged asset ``RESource/assets/units.csv``.
UNITS_FILE = files("RESource").joinpath("assets", "units.csv")


def _load_units() -> dict[str, str]:
    with UNITS_FILE.open(encoding="utf-8", newline="") as handle:
        return {row["Parameter"]: row["Unit"] for row in csv.DictReader(handle)}


UNITS: dict[str, str] = _load_units()


@dataclass
class Units(AttributesParser):
    """
    Unit conversion and metadata management system for renewable energy analysis.

    This class provides standardized unit definitions and conversion capabilities
    for various parameters used throughout the renewable energy resource assessment
    workflow. It maintains a comprehensive dictionary of units for economic,
    technical, and energy parameters, enabling consistent data interpretation
    and reporting across different analysis modules.

    Key Functionality:
    - Defines standard units for economic parameters (CAPEX, OPEX, LCOE)
    - Establishes energy and power unit conventions
    - Provides data persistence through HDF5 storage
    - Ensures consistent unit usage across the analysis pipeline



    Attributes:
        datahandler (DataHandler): HDF5 storage interface for data persistence

    Standard Units Defined:
        - capex: Million USD per MW (Mil. USD/MW)
        - fom: Million USD per MW per year (Mil. USD/MW/yr) - Fixed O&M
        - vom: Million USD per MWh (Mil. USD/MWh) - Variable O&M, as used in score.py
        - potential_capacity: Megawatts (MW)
        - p_lcoe: USD per megawatt-hour (USD/MWh), as computed in score.py
        - energy: Megawatt-hours (MWh)
        - energy_demand: Petajoules (Pj)

    Example:
        >>> units_manager = Units(config_file_path="config/config.yaml")
        >>> units_manager.create_units_dictionary()
        >>> # Creates standardized unit reference for project

    Notes:
        - Units follow international energy industry standards
        - Economic parameters use million USD to match typical project scales
        - Energy units align with grid-scale renewable energy reporting
        - HDF5 storage enables efficient data access and version control
    """

    def __post_init__(self):
        """
        Initialize inherited attributes and unit management configuration.

        This method:
        1. Initializes HDF5 data handler for persistent unit storage
        2. Sets up data management infrastructure for unit dictionaries

        The inherited attributes from AttributesParser include:
        - Configuration file parsing and validation
        - Data store configuration for HDF5 persistence
        - Regional and project-specific settings

        Raises:
            ConfigurationError: If store configuration is invalid
            FileSystemError: If HDF5 store cannot be initialized
        """
        super().__post_init__()
        self.datahandler: DataHandler = DataHandler(self.store)

    def create_units_dictionary(self):
        """
        Create and persist a comprehensive dictionary of standardized units for renewable energy analysis.

        This method establishes the authoritative unit reference for all parameters
        used in renewable energy resource assessment and economic analysis. It creates
        a standardized dictionary mapping parameter names to their corresponding units,
        ensuring consistency across all analysis modules and facilitating data
        interpretation and reporting.

        Unit Categories:
        1. Economic Parameters:
           - Capital expenditures (CAPEX) in Million USD/MW
           - Fixed and variable O&M costs in Million USD/MW
           - LCOE in USD/MWh

        2. Technical Parameters:
           - Power capacity in Megawatts (MW)
           - Energy production in Megawatt-hours (MWh)
           - Energy demand in Petajoules (Pj)

        Process:
        1. Defines comprehensive units dictionary with industry-standard units
        2. Converts dictionary to pandas DataFrame for structured storage
        3. Persists data to HDF5 store for efficient access

        Data Storage:
        - HDF5 format: Efficient binary storage for programmatic access

        Raises:
            StorageError: If HDF5 store operation fails

        Example:
            >>> units_manager = Units(**config)
            >>> units_manager.create_units_dictionary()
            INFO: Units information created and saved to the store

        Notes:
            - Units follow international energy industry conventions
            - Economic units scaled to typical renewable project magnitudes
            - Unit labels are read from the packaged asset ``assets/units.csv``
            - HDF5 storage enables version control and audit trails
        """
        units_dict = dict(UNITS)

        # Convert the dictionary to a DataFrame
        units_df = pd.DataFrame.from_dict(units_dict, orient="index", columns=["Unit"])

        # Save DataFrame to HDF5 using DataHandler
        self.datahandler.to_store(units_df, "units")

        utils.print_update(
            level=2, message=f">> Units table written to the store (source: {UNITS_FILE})"
        )
        return units_df
