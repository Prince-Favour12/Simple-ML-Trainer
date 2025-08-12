from config.logger import create_logger
import pandas as pd
import os
import json
from typing import Literal

logger = create_logger(__name__)
def clean_data(data, strategy: Literal['fill_zero', 'drop']) -> pd.DataFrame:
    """
    Cleans the input data by removing duplicates and handling missing values.
    
    Args:
        data (pd.DataFrame): Input data to be cleaned.
        strategy (Literal['fill_zero', 'drop']): Strategy for handling missing values.
    
    Returns:
        pd.DataFrame: Cleaned data.
    """
    logger.info("Starting data cleaning process.")
    
    # Remove duplicates
    initial_count = len(data)
    data = data.drop_duplicates()
    logger.info(f"Removed {initial_count - len(data)} duplicate rows.")
    
    # Handle missing values
    missing_count = data.isnull().sum().sum()
    if missing_count > 0:
        logger.warning(f"Found {missing_count} missing values. Filling with default values.")
        if strategy == 'drop':
            data = data.dropna()
            logger.info("Dropped rows with missing values.")
        elif strategy == 'fill_zero':
            data.fillna(0, inplace=True)
            logger.info("Filled missing values with zero.")
    else:
        logger.info("No missing values found.")
    logger.info("Data cleaning process completed.")
    return data