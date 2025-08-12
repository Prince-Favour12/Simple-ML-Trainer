import logging
import os
from logging.handlers import RotatingFileHandler
from datetime import datetime

# Default log directory (creates if it doesn't exist)
FILE_LOGGER_PATH = "logs/"
os.makedirs(FILE_LOGGER_PATH, exist_ok=True)

def create_logger(name: str, log_level=logging.INFO, max_bytes=5*1024*1024, backup_count=3):
    """
    Creates and configures a logger with file and console output.
    
    Args:
        name (str): Name of the logger (usually __name__).
        log_level (int): Logging level (e.g., logging.INFO, logging.DEBUG).
        max_bytes (int): Max log file size before rotation (default: 5MB).
        backup_count (int): Number of backup logs to keep (default: 3).
    
    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    
    # Avoid duplicate handlers if logger already exists
    if logger.handlers:
        return logger
    
    # Format: [2023-10-01 12:00:00] - module_name - INFO - Message
    formatter = logging.Formatter(
        "[%(asctime)s] - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Console Handler (prints to terminal)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File Handler (rotates logs)
    log_filename = f"{FILE_LOGGER_PATH}{datetime.now().strftime('%Y-%m-%d')}_{name}.log"
    file_handler = RotatingFileHandler(
        log_filename,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger