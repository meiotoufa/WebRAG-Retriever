import logging
import os
from logging.handlers import RotatingFileHandler


class Logger:
    """
    Logger factory class for creating rotating file handlers.
    
    Logs are stored in a 'logs' directory with automatic rotation.
    """
    
    def __init__(self, current_file_path: str):
        """
        Initialize logger factory.
        
        Args:
            current_file_path: Path to the file that will use this logger
        """
        if not os.path.exists("logs"):
            os.makedirs("logs")
        current_file_name = os.path.basename(current_file_path)
        self._dir = os.path.dirname(current_file_path)
        self._file_name_without_ext, _ = os.path.splitext(current_file_name)

    def create_logger(self) -> logging.Logger:
        """
        Create and configure a logger with rotating file handler.
        
        Returns:
            Configured logger instance
        """
        handler = RotatingFileHandler(
            f"{self._dir}/logs/{self._file_name_without_ext}.log",
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
        )
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)
        # 创建并配置日志记录器
        logger = logging.getLogger(self._file_name_without_ext)
        logger.setLevel(logging.DEBUG)
        logger.addHandler(handler)
        return logger