"""cadinspect - verify that every CAD part is present in a photo of the physical assembly."""
from .validation import InputValidationError
from .config_schema import ConfigError
from .detector import ABSENT, NOT_VISIBLE, PRESENT, Config, InspectionResult, PartResult, inspect, resolve_config

__version__ = "1.0.0"
__all__ = ["InputValidationError", "ConfigError", "resolve_config", "inspect", "Config", "InspectionResult", "PartResult", "PRESENT", "ABSENT", "NOT_VISIBLE"]
