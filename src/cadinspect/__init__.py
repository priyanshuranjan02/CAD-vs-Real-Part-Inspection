"""cadinspect - verify that every CAD part is present in a photo of the physical assembly."""
from .validation import InputValidationError
from .detector import ABSENT, NOT_VISIBLE, PRESENT, Config, InspectionResult, PartResult, inspect

__version__ = "1.0.0"
__all__ = ["InputValidationError", "inspect", "Config", "InspectionResult", "PartResult", "PRESENT", "ABSENT", "NOT_VISIBLE"]
