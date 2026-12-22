"""Governed multi-agent Text2SQL: clarifier, SQL generator, SQL validator and result formatter."""

from .validator import SQLValidator, ValidationResult

__all__ = ["SQLValidator", "ValidationResult"]
__version__ = "0.1.0"
