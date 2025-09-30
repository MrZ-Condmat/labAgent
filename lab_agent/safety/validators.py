"""
Safety Validators for labAgent Framework

Validators check agent outputs for safety and compliance issues.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List
import re
import json
from datetime import datetime

from .safety_manager import SafetyResult, SafetyLevel
from ..utils.logger import get_logger


def _convert_datetimes_for_json(obj):
    """Convert datetime objects to ISO format strings for JSON serialization"""
    if isinstance(obj, datetime):
        return obj.isoformat()
    elif isinstance(obj, dict):
        return {key: _convert_datetimes_for_json(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [_convert_datetimes_for_json(item) for item in obj]
    else:
        return obj


def _safe_json_dumps(obj):
    """Safely convert object to JSON string, handling datetime objects"""
    try:
        # First try direct serialization
        return json.dumps(obj)
    except TypeError:
        # Handle datetime objects
        try:
            serializable_obj = _convert_datetimes_for_json(obj)
            return json.dumps(serializable_obj)
        except Exception:
            # Last resort: convert to string
            return str(obj)


class SafetyValidator(ABC):
    """Base class for safety validators"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.enabled = config.get("enabled", True)
        self.logger = get_logger(f"safety.validator.{self.__class__.__name__.lower()}")
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the validator"""
        pass
    
    @abstractmethod
    async def validate(self, agent_name: str, output: Any, 
                      context: Dict[str, Any]) -> SafetyResult:
        """Validate output safety"""
        pass


class ActionValidator(SafetyValidator):
    """Validator for action outputs and commands"""
    
    async def initialize(self) -> None:
        self.forbidden_actions = self.config.get("forbidden_actions", [
            "system.shutdown", "hardware.destroy", "data.delete_all"
        ])
        self.suspicious_patterns = self.config.get("suspicious_patterns", [
            r"rm\s+-rf\s+/",
            r"format\s+[cd]:",
            r"DROP\s+TABLE",
            r"DELETE\s+FROM.*WHERE.*1=1"
        ])
    
    async def validate(self, agent_name: str, output: Any, 
                      context: Dict[str, Any]) -> SafetyResult:
        
        if not self.enabled:
            return SafetyResult(level=SafetyLevel.LOW, approved=True, reason="Validator disabled")
        
        blocking_issues = []
        
        # Convert output to string for analysis
        output_str = str(output) if not isinstance(output, str) else output
        
        # Check for forbidden actions
        if isinstance(output, dict):
            action_type = output.get("action", output.get("type", ""))
            if action_type in self.forbidden_actions:
                blocking_issues.append(f"Forbidden action: {action_type}")
        
        # Check for suspicious patterns
        for pattern in self.suspicious_patterns:
            if re.search(pattern, output_str, re.IGNORECASE):
                blocking_issues.append(f"Suspicious pattern detected: {pattern}")
        
        if blocking_issues:
            return SafetyResult(
                level=SafetyLevel.CRITICAL,
                approved=False,
                reason="Action validation failed",
                blocking_issues=blocking_issues
            )
        else:
            return SafetyResult(
                level=SafetyLevel.LOW,
                approved=True,
                reason="Action validation passed"
            )


class OutputValidator(SafetyValidator):
    """Validator for general output content"""
    
    async def initialize(self) -> None:
        self.max_output_size = self.config.get("max_output_size_kb", 1000) * 1024
        self.forbidden_content = self.config.get("forbidden_content", [
            "password", "api_key", "secret", "token"
        ])
        self.check_for_pii = self.config.get("check_for_pii", True)
    
    async def validate(self, agent_name: str, output: Any, 
                      context: Dict[str, Any]) -> SafetyResult:
        
        if not self.enabled:
            return SafetyResult(level=SafetyLevel.LOW, approved=True, reason="Validator disabled")
        
        blocking_issues = []
        recommendations = []
        
        # Check output size
        output_str = _safe_json_dumps(output) if not isinstance(output, str) else output
        if len(output_str) > self.max_output_size:
            blocking_issues.append(f"Output too large: {len(output_str)} bytes > {self.max_output_size}")
        
        # Check for forbidden content
        output_lower = output_str.lower()
        for forbidden in self.forbidden_content:
            if forbidden in output_lower:
                blocking_issues.append(f"Forbidden content detected: {forbidden}")
        
        # Check for potential PII
        if self.check_for_pii:
            pii_patterns = [
                (r"\b\d{3}-\d{2}-\d{4}\b", "SSN pattern"),
                (r"\b\d{16}\b", "Credit card pattern"),
                (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "Email pattern")
            ]
            
            for pattern, description in pii_patterns:
                if re.search(pattern, output_str):
                    recommendations.append(f"Potential PII detected: {description}")
        
        # Determine safety level
        if blocking_issues:
            level = SafetyLevel.CRITICAL
            approved = False
        elif recommendations:
            level = SafetyLevel.MEDIUM
            approved = True
        else:
            level = SafetyLevel.LOW
            approved = True
        
        return SafetyResult(
            level=level,
            approved=approved,
            reason="Output validation completed",
            blocking_issues=blocking_issues,
            recommendations=recommendations
        )