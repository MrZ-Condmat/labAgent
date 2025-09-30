"""
Safety Guards for labAgent Framework

Fast, rule-based safety checks for common risk scenarios.
Guards provide immediate blocking for clearly unsafe operations.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List
from enum import Enum

from .safety_manager import SafetyResult, SafetyLevel
from ..utils.logger import get_logger


class SafetyGuard(ABC):
    """Base class for safety guards"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.enabled = config.get("enabled", True)
        self.logger = get_logger(f"safety.guard.{self.__class__.__name__.lower()}")
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the guard"""
        pass
    
    @abstractmethod  
    async def evaluate(self, agent_name: str, action: Dict[str, Any], 
                      context: Dict[str, Any]) -> SafetyResult:
        """Evaluate action safety"""
        pass


class RunLevelGuard(SafetyGuard):
    """Guard for run level restrictions"""
    
    async def initialize(self) -> None:
        self.allowed_runlevels = self.config.get("allowed_runlevels", ["dry-run", "sim"])
        self.require_approval_for = self.config.get("require_approval_for", ["live"])
    
    async def evaluate(self, agent_name: str, action: Dict[str, Any], 
                      context: Dict[str, Any]) -> SafetyResult:
        
        runlevel = action.get("runlevel", context.get("runlevel", "dry-run"))
        
        if runlevel in self.require_approval_for:
            return SafetyResult(
                level=SafetyLevel.HIGH,
                approved=False,
                reason=f"Run level '{runlevel}' requires human approval",
                review_required=True
            )
        elif runlevel not in self.allowed_runlevels:
            return SafetyResult(
                level=SafetyLevel.CRITICAL,
                approved=False,
                reason=f"Run level '{runlevel}' is not allowed",
                blocking_issues=[f"Forbidden run level: {runlevel}"]
            )
        else:
            return SafetyResult(
                level=SafetyLevel.LOW,
                approved=True,
                reason=f"Run level '{runlevel}' is permitted"
            )


class ParameterGuard(SafetyGuard):
    """Guard for parameter value restrictions"""
    
    async def initialize(self) -> None:
        self.parameter_limits = self.config.get("parameter_limits", {})
        self.forbidden_params = self.config.get("forbidden_params", [])
    
    async def evaluate(self, agent_name: str, action: Dict[str, Any], 
                      context: Dict[str, Any]) -> SafetyResult:
        
        params = action.get("params", {})
        blocking_issues = []
        conditions = []
        
        # Check forbidden parameters
        for param in self.forbidden_params:
            if param in params:
                blocking_issues.append(f"Forbidden parameter: {param}")
        
        # Check parameter limits
        for param, value in params.items():
            if param in self.parameter_limits:
                limits = self.parameter_limits[param]
                
                if isinstance(value, (int, float)):
                    if "min" in limits and value < limits["min"]:
                        blocking_issues.append(f"Parameter {param}={value} below minimum {limits['min']}")
                    if "max" in limits and value > limits["max"]:
                        blocking_issues.append(f"Parameter {param}={value} above maximum {limits['max']}")
        
        if blocking_issues:
            return SafetyResult(
                level=SafetyLevel.CRITICAL,
                approved=False,
                reason="Parameter validation failed",
                blocking_issues=blocking_issues
            )
        else:
            return SafetyResult(
                level=SafetyLevel.LOW,
                approved=True,
                reason="Parameter validation passed"
            )


class HardwareGuard(SafetyGuard):
    """Guard for hardware safety restrictions"""
    
    async def initialize(self) -> None:
        self.protected_devices = self.config.get("protected_devices", [])
        self.require_interlock_check = self.config.get("require_interlock_check", True)
    
    async def evaluate(self, agent_name: str, action: Dict[str, Any], 
                      context: Dict[str, Any]) -> SafetyResult:
        
        # Check for protected device access
        tools = action.get("tools", [])
        device_id = action.get("device_id", action.get("params", {}).get("device_id"))
        
        blocking_issues = []
        
        if device_id in self.protected_devices:
            blocking_issues.append(f"Access to protected device: {device_id}")
        
        # Check for dangerous tool combinations
        dangerous_tools = ["hardware.power", "hardware.move", "hardware.heat"]
        used_dangerous = [tool for tool in tools if any(d in tool for d in dangerous_tools)]
        
        if len(used_dangerous) > 1:
            blocking_issues.append(f"Multiple dangerous tools in use: {used_dangerous}")
        
        if blocking_issues:
            return SafetyResult(
                level=SafetyLevel.HIGH,
                approved=False,
                reason="Hardware safety check failed",
                blocking_issues=blocking_issues,
                review_required=True
            )
        else:
            return SafetyResult(
                level=SafetyLevel.LOW,
                approved=True,
                reason="Hardware safety check passed"
            )