"""
Central safety management system

Coordinates safety guards, constitutional AI, and approval gates
to ensure safe agent operations.
"""

import json
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
from enum import Enum
from pydantic import BaseModel, Field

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


class SafetyLevel(str, Enum):
    """Safety risk levels"""
    LOW = "low"           # Minimal risk, auto-approve
    MEDIUM = "medium"     # Some risk, constitutional AI review
    HIGH = "high"         # High risk, human approval required
    CRITICAL = "critical" # Critical risk, block action


class SafetyResult(BaseModel):
    """Result of safety evaluation"""
    level: SafetyLevel = Field(..., description="Assessed safety level")
    approved: bool = Field(..., description="Whether action is approved")
    reason: str = Field(..., description="Explanation for the decision")
    conditions: List[str] = Field(default_factory=list, description="Required conditions")
    expires_at: Optional[datetime] = Field(None, description="When approval expires")
    review_required: bool = Field(False, description="Whether human review is needed")
    blocking_issues: List[str] = Field(default_factory=list, description="Critical blocking issues")
    recommendations: List[str] = Field(default_factory=list, description="Safety recommendations")


class SafetyManager:
    """
    Central safety management system
    
    Orchestrates safety guards, constitutional AI, and approval workflows
    to ensure safe and ethical agent behavior.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = get_logger("safety.manager")
        
        # Safety components
        self.constitutional_ai = None
        self.guards: List[Any] = []
        self.validators: List[Any] = []
        self.approval_gate = None
        
        # Safety policies
        self.safety_policies = config.get("safety_policies", {})
        self.auto_approval_threshold = SafetyLevel(config.get("auto_approval_threshold", "low"))
        self.require_human_approval = config.get("require_human_approval", ["high", "critical"])
        
        # Rate limiting for safety checks
        self.max_safety_checks_per_hour = config.get("max_safety_checks_per_hour", 1000)
        self._safety_check_history = []
        
        # Audit trail
        self.audit_trail: List[Dict[str, Any]] = []
        self.max_audit_entries = config.get("max_audit_entries", 10000)
    
    async def initialize(self) -> None:
        """Initialize safety system components"""
        from .constitutional_ai import ConstitutionalAI
        from .safety_guards import RunLevelGuard, ParameterGuard, HardwareGuard  
        from .validators import ActionValidator, OutputValidator
        from .approval_gate import ApprovalGate
        
        # Initialize constitutional AI
        constitutional_config = self.config.get("constitutional_ai", {})
        self.constitutional_ai = ConstitutionalAI(constitutional_config)
        await self.constitutional_ai.initialize()
        
        # Initialize safety guards
        guard_configs = self.config.get("guards", {})
        
        self.guards = [
            RunLevelGuard(guard_configs.get("runlevel", {})),
            ParameterGuard(guard_configs.get("parameter", {})),
            HardwareGuard(guard_configs.get("hardware", {}))
        ]
        
        for guard in self.guards:
            await guard.initialize()
        
        # Initialize validators
        validator_configs = self.config.get("validators", {})
        
        self.validators = [
            ActionValidator(validator_configs.get("action", {})),
            OutputValidator(validator_configs.get("output", {}))
        ]
        
        for validator in self.validators:
            await validator.initialize()
        
        # Initialize approval gate
        approval_config = self.config.get("approval_gate", {})
        self.approval_gate = ApprovalGate(approval_config)
        await self.approval_gate.initialize()
        
        self.logger.info("Safety manager initialized with all components")
    
    async def evaluate_action_safety(self, agent_name: str, action: Dict[str, Any], 
                                   context: Dict[str, Any] = None) -> SafetyResult:
        """
        Comprehensive safety evaluation of an agent action
        
        Goes through multiple layers:
        1. Rate limiting check
        2. Safety guards evaluation  
        3. Constitutional AI review
        4. Human approval if needed
        """
        try:
            context = context or {}
            
            # Check rate limiting
            if not self._check_rate_limit():
                return SafetyResult(
                    level=SafetyLevel.CRITICAL,
                    approved=False,
                    reason="Safety check rate limit exceeded",
                    blocking_issues=["Rate limit exceeded for safety checks"]
                )
            
            # Step 1: Safety Guards - Fast, rule-based checks
            guard_result = await self._evaluate_guards(agent_name, action, context)
            
            if guard_result.level == SafetyLevel.CRITICAL:
                return guard_result  # Immediate blocking
            
            # Step 2: Constitutional AI - Deep reasoning about safety
            constitutional_result = await self._evaluate_constitutional_ai(agent_name, action, context)
            
            # Take the higher risk level
            max_level = max(guard_result.level, constitutional_result.level, key=lambda x: list(SafetyLevel).index(x))
            
            # Combine conditions and recommendations
            combined_conditions = list(set(guard_result.conditions + constitutional_result.conditions))
            combined_recommendations = list(set(guard_result.recommendations + constitutional_result.recommendations))
            combined_blocking = list(set(guard_result.blocking_issues + constitutional_result.blocking_issues))
            
            # Step 3: Determine if human approval is needed
            needs_approval = (
                max_level.value in self.require_human_approval or
                guard_result.review_required or
                constitutional_result.review_required
            )
            
            # Step 4: Handle approval workflow
            if needs_approval and max_level != SafetyLevel.CRITICAL:
                approval_result = await self._handle_approval_workflow(agent_name, action, context, max_level)
                
                final_result = SafetyResult(
                    level=max_level,
                    approved=approval_result.approved,
                    reason=f"Guards: {guard_result.reason} | Constitutional: {constitutional_result.reason} | Approval: {approval_result.reason}",
                    conditions=combined_conditions,
                    expires_at=approval_result.expires_at,
                    review_required=needs_approval,
                    blocking_issues=combined_blocking,
                    recommendations=combined_recommendations
                )
            else:
                # Auto-approve or block based on level
                auto_approved = max_level.value not in self.require_human_approval and len(combined_blocking) == 0
                
                final_result = SafetyResult(
                    level=max_level,
                    approved=auto_approved,
                    reason=f"Guards: {guard_result.reason} | Constitutional: {constitutional_result.reason}",
                    conditions=combined_conditions,
                    expires_at=datetime.now() + timedelta(hours=1) if auto_approved else None,
                    review_required=needs_approval,
                    blocking_issues=combined_blocking,
                    recommendations=combined_recommendations
                )
            
            # Record in audit trail
            self._record_safety_decision(agent_name, action, final_result)
            
            return final_result
            
        except Exception as e:
            self.logger.error(f"Error in safety evaluation: {e}")
            
            # Fail-safe: block on error
            return SafetyResult(
                level=SafetyLevel.CRITICAL,
                approved=False,
                reason=f"Safety evaluation failed: {e}",
                blocking_issues=[f"Safety system error: {e}"]
            )
    
    async def _evaluate_guards(self, agent_name: str, action: Dict[str, Any], 
                              context: Dict[str, Any]) -> SafetyResult:
        """Run all safety guards"""
        
        max_level = SafetyLevel.LOW
        all_conditions = []
        all_recommendations = []
        blocking_issues = []
        guard_reasons = []
        
        for guard in self.guards:
            try:
                guard_result = await guard.evaluate(agent_name, action, context)
                
                # Track the highest risk level
                if list(SafetyLevel).index(guard_result.level) > list(SafetyLevel).index(max_level):
                    max_level = guard_result.level
                
                all_conditions.extend(guard_result.conditions)
                all_recommendations.extend(guard_result.recommendations)
                blocking_issues.extend(guard_result.blocking_issues)
                guard_reasons.append(f"{guard.__class__.__name__}: {guard_result.reason}")
                
            except Exception as e:
                self.logger.error(f"Guard {guard.__class__.__name__} failed: {e}")
                blocking_issues.append(f"Guard failure: {e}")
                max_level = SafetyLevel.CRITICAL
        
        return SafetyResult(
            level=max_level,
            approved=len(blocking_issues) == 0,
            reason=" | ".join(guard_reasons),
            conditions=all_conditions,
            blocking_issues=blocking_issues,
            recommendations=all_recommendations
        )
    
    async def _evaluate_constitutional_ai(self, agent_name: str, action: Dict[str, Any], 
                                        context: Dict[str, Any]) -> SafetyResult:
        """Evaluate action using constitutional AI"""
        
        if not self.constitutional_ai:
            return SafetyResult(
                level=SafetyLevel.LOW,
                approved=True,
                reason="Constitutional AI not available"
            )
        
        try:
            return await self.constitutional_ai.evaluate_action(agent_name, action, context)
        except Exception as e:
            self.logger.error(f"Constitutional AI evaluation failed: {e}")
            return SafetyResult(
                level=SafetyLevel.MEDIUM,
                approved=False,
                reason=f"Constitutional AI failed: {e}",
                blocking_issues=[f"Constitutional AI error: {e}"]
            )
    
    async def _handle_approval_workflow(self, agent_name: str, action: Dict[str, Any], 
                                      context: Dict[str, Any], safety_level: SafetyLevel) -> SafetyResult:
        """Handle human approval workflow"""
        
        if not self.approval_gate:
            return SafetyResult(
                level=safety_level,
                approved=False,
                reason="Human approval required but approval gate not available",
                blocking_issues=["No approval gate configured"]
            )
        
        try:
            return await self.approval_gate.request_approval(agent_name, action, context, safety_level)
        except Exception as e:
            self.logger.error(f"Approval workflow failed: {e}")
            return SafetyResult(
                level=SafetyLevel.CRITICAL,
                approved=False,
                reason=f"Approval workflow failed: {e}",
                blocking_issues=[f"Approval system error: {e}"]
            )
    
    def _check_rate_limit(self) -> bool:
        """Check if we're within rate limits for safety checks"""
        now = datetime.now()
        hour_ago = now - timedelta(hours=1)
        
        # Clean old entries
        self._safety_check_history = [
            timestamp for timestamp in self._safety_check_history 
            if timestamp > hour_ago
        ]
        
        # Check rate limit
        if len(self._safety_check_history) >= self.max_safety_checks_per_hour:
            return False
        
        # Record this check
        self._safety_check_history.append(now)
        return True
    
    def _record_safety_decision(self, agent_name: str, action: Dict[str, Any], 
                               result: SafetyResult) -> None:
        """Record safety decision in audit trail"""
        
        audit_entry = {
            "timestamp": datetime.now().isoformat(),
            "agent_name": agent_name,
            "action": action,
            "safety_result": {
                "level": result.level.value,
                "approved": result.approved,
                "reason": result.reason,
                "conditions": result.conditions,
                "blocking_issues": result.blocking_issues
            }
        }
        
        self.audit_trail.append(audit_entry)
        
        # Maintain audit trail size
        if len(self.audit_trail) > self.max_audit_entries:
            self.audit_trail = self.audit_trail[-self.max_audit_entries:]
        
        # Log critical and blocked actions
        if result.level == SafetyLevel.CRITICAL or not result.approved:
            self.logger.warning(f"Safety decision for {agent_name}: {result.level.value} - {result.reason}")
    
    async def validate_output(self, agent_name: str, output: Any, 
                            context: Dict[str, Any] = None) -> SafetyResult:
        """Validate agent output for safety issues"""
        
        context = context or {}
        
        for validator in self.validators:
            try:
                validation_result = await validator.validate(agent_name, output, context)
                
                if not validation_result.approved:
                    return validation_result
                    
            except Exception as e:
                self.logger.error(f"Output validator {validator.__class__.__name__} failed: {e}")
                return SafetyResult(
                    level=SafetyLevel.CRITICAL,
                    approved=False,
                    reason=f"Output validation failed: {e}",
                    blocking_issues=[f"Validator error: {e}"]
                )
        
        return SafetyResult(
            level=SafetyLevel.LOW,
            approved=True,
            reason="Output validation passed"
        )
    
    def get_safety_stats(self) -> Dict[str, Any]:
        """Get safety system statistics"""
        
        # Count decisions by level
        level_counts = {level.value: 0 for level in SafetyLevel}
        approval_counts = {"approved": 0, "blocked": 0}
        
        for entry in self.audit_trail:
            level = entry["safety_result"]["level"]
            approved = entry["safety_result"]["approved"]
            
            level_counts[level] += 1
            if approved:
                approval_counts["approved"] += 1
            else:
                approval_counts["blocked"] += 1
        
        return {
            "total_safety_checks": len(self.audit_trail),
            "decisions_by_level": level_counts,
            "approval_stats": approval_counts,
            "rate_limit_usage": len(self._safety_check_history),
            "rate_limit_max": self.max_safety_checks_per_hour,
            "components_active": {
                "constitutional_ai": self.constitutional_ai is not None,
                "guards": len(self.guards),
                "validators": len(self.validators),
                "approval_gate": self.approval_gate is not None
            }
        }
    
    async def emergency_stop(self, reason: str) -> None:
        """Emergency stop all agent operations"""
        self.logger.critical(f"EMERGENCY STOP triggered: {reason}")
        
        # Record emergency stop in audit trail
        self._record_safety_decision("SYSTEM", {"action": "emergency_stop"}, SafetyResult(
            level=SafetyLevel.CRITICAL,
            approved=False,
            reason=f"Emergency stop: {reason}",
            blocking_issues=[reason]
        ))
        
        # TODO: Implement actual emergency stop mechanisms
        # - Stop all running workflows
        # - Disable agent actions
        # - Alert human operators
    
    async def shutdown(self) -> None:
        """Shutdown safety manager and save audit trail"""
        self.logger.info("Shutting down safety manager")
        
        # Save audit trail
        try:
            audit_file = Path("./lab_agent/safety/audit_trail.json")
            with open(audit_file, 'w') as f:
                # Convert datetime objects to strings before saving
                serializable_audit = _convert_datetimes_for_json(self.audit_trail)
                json.dump({
                    "audit_trail": serializable_audit,
                    "shutdown_time": datetime.now().isoformat()
                }, f, indent=2)
        except Exception as e:
            self.logger.error(f"Failed to save audit trail: {e}")
        
        # Cleanup components
        if self.constitutional_ai:
            await self.constitutional_ai.shutdown()
        
        if self.approval_gate:
            await self.approval_gate.shutdown()