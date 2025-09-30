"""
Human Approval Gate System

Manages human-in-the-loop approval workflows for high-risk actions.
Provides async approval requests with timeout and escalation.
"""

import asyncio
import json
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
from enum import Enum
from pathlib import Path
from pydantic import BaseModel, Field

from .safety_manager import SafetyResult, SafetyLevel
from ..utils.logger import get_logger


class ApprovalStatus(str, Enum):
    """Status of approval requests"""
    PENDING = "pending"
    APPROVED = "approved" 
    DENIED = "denied"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


class ApprovalRequest(BaseModel):
    """Human approval request"""
    request_id: str = Field(..., description="Unique request identifier")
    agent_name: str = Field(..., description="Requesting agent name")
    action: Dict[str, Any] = Field(..., description="Action requiring approval")
    context: Dict[str, Any] = Field(default_factory=dict, description="Action context")
    safety_level: SafetyLevel = Field(..., description="Assessed safety level")
    justification: str = Field(..., description="Why approval is needed")
    created_at: datetime = Field(default_factory=datetime.now)
    expires_at: datetime = Field(..., description="When request expires")
    status: ApprovalStatus = Field(default=ApprovalStatus.PENDING)
    approver: Optional[str] = Field(None, description="Who approved/denied")
    response_time: Optional[datetime] = Field(None, description="When response was given")
    comments: str = Field(default="", description="Approver comments")


class ApprovalGate:
    """
    Human approval gate system
    
    Manages approval workflows for high-risk agent actions.
    Supports multiple approval methods: CLI prompts, file-based, web interface.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = get_logger("safety.approval_gate")
        
        # Approval settings
        self.approval_timeout = timedelta(minutes=config.get("approval_timeout_minutes", 30))
        self.approval_method = config.get("approval_method", "cli")  # cli, file, web
        self.require_comments = config.get("require_comments", True)
        
        # Storage for approval requests
        self.pending_requests: Dict[str, ApprovalRequest] = {}
        self.completed_requests: Dict[str, ApprovalRequest] = {}
        self.max_completed_requests = config.get("max_completed_requests", 1000)
        
        # File-based approval settings
        self.approval_directory = Path(config.get("approval_directory", "./lab_agent/safety/approvals"))
        self.approval_directory.mkdir(parents=True, exist_ok=True)
        
        # Auto-approval for testing
        self.auto_approve_in_test_mode = config.get("auto_approve_in_test_mode", False)
        self.test_mode = config.get("test_mode", False)
    
    async def initialize(self) -> None:
        """Initialize approval gate system"""
        
        # Load any existing approval requests
        await self._load_pending_requests()
        
        # Start background cleanup task
        asyncio.create_task(self._cleanup_expired_requests())
        
        self.logger.info(f"Approval gate initialized with method: {self.approval_method}")
    
    async def request_approval(self, agent_name: str, action: Dict[str, Any], 
                             context: Dict[str, Any], safety_level: SafetyLevel) -> SafetyResult:
        """
        Request human approval for an action
        
        Returns immediately with approval result or initiates async approval workflow
        """
        
        try:
            # Auto-approve in test mode if enabled
            if self.test_mode and self.auto_approve_in_test_mode:
                return SafetyResult(
                    level=safety_level,
                    approved=True,
                    reason="Auto-approved in test mode",
                    expires_at=datetime.now() + timedelta(hours=1)
                )
            
            # Create approval request
            request_id = f"approval_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{agent_name}"
            
            approval_request = ApprovalRequest(
                request_id=request_id,
                agent_name=agent_name,
                action=action,
                context=context,
                safety_level=safety_level,
                justification=self._generate_justification(action, safety_level),
                expires_at=datetime.now() + self.approval_timeout
            )
            
            # Store pending request
            self.pending_requests[request_id] = approval_request
            
            # Initiate approval workflow based on method
            if self.approval_method == "cli":
                return await self._handle_cli_approval(approval_request)
            elif self.approval_method == "file":
                return await self._handle_file_approval(approval_request)
            elif self.approval_method == "web":
                return await self._handle_web_approval(approval_request)
            else:
                return SafetyResult(
                    level=SafetyLevel.CRITICAL,
                    approved=False,
                    reason=f"Unknown approval method: {self.approval_method}",
                    blocking_issues=["Invalid approval method configuration"]
                )
            
        except Exception as e:
            self.logger.error(f"Approval request failed: {e}")
            return SafetyResult(
                level=SafetyLevel.CRITICAL,
                approved=False,
                reason=f"Approval system error: {e}",
                blocking_issues=["Approval system failure"]
            )
    
    async def _handle_cli_approval(self, request: ApprovalRequest) -> SafetyResult:
        """Handle CLI-based approval (synchronous)"""
        
        print(f"\\n{'='*60}")
        print("🚨 HUMAN APPROVAL REQUIRED 🚨")
        print(f"{'='*60}")
        print(f"Agent: {request.agent_name}")
        print(f"Safety Level: {request.safety_level.value.upper()}")
        print(f"Action: {json.dumps(request.action, indent=2)}")
        print(f"Justification: {request.justification}")
        print(f"Request expires at: {request.expires_at}")
        print(f"{'='*60}")
        
        while datetime.now() < request.expires_at:
            try:
                response = input("\\nApprove this action? (yes/no/details): ").strip().lower()
                
                if response in ['yes', 'y', 'approve']:
                    comments = ""
                    if self.require_comments:
                        comments = input("Please provide comments: ").strip()
                    
                    request.status = ApprovalStatus.APPROVED
                    request.approver = "cli_user"
                    request.response_time = datetime.now()
                    request.comments = comments
                    
                    self._complete_request(request)
                    
                    return SafetyResult(
                        level=request.safety_level,
                        approved=True,
                        reason=f"Approved by human via CLI: {comments}",
                        expires_at=datetime.now() + timedelta(hours=1)
                    )
                
                elif response in ['no', 'n', 'deny', 'reject']:
                    comments = input("Please provide reason for denial: ").strip()
                    
                    request.status = ApprovalStatus.DENIED
                    request.approver = "cli_user"
                    request.response_time = datetime.now()
                    request.comments = comments
                    
                    self._complete_request(request)
                    
                    return SafetyResult(
                        level=SafetyLevel.CRITICAL,
                        approved=False,
                        reason=f"Denied by human via CLI: {comments}",
                        blocking_issues=["Human denial"]
                    )
                
                elif response in ['details', 'info']:
                    print(f"\\nDetailed Context: {json.dumps(request.context, indent=2)}")
                    continue
                    
                else:
                    print("Please respond with 'yes', 'no', or 'details'")
                    continue
                    
            except KeyboardInterrupt:
                request.status = ApprovalStatus.CANCELLED
                self._complete_request(request)
                
                return SafetyResult(
                    level=SafetyLevel.CRITICAL,
                    approved=False,
                    reason="Approval cancelled by user",
                    blocking_issues=["User cancellation"]
                )
        
        # Request expired
        request.status = ApprovalStatus.EXPIRED
        self._complete_request(request)
        
        return SafetyResult(
            level=SafetyLevel.CRITICAL,
            approved=False,
            reason="Approval request expired",
            blocking_issues=["Approval timeout"]
        )
    
    async def _handle_file_approval(self, request: ApprovalRequest) -> SafetyResult:
        """Handle file-based approval (asynchronous)"""
        
        # Write approval request to file
        request_file = self.approval_directory / f"{request.request_id}.json"
        
        request_data = {
            "request": request.model_dump(),
            "instructions": {
                "message": "To approve: create a file named 'APPROVED.txt' in this directory",
                "denial": "To deny: create a file named 'DENIED.txt' in this directory",
                "comments": "Include your comments in the file content",
                "expires": request.expires_at.isoformat()
            }
        }
        
        with open(request_file, 'w') as f:
            json.dump(request_data, f, indent=2, default=str)
        
        self.logger.info(f"Approval request written to: {request_file}")
        
        # For file-based approval, we return immediately and the action stays blocked
        # The approval will be processed asynchronously
        return SafetyResult(
            level=SafetyLevel.CRITICAL,
            approved=False,
            reason=f"Awaiting file-based approval: {request_file}",
            blocking_issues=["Pending human approval"]
        )
    
    async def _handle_web_approval(self, request: ApprovalRequest) -> SafetyResult:
        """Handle web-based approval (asynchronous)"""
        
        # TODO: Implement web-based approval interface
        # This would integrate with the Streamlit web interface
        
        self.logger.warning("Web-based approval not yet implemented, falling back to CLI")
        return await self._handle_cli_approval(request)
    
    def _generate_justification(self, action: Dict[str, Any], safety_level: SafetyLevel) -> str:
        """Generate human-readable justification for approval request"""
        
        action_type = action.get("type", "unknown")
        
        justifications = {
            SafetyLevel.HIGH: f"High-risk {action_type} action requires human oversight for safety",
            SafetyLevel.CRITICAL: f"Critical-risk {action_type} action flagged by safety system"
        }
        
        return justifications.get(safety_level, f"Action requires approval due to {safety_level.value} safety level")
    
    def _complete_request(self, request: ApprovalRequest) -> None:
        """Move request from pending to completed"""
        
        if request.request_id in self.pending_requests:
            del self.pending_requests[request.request_id]
        
        self.completed_requests[request.request_id] = request
        
        # Maintain completed requests limit
        if len(self.completed_requests) > self.max_completed_requests:
            oldest_id = min(self.completed_requests.keys(), 
                          key=lambda k: self.completed_requests[k].created_at)
            del self.completed_requests[oldest_id]
    
    async def _cleanup_expired_requests(self) -> None:
        """Background task to cleanup expired requests"""
        
        while True:
            try:
                now = datetime.now()
                expired_requests = []
                
                for request_id, request in self.pending_requests.items():
                    if now > request.expires_at:
                        request.status = ApprovalStatus.EXPIRED
                        expired_requests.append(request_id)
                
                for request_id in expired_requests:
                    request = self.pending_requests[request_id]
                    self._complete_request(request)
                    self.logger.info(f"Expired approval request: {request_id}")
                
                # Sleep for cleanup interval
                await asyncio.sleep(60)  # Check every minute
                
            except Exception as e:
                self.logger.error(f"Cleanup task error: {e}")
                await asyncio.sleep(60)
    
    async def _load_pending_requests(self) -> None:
        """Load pending approval requests from disk"""
        
        try:
            for request_file in self.approval_directory.glob("*.json"):
                with open(request_file, 'r') as f:
                    data = json.load(f)
                
                request_data = data.get("request", {})
                
                # Convert datetime strings back to objects
                if "created_at" in request_data:
                    request_data["created_at"] = datetime.fromisoformat(request_data["created_at"])
                if "expires_at" in request_data:
                    request_data["expires_at"] = datetime.fromisoformat(request_data["expires_at"])
                
                request = ApprovalRequest(**request_data)
                
                # Only load non-expired requests
                if request.expires_at > datetime.now():
                    self.pending_requests[request.request_id] = request
                else:
                    # Clean up expired file
                    request_file.unlink()
                    
        except Exception as e:
            self.logger.error(f"Error loading pending requests: {e}")
    
    def get_approval_stats(self) -> Dict[str, Any]:
        """Get approval system statistics"""
        
        status_counts = {}
        for request in self.completed_requests.values():
            status = request.status.value
            status_counts[status] = status_counts.get(status, 0) + 1
        
        return {
            "pending_requests": len(self.pending_requests),
            "completed_requests": len(self.completed_requests),
            "approval_method": self.approval_method,
            "approval_timeout_minutes": self.approval_timeout.total_seconds() / 60,
            "status_distribution": status_counts,
            "test_mode": self.test_mode
        }
    
    async def shutdown(self) -> None:
        """Shutdown approval gate system"""
        self.logger.info("Shutting down approval gate")
        
        # Cancel all pending requests
        for request in self.pending_requests.values():
            request.status = ApprovalStatus.CANCELLED
            self._complete_request(request)