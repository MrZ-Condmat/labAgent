import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from datetime import datetime
import uuid

from ..memory import MemoryManager, MemoryEntry, MemoryLayer
from ..safety import SafetyManager, SafetyResult, SafetyLevel
from ..utils.logger import get_logger


class BaseAgent(ABC):
    def __init__(self, name: str, config: Dict[str, Any]):
        self.name = name
        self.config = config
        self.logger = get_logger(f"agent.{name}")
        self.is_running = False
        
        # Memory system
        self.memory_manager: Optional[MemoryManager] = None
        self.memory_enabled = config.get("memory_enabled", True)
        
        # Safety system
        self.safety_manager: Optional[SafetyManager] = None
        self.safety_enabled = config.get("safety_enabled", True)
        
        # Agent session tracking
        self.session_id = str(uuid.uuid4())
        self.session_start_time = datetime.now()
        self.action_count = 0
        
    @abstractmethod
    async def initialize(self) -> None:
        pass
        
    @abstractmethod
    async def process_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        pass
        
    @abstractmethod
    async def cleanup(self) -> None:
        pass
        
    async def start(self) -> None:
        if self.is_running:
            self.logger.warning(f"Agent {self.name} is already running")
            return
            
        self.logger.info(f"Starting agent {self.name}")
        
        # Initialize memory system
        if self.memory_enabled:
            await self._initialize_memory()
        
        # Initialize safety system
        if self.safety_enabled:
            await self._initialize_safety()
        
        # Initialize agent-specific components
        await self.initialize()
        
        self.is_running = True
        
        # Record agent start in episodic memory
        if self.memory_manager:
            await self._record_agent_event("agent_started", {
                "session_id": self.session_id,
                "start_time": self.session_start_time.isoformat()
            })
        
    async def stop(self) -> None:
        if not self.is_running:
            self.logger.warning(f"Agent {self.name} is not running")
            return
            
        self.logger.info(f"Stopping agent {self.name}")
        
        # Record agent stop in episodic memory
        if self.memory_manager:
            await self._record_agent_event("agent_stopped", {
                "session_id": self.session_id,
                "stop_time": datetime.now().isoformat(),
                "actions_processed": self.action_count,
                "session_duration": str(datetime.now() - self.session_start_time)
            })
        
        self.is_running = False
        
        # Cleanup agent-specific components
        await self.cleanup()
        
        # Shutdown memory and safety systems
        if self.memory_manager:
            await self.memory_manager.shutdown()
        
        if self.safety_manager:
            await self.safety_manager.shutdown()
        
    def get_status(self) -> Dict[str, Any]:
        status = {
            "name": self.name,
            "running": self.is_running,
            "session_id": self.session_id,
            "session_start": self.session_start_time.isoformat(),
            "actions_processed": self.action_count,
            "memory_enabled": self.memory_enabled,
            "safety_enabled": self.safety_enabled
        }
        
        # Add memory stats if available
        if self.memory_manager:
            status["memory_stats"] = self.memory_manager.get_memory_stats()
        
        # Add safety stats if available
        if self.safety_manager:
            status["safety_stats"] = self.safety_manager.get_safety_stats()
        
        return status
    
    async def _initialize_memory(self) -> None:
        """Initialize memory management system"""
        try:
            memory_config = self.config.get("memory", {})
            self.memory_manager = MemoryManager(memory_config)
            await self.memory_manager.initialize()
            self.logger.info("Memory system initialized")
        except Exception as e:
            self.logger.error(f"Failed to initialize memory system: {e}")
            self.memory_manager = None
    
    async def _initialize_safety(self) -> None:
        """Initialize safety management system"""
        try:
            safety_config = self.config.get("safety", {})
            self.safety_manager = SafetyManager(safety_config)
            await self.safety_manager.initialize()
            self.logger.info("Safety system initialized")
        except Exception as e:
            self.logger.error(f"Failed to initialize safety system: {e}")
            self.safety_manager = None
    
    async def safe_process_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process task with integrated safety checks and memory recording
        
        This is the enhanced version of process_task that includes:
        1. Safety evaluation before action
        2. Memory recording of actions and results
        3. Output validation
        """
        
        if not self.is_running:
            return {
                "success": False,
                "error": "Agent is not running"
            }
        
        task_id = task.get("task_id", f"task_{uuid.uuid4().hex[:8]}")
        
        try:
            # Record task start in memory
            if self.memory_manager:
                await self._record_agent_event("task_started", {
                    "task_id": task_id,
                    "task_type": task.get("type", "unknown"),
                    "task_data": task
                })
            
            # Safety evaluation
            if self.safety_manager:
                safety_result = await self.safety_manager.evaluate_action_safety(
                    self.name, 
                    task, 
                    {"session_id": self.session_id, "action_count": self.action_count}
                )
                
                if not safety_result.approved:
                    error_msg = f"Action blocked by safety system: {safety_result.reason}"
                    self.logger.warning(error_msg)
                    
                    # Record blocked action
                    if self.memory_manager:
                        await self._record_agent_event("task_blocked", {
                            "task_id": task_id,
                            "safety_result": safety_result.model_dump(),
                            "reason": error_msg
                        })
                    
                    return {
                        "success": False,
                        "error": error_msg,
                        "safety_result": safety_result.model_dump()
                    }
                
                # Log safety conditions if any
                if safety_result.conditions:
                    self.logger.info(f"Task approved with conditions: {safety_result.conditions}")
            
            # Execute the actual task
            result = await self.process_task(task)
            self.action_count += 1
            
            # Validate output if safety system is available
            if self.safety_manager:
                output_validation = await self.safety_manager.validate_output(
                    self.name, 
                    result, 
                    {"task_id": task_id}
                )
                
                if not output_validation.approved:
                    self.logger.warning(f"Output validation failed: {output_validation.reason}")
                    result = {
                        "success": False,
                        "error": f"Output validation failed: {output_validation.reason}",
                        "original_result": result,
                        "validation_result": output_validation.model_dump()
                    }
            
            # Record task completion in memory
            if self.memory_manager:
                await self._record_agent_event("task_completed", {
                    "task_id": task_id,
                    "result": result,
                    "success": result.get("success", True)
                })
            
            return result
            
        except Exception as e:
            error_msg = f"Task processing failed: {e}"
            self.logger.error(error_msg, exc_info=True)
            
            # Record task failure in memory
            if self.memory_manager:
                await self._record_agent_event("task_failed", {
                    "task_id": task_id,
                    "error": error_msg,
                    "exception_type": type(e).__name__
                })
            
            return {
                "success": False,
                "error": error_msg
            }
    
    async def _record_agent_event(self, event_type: str, event_data: Dict[str, Any]) -> None:
        """Record agent event in episodic memory"""
        
        if not self.memory_manager:
            return
        
        try:
            entry = MemoryEntry(
                entry_id=f"{self.name}_{event_type}_{uuid.uuid4().hex[:8]}",
                layer=MemoryLayer.EPISODIC,
                namespace=f"agents/{self.name}/sessions/{self.session_id}",
                content_type="agent_event",
                data=event_data,
                metadata={
                    "agent_name": self.name,
                    "session_id": self.session_id,
                    "event_type": event_type
                },
                tags=["agent_event", event_type, self.name],
                visibility="agent"
            )
            
            await self.memory_manager.store(entry)
            
        except Exception as e:
            self.logger.warning(f"Failed to record agent event: {e}")
    
    async def store_memory(self, layer: MemoryLayer, namespace: str, content_type: str, 
                          data: Dict[str, Any], metadata: Dict[str, Any] = None,
                          tags: List[str] = None) -> Optional[str]:
        """
        Store data in memory system
        
        Convenience method for agents to store information in memory
        """
        
        if not self.memory_manager:
            self.logger.warning("Memory system not available")
            return None
        
        try:
            entry = MemoryEntry(
                entry_id=f"{self.name}_{uuid.uuid4().hex[:8]}",
                layer=layer,
                namespace=namespace,
                content_type=content_type,
                data=data,
                metadata=metadata or {},
                tags=tags or [],
                visibility="agent"
            )
            
            success = await self.memory_manager.store(entry)
            return entry.entry_id if success else None
            
        except Exception as e:
            self.logger.error(f"Failed to store memory: {e}")
            return None
    
    async def retrieve_memory(self, layer: MemoryLayer, query: Dict[str, Any]) -> List[MemoryEntry]:
        """
        Retrieve data from memory system
        
        Convenience method for agents to query memory
        """
        
        if not self.memory_manager:
            self.logger.warning("Memory system not available")
            return []
        
        try:
            return await self.memory_manager.retrieve(layer, query)
        except Exception as e:
            self.logger.error(f"Failed to retrieve memory: {e}")
            return []