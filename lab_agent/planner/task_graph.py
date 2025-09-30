"""
Simple Task Graph classes for lab agent planning

Provides basic DAG structure for task representation without complex state management.
"""

from typing import Dict, List, Any, Optional
from datetime import datetime
from pydantic import BaseModel, Field
from enum import Enum


class RunLevel(str, Enum):
    """Execution safety levels"""
    DRY_RUN = "dry-run"
    SIM = "sim"
    LIVE = "live"


class TaskStatus(str, Enum):
    """Task execution status"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Priority(str, Enum):
    """Task priority levels"""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class TaskNode(BaseModel):
    """Simple task node in the DAG"""
    node_id: str = Field(..., description="Unique node identifier")
    agent: str = Field(..., description="Agent pod assignment (e.g., worker.cooldown)")
    tools: List[str] = Field(default_factory=list, description="Required MCP tools")
    params: Dict[str, Any] = Field(default_factory=dict, description="Node parameters")
    guards: List[str] = Field(default_factory=list, description="Safety guards")
    on_success: List[str] = Field(default_factory=list, description="Success continuation nodes")
    on_fail: List[str] = Field(default_factory=list, description="Failure handling nodes")
    status: TaskStatus = Field(default=TaskStatus.PENDING, description="Current status")
    
    class Config:
        use_enum_values = True


class TaskSpec(BaseModel):
    """Task specification"""
    task_id: str = Field(..., description="Unique task identifier")
    goal: str = Field(..., description="High-level task objective")
    owner: str = Field(..., description="Task owner/requestor")
    priority: Priority = Field(default=Priority.NORMAL, description="Task priority")
    runlevel: RunLevel = Field(default=RunLevel.DRY_RUN, description="Execution safety level")
    constraints: List[str] = Field(default_factory=list, description="Execution constraints")
    tags: List[str] = Field(default_factory=list, description="Classification tags")
    created_at: datetime = Field(default_factory=datetime.now)
    
    class Config:
        use_enum_values = True


class TaskGraph(BaseModel):
    """Directed Acyclic Graph of tasks"""
    graph_id: str = Field(..., description="Unique graph identifier")
    task_spec: TaskSpec = Field(..., description="Original task specification")
    nodes: Dict[str, TaskNode] = Field(default_factory=dict, description="Graph nodes")
    entry_points: List[str] = Field(default_factory=list, description="Starting nodes")
    estimated_duration: Optional[str] = Field(None, description="Estimated execution time")
    safety_requirements: List[str] = Field(default_factory=list, description="Safety requirements")
    created_at: datetime = Field(default_factory=datetime.now)
    
    def add_node(self, node: TaskNode) -> None:
        """Add a node to the graph"""
        self.nodes[node.node_id] = node
    
    def get_entry_points(self) -> List[str]:
        """Get nodes with no dependencies (entry points)"""
        if self.entry_points:
            return self.entry_points
        
        # Find nodes that aren't referenced by any on_success/on_fail
        all_references = set()
        for node in self.nodes.values():
            all_references.update(node.on_success)
            all_references.update(node.on_fail)
        
        entry_points = [node_id for node_id in self.nodes.keys() 
                       if node_id not in all_references]
        return entry_points
    
    def get_dependencies(self, node_id: str) -> List[str]:
        """Get nodes that must complete before this node can start"""
        dependencies = []
        for other_node_id, node in self.nodes.items():
            if node_id in node.on_success or node_id in node.on_fail:
                dependencies.append(other_node_id)
        return dependencies
    
    def validate(self) -> List[str]:
        """Validate the task graph structure"""
        errors = []
        
        # Check for empty graph
        if not self.nodes:
            errors.append("Graph has no nodes")
            return errors
        
        # Check for unreachable nodes
        entry_points = self.get_entry_points()
        if not entry_points:
            errors.append("No entry points found - possible circular dependency")
        
        # Check for invalid references
        all_node_ids = set(self.nodes.keys())
        for node in self.nodes.values():
            for ref in node.on_success + node.on_fail:
                if ref not in all_node_ids:
                    errors.append(f"Node '{node.node_id}' references unknown node '{ref}'")
        
        # Check for required fields
        for node in self.nodes.values():
            if not node.agent:
                errors.append(f"Node '{node.node_id}' missing agent assignment")
        
        return errors
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            "graph_id": self.graph_id,
            "task_spec": self.task_spec.model_dump(),
            "nodes": {node_id: node.model_dump() for node_id, node in self.nodes.items()},
            "entry_points": self.entry_points,
            "estimated_duration": self.estimated_duration,
            "safety_requirements": self.safety_requirements,
            "created_at": self.created_at.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskGraph":
        """Create from dictionary"""
        task_spec = TaskSpec(**data["task_spec"])
        
        graph = cls(
            graph_id=data["graph_id"],
            task_spec=task_spec,
            entry_points=data.get("entry_points", []),
            estimated_duration=data.get("estimated_duration"),
            safety_requirements=data.get("safety_requirements", []),
            created_at=datetime.fromisoformat(data["created_at"])
        )
        
        # Add nodes
        for node_id, node_data in data["nodes"].items():
            node = TaskNode(**node_data)
            graph.add_node(node)
        
        return graph
    
    class Config:
        use_enum_values = True