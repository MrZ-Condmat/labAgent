"""
Central memory management system for agents

Implements 4-layer architecture with namespaced storage and audit trails.
"""

import json
import os
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
from enum import Enum
from pydantic import BaseModel, Field
from abc import ABC, abstractmethod

from ..utils.logger import get_logger


class MemoryLayer(str, Enum):
    """Memory layer types"""
    EPISODIC = "episodic"      # TTL-based temporary memory
    SEMANTIC = "semantic"      # Vector/RAG persistent knowledge  
    PROCEDURAL = "procedural"  # Resumable workflow state
    ARTIFACTS = "artifacts"    # Content-addressed storage


class MemoryEntry(BaseModel):
    """Standard memory entry format"""
    entry_id: str = Field(..., description="Unique entry identifier")
    layer: MemoryLayer = Field(..., description="Memory layer")
    namespace: str = Field(..., description="Namespace for organization")
    content_type: str = Field(..., description="Type of content")
    data: Dict[str, Any] = Field(default_factory=dict, description="Entry data")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Entry metadata")
    created_at: datetime = Field(default_factory=datetime.now)
    ttl: Optional[datetime] = Field(None, description="Time-to-live for episodic memory")
    tags: List[str] = Field(default_factory=list)
    visibility: str = Field(default="agent", description="Visibility scope")
    lineage: Dict[str, Any] = Field(default_factory=dict, description="Provenance tracking")


class BaseMemoryLayer(ABC):
    """Abstract base class for memory layers"""
    
    def __init__(self, layer_name: str, config: Dict[str, Any]):
        self.layer_name = layer_name
        self.config = config
        self.logger = get_logger(f"memory.{layer_name}")
        self.storage_path = Path(config.get("storage_path", f"./lab_agent/memory/{layer_name}"))
        self.storage_path.mkdir(parents=True, exist_ok=True)
    
    @abstractmethod
    async def store(self, entry: MemoryEntry) -> bool:
        """Store memory entry"""
        pass
    
    @abstractmethod
    async def retrieve(self, query: Dict[str, Any]) -> List[MemoryEntry]:
        """Retrieve memory entries"""
        pass
    
    @abstractmethod
    async def delete(self, entry_id: str) -> bool:
        """Delete memory entry"""
        pass
    
    @abstractmethod
    async def cleanup(self) -> int:
        """Cleanup expired/invalid entries"""
        pass


class MemoryManager:
    """
    Central memory management system
    
    Manages all 4 memory layers with unified interface and policy enforcement.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = get_logger("memory.manager")
        
        # Memory layers
        self.layers: Dict[MemoryLayer, BaseMemoryLayer] = {}
        
        # Namespace policies
        self.namespace_policies = config.get("namespace_policies", {})
        
        # Retention policies
        self.retention_policies = config.get("retention_policies", {
            MemoryLayer.EPISODIC: timedelta(days=30),
            MemoryLayer.SEMANTIC: None,  # Persistent
            MemoryLayer.PROCEDURAL: timedelta(days=90),
            MemoryLayer.ARTIFACTS: None  # Persistent
        })
    
    async def initialize(self) -> None:
        """Initialize memory layers"""
        from .episodic_memory import EpisodicMemory
        from .semantic_memory import SemanticMemory
        from .procedural_memory import ProceduralMemory
        from .artifact_store import ArtifactStore
        
        layer_configs = self.config.get("layers", {})
        
        # Initialize each layer
        self.layers[MemoryLayer.EPISODIC] = EpisodicMemory(
            "episodic", 
            layer_configs.get("episodic", {})
        )
        
        self.layers[MemoryLayer.SEMANTIC] = SemanticMemory(
            "semantic",
            layer_configs.get("semantic", {})
        )
        
        self.layers[MemoryLayer.PROCEDURAL] = ProceduralMemory(
            "procedural",
            layer_configs.get("procedural", {})
        )
        
        self.layers[MemoryLayer.ARTIFACTS] = ArtifactStore(
            "artifacts", 
            layer_configs.get("artifacts", {})
        )
        
        self.logger.info("Memory manager initialized with 4 layers")
    
    async def store(self, entry: MemoryEntry) -> bool:
        """Store entry in appropriate layer"""
        try:
            # Validate namespace
            if not self._validate_namespace(entry.namespace, entry.layer):
                self.logger.error(f"Invalid namespace: {entry.namespace} for layer {entry.layer}")
                return False
            
            # Apply TTL policy for episodic layer
            if entry.layer == MemoryLayer.EPISODIC and not entry.ttl:
                retention = self.retention_policies.get(MemoryLayer.EPISODIC)
                if retention:
                    entry.ttl = datetime.now() + retention
            
            # Store in appropriate layer
            layer = self.layers.get(entry.layer)
            if not layer:
                self.logger.error(f"Unknown memory layer: {entry.layer}")
                return False
            
            success = await layer.store(entry)
            
            if success:
                self.logger.info(f"Stored entry {entry.entry_id} in {entry.layer}")
            else:
                self.logger.error(f"Failed to store entry {entry.entry_id} in {entry.layer}")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error storing memory entry: {e}")
            return False
    
    async def retrieve(self, layer: MemoryLayer, query: Dict[str, Any]) -> List[MemoryEntry]:
        """Retrieve entries from specific layer"""
        try:
            memory_layer = self.layers.get(layer)
            if not memory_layer:
                self.logger.error(f"Unknown memory layer: {layer}")
                return []
            
            entries = await memory_layer.retrieve(query)
            
            # Filter by visibility if specified
            if "visibility" in query:
                entries = [e for e in entries if e.visibility == query["visibility"]]
            
            self.logger.info(f"Retrieved {len(entries)} entries from {layer}")
            return entries
            
        except Exception as e:
            self.logger.error(f"Error retrieving from {layer}: {e}")
            return []
    
    async def search_across_layers(self, query: Dict[str, Any]) -> Dict[MemoryLayer, List[MemoryEntry]]:
        """Search across multiple memory layers"""
        results = {}
        
        target_layers = query.get("layers", list(self.layers.keys()))
        
        for layer in target_layers:
            if layer in self.layers:
                results[layer] = await self.retrieve(layer, query)
        
        return results
    
    async def delete(self, layer: MemoryLayer, entry_id: str) -> bool:
        """Delete entry from specific layer"""
        try:
            memory_layer = self.layers.get(layer)
            if not memory_layer:
                self.logger.error(f"Unknown memory layer: {layer}")
                return False
            
            success = await memory_layer.delete(entry_id)
            
            if success:
                self.logger.info(f"Deleted entry {entry_id} from {layer}")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error deleting from {layer}: {e}")
            return False
    
    async def cleanup_all_layers(self) -> Dict[MemoryLayer, int]:
        """Run cleanup on all memory layers"""
        results = {}
        
        for layer_type, layer in self.layers.items():
            try:
                cleaned = await layer.cleanup()
                results[layer_type] = cleaned
                self.logger.info(f"Cleaned {cleaned} entries from {layer_type}")
            except Exception as e:
                self.logger.error(f"Error cleaning {layer_type}: {e}")
                results[layer_type] = 0
        
        return results
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get memory system statistics"""
        stats = {
            "layers": len(self.layers),
            "retention_policies": {str(k): str(v) for k, v in self.retention_policies.items()},
            "namespace_policies": self.namespace_policies,
            "initialized": len(self.layers) == 4
        }
        
        return stats
    
    def _validate_namespace(self, namespace: str, layer: MemoryLayer) -> bool:
        """Validate namespace according to policies"""
        
        # Basic format validation
        if not namespace or not isinstance(namespace, str):
            return False
        
        # Check against namespace policies if defined
        layer_policies = self.namespace_policies.get(str(layer), {})
        
        if "allowed_prefixes" in layer_policies:
            allowed = layer_policies["allowed_prefixes"]
            if not any(namespace.startswith(prefix) for prefix in allowed):
                return False
        
        if "forbidden_prefixes" in layer_policies:
            forbidden = layer_policies["forbidden_prefixes"]
            if any(namespace.startswith(prefix) for prefix in forbidden):
                return False
        
        return True
    
    async def shutdown(self) -> None:
        """Cleanup and shutdown memory manager"""
        self.logger.info("Shutting down memory manager")
        
        # Run final cleanup
        await self.cleanup_all_layers()
        
        # Clear references
        self.layers.clear()