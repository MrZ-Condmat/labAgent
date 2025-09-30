"""
Procedural Memory Layer

Resumable checkpoints for workflows and instrument operations.
Stores workflow state, instrument configurations, and execution context.
"""

import json
import pickle
import base64
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from pathlib import Path
from enum import Enum

from .memory_manager import BaseMemoryLayer, MemoryEntry


class WorkflowStatus(str, Enum):
    """Workflow execution status"""
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ProceduralMemory(BaseMemoryLayer):
    """
    Procedural memory layer for resumable workflow state
    
    Stores:
    - Workflow execution checkpoints
    - Instrument configuration state
    - Task graph execution state
    - Agent execution context
    - Recovery information
    """
    
    def __init__(self, layer_name: str, config: Dict[str, Any]):
        super().__init__(layer_name, config)
        
        # Checkpoint settings
        self.checkpoint_interval = timedelta(minutes=config.get("checkpoint_interval_minutes", 5))
        self.max_checkpoints_per_workflow = config.get("max_checkpoints_per_workflow", 50)
        
        # State serialization
        self.enable_pickle_serialization = config.get("enable_pickle_serialization", True)
        self.compression_enabled = config.get("compression_enabled", False)
        
        # Retention settings
        self.completed_workflow_ttl = timedelta(days=config.get("completed_workflow_ttl_days", 7))
        self.failed_workflow_ttl = timedelta(days=config.get("failed_workflow_ttl_days", 30))
        
        self._entries_cache: Dict[str, MemoryEntry] = {}
        self._workflow_index: Dict[str, List[str]] = {}  # workflow_id -> [checkpoint_entry_ids]
        self._status_index: Dict[WorkflowStatus, List[str]] = {
            status: [] for status in WorkflowStatus
        }
        
        # Load existing entries
        self._load_entries()
    
    def _load_entries(self) -> None:
        """Load existing procedural entries from disk"""
        try:
            entries_file = self.storage_path / "entries.json"
            if entries_file.exists():
                with open(entries_file, 'r') as f:
                    data = json.load(f)
                    
                for entry_data in data.get("entries", []):
                    try:
                        # Convert datetime strings back to objects
                        if entry_data.get("created_at"):
                            entry_data["created_at"] = datetime.fromisoformat(entry_data["created_at"])
                        if entry_data.get("ttl"):
                            entry_data["ttl"] = datetime.fromisoformat(entry_data["ttl"])
                        
                        entry = MemoryEntry(**entry_data)
                        self._entries_cache[entry.entry_id] = entry
                        
                        # Build workflow index
                        workflow_id = entry.metadata.get("workflow_id", "")
                        if workflow_id:
                            if workflow_id not in self._workflow_index:
                                self._workflow_index[workflow_id] = []
                            self._workflow_index[workflow_id].append(entry.entry_id)
                        
                        # Build status index
                        status = entry.metadata.get("status", "")
                        if status in [s.value for s in WorkflowStatus]:
                            workflow_status = WorkflowStatus(status)
                            self._status_index[workflow_status].append(entry.entry_id)
                        
                    except Exception as e:
                        self.logger.warning(f"Skipping invalid procedural entry: {e}")
                
                self.logger.info(f"Loaded {len(self._entries_cache)} procedural entries")
                
        except Exception as e:
            self.logger.error(f"Error loading procedural entries: {e}")
    
    def _convert_datetimes_to_str(self, obj):
        """Recursively convert datetime objects to ISO format strings"""
        if isinstance(obj, datetime):
            return obj.isoformat()
        elif isinstance(obj, dict):
            return {key: self._convert_datetimes_to_str(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_datetimes_to_str(item) for item in obj]
        else:
            return obj
    
    def _save_entries(self) -> None:
        """Save entries to disk"""
        try:
            entries_data = []
            for entry in self._entries_cache.values():
                entry_dict = entry.model_dump()
                
                # Recursively convert all datetime objects to strings
                entry_dict = self._convert_datetimes_to_str(entry_dict)
                
                entries_data.append(entry_dict)
            
            entries_file = self.storage_path / "entries.json"
            with open(entries_file, 'w') as f:
                json.dump({
                    "entries": entries_data,
                    "workflow_index": self._workflow_index,
                    "status_index": {k.value: v for k, v in self._status_index.items()},
                    "last_updated": datetime.now().isoformat()
                }, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Error saving procedural entries: {e}")
    
    def _serialize_state(self, state_data: Any) -> str:
        """Serialize complex state data"""
        try:
            if self.enable_pickle_serialization:
                # Use pickle for complex objects
                pickled = pickle.dumps(state_data)
                encoded = base64.b64encode(pickled).decode('utf-8')
                return encoded
            else:
                # Use JSON for simple objects
                return json.dumps(state_data)
        except Exception as e:
            self.logger.error(f"Error serializing state: {e}")
            return json.dumps({"error": "serialization_failed"})
    
    def _deserialize_state(self, serialized_data: str) -> Any:
        """Deserialize state data"""
        try:
            if self.enable_pickle_serialization:
                # Try pickle first
                decoded = base64.b64decode(serialized_data)
                return pickle.loads(decoded)
            else:
                # Use JSON
                return json.loads(serialized_data)
        except Exception as e:
            self.logger.error(f"Error deserializing state: {e}")
            return None
    
    async def store_checkpoint(self, workflow_id: str, checkpoint_data: Dict[str, Any], 
                             status: WorkflowStatus = WorkflowStatus.RUNNING) -> bool:
        """Store workflow checkpoint"""
        try:
            # Create checkpoint entry
            checkpoint_id = f"checkpoint_{workflow_id}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}"
            
            # Serialize complex state data
            serialized_state = self._serialize_state(checkpoint_data.get("state", {}))
            
            entry = MemoryEntry(
                entry_id=checkpoint_id,
                layer="procedural",
                namespace=f"workflows/{workflow_id}",
                content_type="checkpoint",
                data={
                    "workflow_id": workflow_id,
                    "checkpoint_data": checkpoint_data.get("checkpoint_data", {}),
                    "serialized_state": serialized_state,
                    "execution_context": checkpoint_data.get("execution_context", {}),
                    "recovery_info": checkpoint_data.get("recovery_info", {})
                },
                metadata={
                    "workflow_id": workflow_id,
                    "status": status.value,
                    "checkpoint_number": len(self._workflow_index.get(workflow_id, [])) + 1,
                    "can_resume": checkpoint_data.get("can_resume", True)
                },
                tags=["checkpoint", "workflow", status.value],
                visibility="agent"
            )
            
            # Set TTL based on status
            if status in [WorkflowStatus.COMPLETED]:
                entry.ttl = datetime.now() + self.completed_workflow_ttl
            elif status in [WorkflowStatus.FAILED, WorkflowStatus.CANCELLED]:
                entry.ttl = datetime.now() + self.failed_workflow_ttl
            
            # Store the checkpoint
            success = await self.store(entry)
            
            if success:
                self.logger.debug(f"Stored checkpoint for workflow {workflow_id}")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error storing checkpoint: {e}")
            return False
    
    async def get_latest_checkpoint(self, workflow_id: str) -> Optional[MemoryEntry]:
        """Get the latest checkpoint for a workflow"""
        try:
            checkpoints = await self.retrieve({
                "namespace": f"workflows/{workflow_id}",
                "content_type": "checkpoint"
            })
            
            if not checkpoints:
                return None
            
            # Return the most recent checkpoint
            return max(checkpoints, key=lambda c: c.created_at)
            
        except Exception as e:
            self.logger.error(f"Error getting latest checkpoint: {e}")
            return None
    
    async def resume_workflow_state(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Resume workflow from latest checkpoint"""
        try:
            checkpoint = await self.get_latest_checkpoint(workflow_id)
            if not checkpoint:
                return None
            
            if not checkpoint.metadata.get("can_resume", False):
                self.logger.warning(f"Workflow {workflow_id} checkpoint not resumable")
                return None
            
            # Deserialize state
            serialized_state = checkpoint.data.get("serialized_state", "{}")
            state = self._deserialize_state(serialized_state)
            
            return {
                "workflow_id": workflow_id,
                "checkpoint_id": checkpoint.entry_id,
                "state": state,
                "checkpoint_data": checkpoint.data.get("checkpoint_data", {}),
                "execution_context": checkpoint.data.get("execution_context", {}),
                "recovery_info": checkpoint.data.get("recovery_info", {}),
                "checkpoint_time": checkpoint.created_at,
                "status": checkpoint.metadata.get("status")
            }
            
        except Exception as e:
            self.logger.error(f"Error resuming workflow state: {e}")
            return None
    
    async def store(self, entry: MemoryEntry) -> bool:
        """Store procedural entry with workflow indexing"""
        try:
            # Store entry
            self._entries_cache[entry.entry_id] = entry
            
            # Update workflow index
            workflow_id = entry.metadata.get("workflow_id", "")
            if workflow_id:
                if workflow_id not in self._workflow_index:
                    self._workflow_index[workflow_id] = []
                
                self._workflow_index[workflow_id].append(entry.entry_id)
                
                # Enforce checkpoint limit per workflow
                if len(self._workflow_index[workflow_id]) > self.max_checkpoints_per_workflow:
                    # Remove oldest checkpoint
                    oldest_checkpoint_id = self._workflow_index[workflow_id].pop(0)
                    if oldest_checkpoint_id in self._entries_cache:
                        del self._entries_cache[oldest_checkpoint_id]
            
            # Update status index
            status = entry.metadata.get("status", "")
            if status in [s.value for s in WorkflowStatus]:
                workflow_status = WorkflowStatus(status)
                if entry.entry_id not in self._status_index[workflow_status]:
                    self._status_index[workflow_status].append(entry.entry_id)
            
            # Save to disk
            self._save_entries()
            
            self.logger.debug(f"Stored procedural entry {entry.entry_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error storing procedural entry: {e}")
            return False
    
    async def retrieve(self, query: Dict[str, Any]) -> List[MemoryEntry]:
        """Retrieve procedural entries by query"""
        try:
            results = []
            
            # Search by workflow ID
            if "workflow_id" in query:
                workflow_id = query["workflow_id"]
                entry_ids = self._workflow_index.get(workflow_id, [])
                for entry_id in entry_ids:
                    if entry_id in self._entries_cache:
                        entry = self._entries_cache[entry_id]
                        if self._matches_query(entry, query):
                            results.append(entry)
            
            # Search by status
            elif "status" in query:
                status = WorkflowStatus(query["status"])
                entry_ids = self._status_index.get(status, [])
                for entry_id in entry_ids:
                    if entry_id in self._entries_cache:
                        entry = self._entries_cache[entry_id]
                        if self._matches_query(entry, query):
                            results.append(entry)
            
            # General search
            else:
                for entry in self._entries_cache.values():
                    if self._matches_query(entry, query):
                        results.append(entry)
            
            # Sort by creation time (newest first)
            results.sort(key=lambda e: e.created_at, reverse=True)
            
            # Apply limit
            limit = query.get("limit", 100)
            return results[:limit]
            
        except Exception as e:
            self.logger.error(f"Error retrieving procedural entries: {e}")
            return []
    
    async def delete(self, entry_id: str) -> bool:
        """Delete procedural entry and update indices"""
        try:
            if entry_id not in self._entries_cache:
                self.logger.warning(f"Procedural entry {entry_id} not found")
                return False
            
            entry = self._entries_cache[entry_id]
            
            # Remove from workflow index
            workflow_id = entry.metadata.get("workflow_id", "")
            if workflow_id in self._workflow_index:
                if entry_id in self._workflow_index[workflow_id]:
                    self._workflow_index[workflow_id].remove(entry_id)
                # Clean up empty workflow entries
                if not self._workflow_index[workflow_id]:
                    del self._workflow_index[workflow_id]
            
            # Remove from status index
            status = entry.metadata.get("status", "")
            if status in [s.value for s in WorkflowStatus]:
                workflow_status = WorkflowStatus(status)
                if entry_id in self._status_index[workflow_status]:
                    self._status_index[workflow_status].remove(entry_id)
            
            # Remove entry
            del self._entries_cache[entry_id]
            self._save_entries()
            
            self.logger.debug(f"Deleted procedural entry {entry_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error deleting procedural entry: {e}")
            return False
    
    async def cleanup(self) -> int:
        """Cleanup expired procedural entries"""
        initial_count = len(self._entries_cache)
        
        now = datetime.now()
        expired_ids = []
        
        for entry_id, entry in self._entries_cache.items():
            if entry.ttl and entry.ttl < now:
                expired_ids.append(entry_id)
        
        # Delete expired entries
        for entry_id in expired_ids:
            await self.delete(entry_id)
        
        final_count = len(self._entries_cache)
        cleaned = initial_count - final_count
        
        if cleaned > 0:
            self.logger.info(f"Cleaned {cleaned} expired procedural entries")
        
        return cleaned
    
    def _matches_query(self, entry: MemoryEntry, query: Dict[str, Any]) -> bool:
        """Check if entry matches query criteria"""
        
        # Filter by namespace
        if "namespace" in query:
            if entry.namespace != query["namespace"]:
                return False
        
        # Filter by content type
        if "content_type" in query:
            if entry.content_type != query["content_type"]:
                return False
        
        # Filter by workflow status
        if "status" in query:
            entry_status = entry.metadata.get("status", "")
            if entry_status != query["status"]:
                return False
        
        # Filter by resumable flag
        if "can_resume" in query:
            can_resume = entry.metadata.get("can_resume", False)
            if can_resume != query["can_resume"]:
                return False
        
        # Filter by tags
        if "tags" in query:
            query_tags = query["tags"]
            if isinstance(query_tags, str):
                query_tags = [query_tags]
            
            if not any(tag in entry.tags for tag in query_tags):
                return False
        
        return True
    
    def get_stats(self) -> Dict[str, Any]:
        """Get procedural memory statistics"""
        status_counts = {
            status.value: len(entry_ids) 
            for status, entry_ids in self._status_index.items()
        }
        
        active_workflows = len([
            workflow_id for workflow_id, entry_ids in self._workflow_index.items() 
            if entry_ids
        ])
        
        return {
            "total_entries": len(self._entries_cache),
            "active_workflows": active_workflows,
            "status_distribution": status_counts,
            "max_checkpoints_per_workflow": self.max_checkpoints_per_workflow,
            "pickle_serialization_enabled": self.enable_pickle_serialization
        }