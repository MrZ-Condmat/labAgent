"""
Episodic Memory Layer

TTL-based memory for temporary state, task logs, and chat turns.
Automatically expires entries based on retention policies.
"""

import json
import os
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from pathlib import Path

from .memory_manager import BaseMemoryLayer, MemoryEntry


class EpisodicMemory(BaseMemoryLayer):
    """
    Episodic memory layer for temporary, time-bound information
    
    Stores:
    - Task execution logs  
    - Chat conversation history
    - Temporary agent state
    - Short-term observations
    """
    
    def __init__(self, layer_name: str, config: Dict[str, Any]):
        super().__init__(layer_name, config)
        
        # TTL settings
        self.default_ttl = timedelta(days=config.get("default_ttl_days", 30))
        self.max_ttl = timedelta(days=config.get("max_ttl_days", 90))
        
        # Storage settings
        self.max_entries = config.get("max_entries", 10000)
        self.cleanup_interval = timedelta(hours=config.get("cleanup_interval_hours", 24))
        
        self._last_cleanup = datetime.now()
        self._entries_cache: Dict[str, MemoryEntry] = {}
        
        # Load existing entries
        self._load_entries()
    
    def _load_entries(self) -> None:
        """Load existing episodic entries from disk"""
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
                        
                        # Skip expired entries
                        if entry.ttl and entry.ttl < datetime.now():
                            continue
                            
                        self._entries_cache[entry.entry_id] = entry
                        
                    except Exception as e:
                        self.logger.warning(f"Skipping invalid entry: {e}")
                        
                self.logger.info(f"Loaded {len(self._entries_cache)} episodic entries")
                
        except Exception as e:
            self.logger.error(f"Error loading episodic entries: {e}")
    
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
                    "last_updated": datetime.now().isoformat()
                }, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Error saving episodic entries: {e}")
    
    async def store(self, entry: MemoryEntry) -> bool:
        """Store episodic entry with TTL"""
        try:
            # Set default TTL if not provided
            if not entry.ttl:
                entry.ttl = datetime.now() + self.default_ttl
            
            # Enforce max TTL
            max_allowed_ttl = datetime.now() + self.max_ttl
            if entry.ttl > max_allowed_ttl:
                entry.ttl = max_allowed_ttl
                self.logger.warning(f"Entry {entry.entry_id} TTL capped to max allowed")
            
            # Check capacity
            if len(self._entries_cache) >= self.max_entries:
                # Remove oldest entries
                await self._enforce_capacity()
            
            # Store entry
            self._entries_cache[entry.entry_id] = entry
            self._save_entries()
            
            self.logger.debug(f"Stored episodic entry {entry.entry_id} with TTL {entry.ttl}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error storing episodic entry: {e}")
            return False
    
    async def retrieve(self, query: Dict[str, Any]) -> List[MemoryEntry]:
        """Retrieve episodic entries by query"""
        try:
            # Auto-cleanup expired entries
            await self._cleanup_expired()
            
            results = []
            
            for entry in self._entries_cache.values():
                if self._matches_query(entry, query):
                    results.append(entry)
            
            # Sort by creation time (newest first)
            results.sort(key=lambda e: e.created_at, reverse=True)
            
            # Apply limit
            limit = query.get("limit", 100)
            return results[:limit]
            
        except Exception as e:
            self.logger.error(f"Error retrieving episodic entries: {e}")
            return []
    
    async def delete(self, entry_id: str) -> bool:
        """Delete specific episodic entry"""
        try:
            if entry_id in self._entries_cache:
                del self._entries_cache[entry_id]
                self._save_entries()
                self.logger.debug(f"Deleted episodic entry {entry_id}")
                return True
            else:
                self.logger.warning(f"Episodic entry {entry_id} not found")
                return False
                
        except Exception as e:
            self.logger.error(f"Error deleting episodic entry: {e}")
            return False
    
    async def cleanup(self) -> int:
        """Cleanup expired and excess entries"""
        initial_count = len(self._entries_cache)
        
        # Clean expired entries
        await self._cleanup_expired()
        
        # Enforce capacity limits  
        await self._enforce_capacity()
        
        final_count = len(self._entries_cache)
        cleaned = initial_count - final_count
        
        if cleaned > 0:
            self._save_entries()
            self.logger.info(f"Cleaned {cleaned} episodic entries")
        
        self._last_cleanup = datetime.now()
        return cleaned
    
    async def _cleanup_expired(self) -> int:
        """Remove expired entries"""
        now = datetime.now()
        expired_ids = []
        
        for entry_id, entry in self._entries_cache.items():
            if entry.ttl and entry.ttl < now:
                expired_ids.append(entry_id)
        
        for entry_id in expired_ids:
            del self._entries_cache[entry_id]
        
        return len(expired_ids)
    
    async def _enforce_capacity(self) -> int:
        """Remove oldest entries if over capacity"""
        if len(self._entries_cache) <= self.max_entries:
            return 0
        
        # Sort by creation time and remove oldest
        entries_by_age = sorted(
            self._entries_cache.items(), 
            key=lambda x: x[1].created_at
        )
        
        to_remove = len(self._entries_cache) - self.max_entries
        removed_count = 0
        
        for entry_id, _ in entries_by_age[:to_remove]:
            del self._entries_cache[entry_id]
            removed_count += 1
        
        return removed_count
    
    def _matches_query(self, entry: MemoryEntry, query: Dict[str, Any]) -> bool:
        """Check if entry matches query criteria"""
        
        # Filter by namespace
        if "namespace" in query:
            if entry.namespace != query["namespace"]:
                return False
        
        # Filter by namespace prefix
        if "namespace_prefix" in query:
            if not entry.namespace.startswith(query["namespace_prefix"]):
                return False
        
        # Filter by content type
        if "content_type" in query:
            if entry.content_type != query["content_type"]:
                return False
        
        # Filter by tags
        if "tags" in query:
            query_tags = query["tags"]
            if isinstance(query_tags, str):
                query_tags = [query_tags]
            
            if not any(tag in entry.tags for tag in query_tags):
                return False
        
        # Filter by time range
        if "created_after" in query:
            after_time = query["created_after"]
            if isinstance(after_time, str):
                after_time = datetime.fromisoformat(after_time)
            if entry.created_at < after_time:
                return False
        
        if "created_before" in query:
            before_time = query["created_before"]
            if isinstance(before_time, str):
                before_time = datetime.fromisoformat(before_time)
            if entry.created_at > before_time:
                return False
        
        # Filter by visibility
        if "visibility" in query:
            if entry.visibility != query["visibility"]:
                return False
        
        return True
    
    def get_stats(self) -> Dict[str, Any]:
        """Get episodic memory statistics"""
        now = datetime.now()
        
        expired_count = sum(
            1 for entry in self._entries_cache.values() 
            if entry.ttl and entry.ttl < now
        )
        
        namespaces = set(entry.namespace for entry in self._entries_cache.values())
        content_types = set(entry.content_type for entry in self._entries_cache.values())
        
        return {
            "total_entries": len(self._entries_cache),
            "expired_entries": expired_count,
            "capacity_utilization": len(self._entries_cache) / self.max_entries,
            "unique_namespaces": len(namespaces),
            "unique_content_types": len(content_types),
            "last_cleanup": self._last_cleanup.isoformat()
        }