"""
Artifact Store Layer

Content-addressed storage for datasets, plots, reports, and files.
Provides immutable storage with versioning and lineage tracking.
"""

import json
import hashlib
import shutil
from datetime import datetime
from typing import Dict, Any, List, Optional, BinaryIO
from pathlib import Path

from .memory_manager import BaseMemoryLayer, MemoryEntry


class ArtifactStore(BaseMemoryLayer):
    """
    Artifact store layer for content-addressed file storage
    
    Stores:
    - Dataset files (HDF5, CSV, JSON)
    - Generated plots and visualizations  
    - Reports and documents
    - Configuration files
    - Raw experimental data
    """
    
    def __init__(self, layer_name: str, config: Dict[str, Any]):
        super().__init__(layer_name, config)
        
        # Storage settings
        self.artifacts_path = self.storage_path / "artifacts"
        self.artifacts_path.mkdir(exist_ok=True)
        
        self.metadata_path = self.storage_path / "metadata"
        self.metadata_path.mkdir(exist_ok=True)
        
        # Content addressing
        self.hash_algorithm = config.get("hash_algorithm", "sha256")
        self.use_content_addressing = config.get("use_content_addressing", True)
        
        # Storage limits
        self.max_file_size = config.get("max_file_size_mb", 100) * 1024 * 1024  # Convert to bytes
        self.max_total_size = config.get("max_total_size_gb", 10) * 1024**3  # Convert to bytes
        
        # Compression and deduplication
        self.enable_compression = config.get("enable_compression", False)
        self.enable_deduplication = config.get("enable_deduplication", True)
        
        self._entries_cache: Dict[str, MemoryEntry] = {}
        self._content_hash_index: Dict[str, str] = {}  # content_hash -> entry_id
        self._artifact_paths: Dict[str, Path] = {}  # entry_id -> file_path
        self._total_storage_used = 0
        
        # Load existing entries
        self._load_entries()
        self._calculate_storage_usage()
    
    def _load_entries(self) -> None:
        """Load existing artifact entries from disk"""
        try:
            entries_file = self.metadata_path / "entries.json"
            if entries_file.exists():
                with open(entries_file, 'r') as f:
                    data = json.load(f)
                    
                for entry_data in data.get("entries", []):
                    try:
                        # Convert datetime strings back to objects
                        if entry_data.get("created_at"):
                            entry_data["created_at"] = datetime.fromisoformat(entry_data["created_at"])
                        
                        entry = MemoryEntry(**entry_data)
                        self._entries_cache[entry.entry_id] = entry
                        
                        # Build content hash index
                        content_hash = entry.metadata.get("content_hash", "")
                        if content_hash:
                            self._content_hash_index[content_hash] = entry.entry_id
                        
                        # Build artifact path index
                        artifact_path = entry.metadata.get("artifact_path", "")
                        if artifact_path:
                            self._artifact_paths[entry.entry_id] = Path(artifact_path)
                        
                    except Exception as e:
                        self.logger.warning(f"Skipping invalid artifact entry: {e}")
                
                self.logger.info(f"Loaded {len(self._entries_cache)} artifact entries")
                
        except Exception as e:
            self.logger.error(f"Error loading artifact entries: {e}")
    
    def _save_entries(self) -> None:
        """Save entries to disk"""
        try:
            entries_data = []
            for entry in self._entries_cache.values():
                entry_dict = entry.model_dump()
                
                # Convert datetime objects to strings
                if entry_dict.get("created_at"):
                    entry_dict["created_at"] = entry_dict["created_at"].isoformat()
                
                entries_data.append(entry_dict)
            
            entries_file = self.metadata_path / "entries.json"
            with open(entries_file, 'w') as f:
                json.dump({
                    "entries": entries_data,
                    "content_hash_index": self._content_hash_index,
                    "storage_stats": {
                        "total_artifacts": len(self._entries_cache),
                        "total_size_bytes": self._total_storage_used,
                        "last_updated": datetime.now().isoformat()
                    }
                }, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Error saving artifact entries: {e}")
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate content hash of a file"""
        hash_obj = hashlib.new(self.hash_algorithm)
        
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hash_obj.update(chunk)
        
        return hash_obj.hexdigest()
    
    def _calculate_storage_usage(self) -> None:
        """Calculate total storage usage"""
        total_size = 0
        
        for entry_id, artifact_path in self._artifact_paths.items():
            if artifact_path.exists():
                total_size += artifact_path.stat().st_size
            else:
                self.logger.warning(f"Artifact file not found: {artifact_path}")
        
        self._total_storage_used = total_size
    
    def _get_artifact_path(self, content_hash: str, file_extension: str = "") -> Path:
        """Generate content-addressed file path"""
        if self.use_content_addressing:
            # Use first 2 chars as subdirectory for distribution
            subdir = content_hash[:2]
            filename = content_hash[2:] + file_extension
            return self.artifacts_path / subdir / filename
        else:
            # Use timestamp-based naming
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            return self.artifacts_path / f"{timestamp}{file_extension}"
    
    async def store_file(self, file_path: Path, namespace: str, 
                        metadata: Dict[str, Any] = None) -> Optional[str]:
        """Store a file as an artifact and return entry ID"""
        try:
            if not file_path.exists():
                self.logger.error(f"Source file not found: {file_path}")
                return None
            
            # Check file size limit
            file_size = file_path.stat().st_size
            if file_size > self.max_file_size:
                self.logger.error(f"File too large: {file_size} bytes > {self.max_file_size}")
                return None
            
            # Check total storage limit
            if self._total_storage_used + file_size > self.max_total_size:
                self.logger.error("Total storage limit exceeded")
                return None
            
            # Calculate content hash
            content_hash = self._calculate_file_hash(file_path)
            
            # Check for existing artifact with same content
            if self.enable_deduplication and content_hash in self._content_hash_index:
                existing_entry_id = self._content_hash_index[content_hash]
                self.logger.info(f"Duplicate content detected, referencing existing artifact {existing_entry_id}")
                return existing_entry_id
            
            # Determine target path
            file_extension = file_path.suffix
            target_path = self._get_artifact_path(content_hash, file_extension)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Copy file to artifact store
            shutil.copy2(file_path, target_path)
            
            # Create artifact entry
            entry_id = f"artifact_{content_hash[:16]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            entry_metadata = metadata or {}
            entry_metadata.update({
                "content_hash": content_hash,
                "artifact_path": str(target_path),
                "original_path": str(file_path),
                "file_size": file_size,
                "file_extension": file_extension,
                "mime_type": self._get_mime_type(file_path),
                "hash_algorithm": self.hash_algorithm
            })
            
            entry = MemoryEntry(
                entry_id=entry_id,
                layer="artifacts",
                namespace=namespace,
                content_type="file_artifact",
                data={
                    "artifact_path": str(target_path),
                    "content_hash": content_hash,
                    "original_filename": file_path.name
                },
                metadata=entry_metadata,
                tags=["artifact", "file", file_extension.lstrip('.')],
                visibility="lab"
            )
            
            # Store the entry
            success = await self.store(entry)
            
            if success:
                self.logger.info(f"Stored artifact {entry_id} from {file_path}")
                return entry_id
            else:
                # Cleanup on failure
                if target_path.exists():
                    target_path.unlink()
                return None
            
        except Exception as e:
            self.logger.error(f"Error storing artifact: {e}")
            return None
    
    async def retrieve_file(self, entry_id: str, output_path: Optional[Path] = None) -> Optional[Path]:
        """Retrieve artifact file by entry ID"""
        try:
            if entry_id not in self._entries_cache:
                self.logger.error(f"Artifact entry {entry_id} not found")
                return None
            
            entry = self._entries_cache[entry_id]
            artifact_path = self._artifact_paths.get(entry_id)
            
            if not artifact_path or not artifact_path.exists():
                self.logger.error(f"Artifact file not found: {artifact_path}")
                return None
            
            if output_path:
                # Copy to specified location
                output_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(artifact_path, output_path)
                self.logger.info(f"Retrieved artifact {entry_id} to {output_path}")
                return output_path
            else:
                # Return direct path to artifact
                return artifact_path
            
        except Exception as e:
            self.logger.error(f"Error retrieving artifact: {e}")
            return None
    
    async def store(self, entry: MemoryEntry) -> bool:
        """Store artifact entry with content addressing"""
        try:
            # Store entry
            self._entries_cache[entry.entry_id] = entry
            
            # Update content hash index
            content_hash = entry.metadata.get("content_hash", "")
            if content_hash:
                self._content_hash_index[content_hash] = entry.entry_id
            
            # Update artifact path index
            artifact_path = entry.metadata.get("artifact_path", "")
            if artifact_path:
                self._artifact_paths[entry.entry_id] = Path(artifact_path)
            
            # Update storage usage
            file_size = entry.metadata.get("file_size", 0)
            self._total_storage_used += file_size
            
            # Save to disk
            self._save_entries()
            
            self.logger.debug(f"Stored artifact entry {entry.entry_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error storing artifact entry: {e}")
            return False
    
    async def retrieve(self, query: Dict[str, Any]) -> List[MemoryEntry]:
        """Retrieve artifact entries by query"""
        try:
            results = []
            
            # Search by content hash
            if "content_hash" in query:
                content_hash = query["content_hash"]
                entry_id = self._content_hash_index.get(content_hash)
                if entry_id and entry_id in self._entries_cache:
                    results.append(self._entries_cache[entry_id])
            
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
            self.logger.error(f"Error retrieving artifacts: {e}")
            return []
    
    async def delete(self, entry_id: str, remove_file: bool = False) -> bool:
        """Delete artifact entry and optionally the file"""
        try:
            if entry_id not in self._entries_cache:
                self.logger.warning(f"Artifact entry {entry_id} not found")
                return False
            
            entry = self._entries_cache[entry_id]
            
            # Remove from content hash index
            content_hash = entry.metadata.get("content_hash", "")
            if content_hash in self._content_hash_index:
                del self._content_hash_index[content_hash]
            
            # Remove file if requested
            if remove_file:
                artifact_path = self._artifact_paths.get(entry_id)
                if artifact_path and artifact_path.exists():
                    artifact_path.unlink()
                    self.logger.info(f"Deleted artifact file: {artifact_path}")
            
            # Remove from artifact path index
            if entry_id in self._artifact_paths:
                del self._artifact_paths[entry_id]
            
            # Update storage usage
            file_size = entry.metadata.get("file_size", 0)
            self._total_storage_used -= file_size
            
            # Remove entry
            del self._entries_cache[entry_id]
            self._save_entries()
            
            self.logger.debug(f"Deleted artifact entry {entry_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error deleting artifact: {e}")
            return False
    
    async def cleanup(self) -> int:
        """Cleanup orphaned files and invalid entries"""
        initial_count = len(self._entries_cache)
        cleaned = 0
        
        # Find entries with missing files
        missing_files = []
        for entry_id, artifact_path in self._artifact_paths.items():
            if not artifact_path.exists():
                missing_files.append(entry_id)
        
        # Remove entries with missing files
        for entry_id in missing_files:
            await self.delete(entry_id, remove_file=False)
            cleaned += 1
        
        # Find orphaned files (files without entries)
        orphaned_files = []
        existing_paths = set(self._artifact_paths.values())
        
        for artifact_file in self.artifacts_path.rglob("*"):
            if artifact_file.is_file() and artifact_file not in existing_paths:
                orphaned_files.append(artifact_file)
        
        # Remove orphaned files
        for orphaned_file in orphaned_files:
            try:
                orphaned_file.unlink()
                cleaned += 1
                self.logger.info(f"Removed orphaned file: {orphaned_file}")
            except Exception as e:
                self.logger.warning(f"Failed to remove orphaned file {orphaned_file}: {e}")
        
        # Recalculate storage usage
        self._calculate_storage_usage()
        
        if cleaned > 0:
            self._save_entries()
            self.logger.info(f"Cleaned {cleaned} items from artifact store")
        
        return cleaned
    
    def _matches_query(self, entry: MemoryEntry, query: Dict[str, Any]) -> bool:
        """Check if entry matches query criteria"""
        
        # Filter by namespace
        if "namespace" in query:
            if entry.namespace != query["namespace"]:
                return False
        
        # Filter by file extension
        if "file_extension" in query:
            entry_ext = entry.metadata.get("file_extension", "")
            query_ext = query["file_extension"]
            if not query_ext.startswith('.'):
                query_ext = '.' + query_ext
            if entry_ext != query_ext:
                return False
        
        # Filter by mime type
        if "mime_type" in query:
            entry_mime = entry.metadata.get("mime_type", "")
            if entry_mime != query["mime_type"]:
                return False
        
        # Filter by file size range
        if "min_size" in query or "max_size" in query:
            file_size = entry.metadata.get("file_size", 0)
            if "min_size" in query and file_size < query["min_size"]:
                return False
            if "max_size" in query and file_size > query["max_size"]:
                return False
        
        # Filter by tags
        if "tags" in query:
            query_tags = query["tags"]
            if isinstance(query_tags, str):
                query_tags = [query_tags]
            
            if not any(tag in entry.tags for tag in query_tags):
                return False
        
        return True
    
    def _get_mime_type(self, file_path: Path) -> str:
        """Determine MIME type from file extension"""
        mime_types = {
            '.json': 'application/json',
            '.csv': 'text/csv',
            '.h5': 'application/x-hdf',
            '.hdf5': 'application/x-hdf',
            '.png': 'image/png',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.pdf': 'application/pdf',
            '.txt': 'text/plain',
            '.md': 'text/markdown',
            '.html': 'text/html',
            '.xml': 'application/xml',
            '.yaml': 'application/x-yaml',
            '.yml': 'application/x-yaml'
        }
        
        return mime_types.get(file_path.suffix.lower(), 'application/octet-stream')
    
    def get_stats(self) -> Dict[str, Any]:
        """Get artifact store statistics"""
        file_types = {}
        namespaces = set()
        
        for entry in self._entries_cache.values():
            # Count file types
            file_ext = entry.metadata.get("file_extension", "unknown")
            file_types[file_ext] = file_types.get(file_ext, 0) + 1
            
            # Count namespaces
            namespaces.add(entry.namespace)
        
        return {
            "total_artifacts": len(self._entries_cache),
            "total_size_bytes": self._total_storage_used,
            "total_size_mb": round(self._total_storage_used / (1024**2), 2),
            "storage_utilization": self._total_storage_used / self.max_total_size,
            "unique_content_hashes": len(self._content_hash_index),
            "unique_namespaces": len(namespaces),
            "file_type_distribution": file_types,
            "deduplication_enabled": self.enable_deduplication,
            "content_addressing_enabled": self.use_content_addressing
        }