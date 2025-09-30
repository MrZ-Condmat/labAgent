"""
Semantic Memory Layer

Vector/RAG memory for persistent knowledge with citations.
Stores papers, wiki pages, lab notes, and structured knowledge.
"""

import json
import hashlib
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

from .memory_manager import BaseMemoryLayer, MemoryEntry


class SemanticMemory(BaseMemoryLayer):
    """
    Semantic memory layer for persistent structured knowledge
    
    Stores:
    - Research papers and citations
    - Wiki pages and documentation  
    - Lab notes and procedures
    - Structured knowledge graphs
    - Vector embeddings for RAG
    """
    
    def __init__(self, layer_name: str, config: Dict[str, Any]):
        super().__init__(layer_name, config)
        
        # Vector settings (for future vector DB integration)
        self.vector_enabled = config.get("vector_enabled", False)
        self.embedding_model = config.get("embedding_model", "text-embedding-ada-002")
        self.chunk_size = config.get("chunk_size", 1000)
        
        # Citation settings
        self.require_citations = config.get("require_citations", True)
        self.citation_format = config.get("citation_format", "apa")
        
        # Knowledge graph settings
        self.enable_knowledge_graph = config.get("enable_knowledge_graph", False)
        
        self._entries_cache: Dict[str, MemoryEntry] = {}
        self._citation_index: Dict[str, List[str]] = {}  # citation_id -> [entry_ids]
        self._content_hashes: Dict[str, str] = {}  # content_hash -> entry_id
        
        # Load existing entries
        self._load_entries()
    
    def _load_entries(self) -> None:
        """Load existing semantic entries from disk"""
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
                        
                        entry = MemoryEntry(**entry_data)
                        self._entries_cache[entry.entry_id] = entry
                        
                        # Build citation index
                        citations = entry.metadata.get("citations", [])
                        for citation in citations:
                            citation_id = citation.get("id", "")
                            if citation_id:
                                if citation_id not in self._citation_index:
                                    self._citation_index[citation_id] = []
                                self._citation_index[citation_id].append(entry.entry_id)
                        
                        # Build content hash index
                        content_hash = entry.metadata.get("content_hash", "")
                        if content_hash:
                            self._content_hashes[content_hash] = entry.entry_id
                        
                    except Exception as e:
                        self.logger.warning(f"Skipping invalid semantic entry: {e}")
                
                self.logger.info(f"Loaded {len(self._entries_cache)} semantic entries")
                
        except Exception as e:
            self.logger.error(f"Error loading semantic entries: {e}")
    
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
                    "citation_index": self._citation_index,
                    "last_updated": datetime.now().isoformat()
                }, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Error saving semantic entries: {e}")
    
    def _calculate_content_hash(self, content: Dict[str, Any]) -> str:
        """Calculate hash of content for deduplication"""
        # Convert datetimes to strings before hashing
        serializable_content = self._convert_datetimes_to_str(content)
        content_str = json.dumps(serializable_content, sort_keys=True)
        return hashlib.sha256(content_str.encode()).hexdigest()
    
    def _validate_citations(self, entry: MemoryEntry) -> bool:
        """Validate that entry has proper citations if required"""
        if not self.require_citations:
            return True
        
        citations = entry.metadata.get("citations", [])
        if not citations:
            self.logger.warning(f"Entry {entry.entry_id} missing required citations")
            return False
        
        # Validate citation format
        for citation in citations:
            if not isinstance(citation, dict):
                return False
            
            required_fields = ["id", "title", "authors"]
            if not all(field in citation for field in required_fields):
                return False
        
        return True
    
    async def store(self, entry: MemoryEntry) -> bool:
        """Store semantic entry with citation validation"""
        try:
            # Validate citations
            if not self._validate_citations(entry):
                return False
            
            # Calculate content hash for deduplication
            content_hash = self._calculate_content_hash(entry.data)
            
            # Check for duplicate content
            if content_hash in self._content_hashes:
                existing_id = self._content_hashes[content_hash]
                self.logger.info(f"Duplicate content detected, updating existing entry {existing_id}")
                entry.entry_id = existing_id
            
            # Store content hash
            entry.metadata["content_hash"] = content_hash
            self._content_hashes[content_hash] = entry.entry_id
            
            # Store entry
            self._entries_cache[entry.entry_id] = entry
            
            # Update citation index
            citations = entry.metadata.get("citations", [])
            for citation in citations:
                citation_id = citation.get("id", "")
                if citation_id:
                    if citation_id not in self._citation_index:
                        self._citation_index[citation_id] = []
                    if entry.entry_id not in self._citation_index[citation_id]:
                        self._citation_index[citation_id].append(entry.entry_id)
            
            # Save to disk
            self._save_entries()
            
            self.logger.debug(f"Stored semantic entry {entry.entry_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error storing semantic entry: {e}")
            return False
    
    async def retrieve(self, query: Dict[str, Any]) -> List[MemoryEntry]:
        """Retrieve semantic entries by query with citation linking"""
        try:
            results = []
            
            # Search by citation
            if "citation_id" in query:
                citation_id = query["citation_id"]
                entry_ids = self._citation_index.get(citation_id, [])
                for entry_id in entry_ids:
                    if entry_id in self._entries_cache:
                        results.append(self._entries_cache[entry_id])
            
            # Search by content hash
            elif "content_hash" in query:
                content_hash = query["content_hash"]
                entry_id = self._content_hashes.get(content_hash)
                if entry_id and entry_id in self._entries_cache:
                    results.append(self._entries_cache[entry_id])
            
            # General search
            else:
                for entry in self._entries_cache.values():
                    if self._matches_query(entry, query):
                        results.append(entry)
            
            # Sort by relevance/recency
            results.sort(key=lambda e: e.created_at, reverse=True)
            
            # Apply limit
            limit = query.get("limit", 100)
            return results[:limit]
            
        except Exception as e:
            self.logger.error(f"Error retrieving semantic entries: {e}")
            return []
    
    async def delete(self, entry_id: str) -> bool:
        """Delete semantic entry and update indices"""
        try:
            if entry_id not in self._entries_cache:
                self.logger.warning(f"Semantic entry {entry_id} not found")
                return False
            
            entry = self._entries_cache[entry_id]
            
            # Remove from citation index
            citations = entry.metadata.get("citations", [])
            for citation in citations:
                citation_id = citation.get("id", "")
                if citation_id in self._citation_index:
                    if entry_id in self._citation_index[citation_id]:
                        self._citation_index[citation_id].remove(entry_id)
                    # Clean up empty citation entries
                    if not self._citation_index[citation_id]:
                        del self._citation_index[citation_id]
            
            # Remove from content hash index
            content_hash = entry.metadata.get("content_hash", "")
            if content_hash in self._content_hashes:
                del self._content_hashes[content_hash]
            
            # Remove entry
            del self._entries_cache[entry_id]
            self._save_entries()
            
            self.logger.debug(f"Deleted semantic entry {entry_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error deleting semantic entry: {e}")
            return False
    
    async def cleanup(self) -> int:
        """Cleanup semantic memory (minimal for persistent storage)"""
        # For semantic memory, cleanup mainly involves:
        # 1. Removing orphaned citations
        # 2. Deduplicating content
        
        initial_count = len(self._entries_cache)
        cleaned = 0
        
        # Clean up orphaned citations in index
        orphaned_citations = []
        for citation_id, entry_ids in self._citation_index.items():
            valid_entry_ids = [eid for eid in entry_ids if eid in self._entries_cache]
            if not valid_entry_ids:
                orphaned_citations.append(citation_id)
            else:
                self._citation_index[citation_id] = valid_entry_ids
        
        for citation_id in orphaned_citations:
            del self._citation_index[citation_id]
        
        cleaned += len(orphaned_citations)
        
        if cleaned > 0:
            self._save_entries()
            self.logger.info(f"Cleaned {cleaned} orphaned citations from semantic memory")
        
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
        
        # Filter by tags
        if "tags" in query:
            query_tags = query["tags"]
            if isinstance(query_tags, str):
                query_tags = [query_tags]
            
            if not any(tag in entry.tags for tag in query_tags):
                return False
        
        # Text search in content
        if "text_search" in query:
            search_text = query["text_search"].lower()
            content_text = json.dumps(entry.data).lower()
            if search_text not in content_text:
                return False
        
        # Filter by author
        if "author" in query:
            author_name = query["author"].lower()
            citations = entry.metadata.get("citations", [])
            author_found = False
            for citation in citations:
                authors = citation.get("authors", [])
                for author in authors:
                    if author_name in author.lower():
                        author_found = True
                        break
                if author_found:
                    break
            if not author_found:
                return False
        
        return True
    
    async def get_related_entries(self, entry_id: str, limit: int = 10) -> List[MemoryEntry]:
        """Get entries related by citations or content similarity"""
        if entry_id not in self._entries_cache:
            return []
        
        source_entry = self._entries_cache[entry_id]
        related = []
        
        # Find entries sharing citations
        source_citations = [c.get("id") for c in source_entry.metadata.get("citations", [])]
        
        for other_entry in self._entries_cache.values():
            if other_entry.entry_id == entry_id:
                continue
            
            # Check for shared citations
            other_citations = [c.get("id") for c in other_entry.metadata.get("citations", [])]
            shared_citations = set(source_citations) & set(other_citations)
            
            if shared_citations:
                # Calculate relevance score based on shared citations
                relevance = len(shared_citations) / max(len(source_citations), len(other_citations))
                related.append((other_entry, relevance))
        
        # Sort by relevance and return top results
        related.sort(key=lambda x: x[1], reverse=True)
        return [entry for entry, _ in related[:limit]]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get semantic memory statistics"""
        citations_count = len(self._citation_index)
        unique_content = len(self._content_hashes)
        
        content_types = set(entry.content_type for entry in self._entries_cache.values())
        namespaces = set(entry.namespace for entry in self._entries_cache.values())
        
        return {
            "total_entries": len(self._entries_cache),
            "unique_citations": citations_count,
            "unique_content_hashes": unique_content,
            "unique_content_types": len(content_types),
            "unique_namespaces": len(namespaces),
            "vector_enabled": self.vector_enabled,
            "require_citations": self.require_citations
        }