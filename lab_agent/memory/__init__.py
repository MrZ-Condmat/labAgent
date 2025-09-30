"""
Memory management system for labAgent Framework

Provides 4-layer memory architecture:
- Episodic: Task logs, chat turns, temporary state (TTL)
- Semantic: Vector/RAG for papers, wiki, notes with citations
- Procedural: Resumable checkpoints for workflows
- Artifacts: Content-addressed storage for datasets, plots, reports
"""

from .memory_manager import MemoryManager, MemoryLayer, MemoryEntry
from .episodic_memory import EpisodicMemory
from .semantic_memory import SemanticMemory
from .procedural_memory import ProceduralMemory
from .artifact_store import ArtifactStore

__all__ = [
    "MemoryManager",
    "MemoryLayer", 
    "MemoryEntry",
    "EpisodicMemory",
    "SemanticMemory", 
    "ProceduralMemory",
    "ArtifactStore"
]