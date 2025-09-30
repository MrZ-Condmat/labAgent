#!/usr/bin/env python3
"""
Artifact Processing Pipeline Demo

Demonstrates comprehensive artifact processing capabilities using the memory system.
This example shows how to build intelligent pipelines that can:

1. Automatically ingest and process various file types
2. Extract metadata and generate content-addressed storage
3. Apply AI-powered analysis and classification
4. Create searchable knowledge graphs from artifacts
5. Build processing workflows with checkpoints and recovery

Key Features Demonstrated:
- Content-addressed artifact storage with deduplication
- Multi-stage processing pipelines with state management
- AI-powered content analysis and metadata extraction
- Cross-reference generation and knowledge graph building
- Recovery and retry mechanisms for robust processing
"""

import asyncio
import json
import os
import sys
import hashlib
import mimetypes
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Union
from uuid import uuid4
from dataclasses import dataclass, asdict

# Add parent directory to Python path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from lab_agent.memory import MemoryManager, MemoryEntry, MemoryLayer
from lab_agent.agents.base_agent import BaseAgent

# Try to import AI libraries
try:
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import SystemMessage, HumanMessage
    from langchain_core.output_parsers import PydanticOutputParser
    from pydantic import BaseModel, Field
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    print("⚠️  LangChain not available. AI features will be disabled.")


@dataclass
class ProcessingStage:
    """Represents a stage in the processing pipeline"""
    name: str
    processor: str
    input_types: List[str]
    output_type: str
    dependencies: List[str] = None
    retry_count: int = 3
    timeout_seconds: int = 300


@dataclass
class ArtifactMetadata:
    """Standard metadata for processed artifacts"""
    file_hash: str
    file_size: int
    mime_type: str
    created_at: str
    processed_at: str
    processing_stages: List[str]
    content_summary: Optional[str] = None
    extracted_entities: List[Dict[str, Any]] = None
    quality_score: Optional[float] = None
    tags: List[str] = None


class ProcessingResult(BaseModel):
    """Result from AI-powered processing"""
    content_summary: str = Field(..., description="Brief summary of content")
    key_entities: List[Dict[str, str]] = Field(default_factory=list, description="Key entities found")
    content_type: str = Field(..., description="Classified content type")
    quality_score: float = Field(..., description="Content quality score 0-1")
    tags: List[str] = Field(default_factory=list, description="Generated tags")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class ArtifactProcessor:
    """
    Core artifact processing engine
    
    Handles the ingestion, processing, and storage of various file types
    with intelligent content analysis and metadata extraction.
    """
    
    def __init__(self, memory_manager: MemoryManager, config: Dict[str, Any]):
        self.memory_manager = memory_manager
        self.config = config
        
        # AI components (if available)
        self.llm: Optional[ChatOpenAI] = None
        self.analysis_parser: Optional[PydanticOutputParser] = None
        
        # Processing pipeline configuration
        self.stages = self._initialize_pipeline_stages()
        self.processors = self._initialize_processors()
        
        # Storage paths
        self.artifact_base_path = Path(config.get("artifact_storage", "./artifacts"))
        self.artifact_base_path.mkdir(parents=True, exist_ok=True)
        
        if LANGCHAIN_AVAILABLE and os.getenv("OPENAI_API_KEY"):
            self._initialize_ai_components()
    
    def _initialize_ai_components(self):
        """Initialize AI components for content analysis"""
        try:
            self.llm = ChatOpenAI(
                model="gpt-4o-mini",  # Using more cost-effective model for processing
                temperature=0.1,
                max_tokens=1000
            )
            self.analysis_parser = PydanticOutputParser(pydantic_object=ProcessingResult)
            print("🤖 AI-powered analysis enabled")
        except Exception as e:
            print(f"⚠️  Failed to initialize AI components: {e}")
    
    def _initialize_pipeline_stages(self) -> List[ProcessingStage]:
        """Initialize the processing pipeline stages"""
        return [
            ProcessingStage(
                name="ingestion",
                processor="file_ingester",
                input_types=["*"],
                output_type="ingested_artifact"
            ),
            ProcessingStage(
                name="content_extraction",
                processor="content_extractor",
                input_types=["ingested_artifact"],
                output_type="extracted_content",
                dependencies=["ingestion"]
            ),
            ProcessingStage(
                name="ai_analysis",
                processor="ai_analyzer",
                input_types=["extracted_content"],
                output_type="analyzed_content",
                dependencies=["content_extraction"]
            ),
            ProcessingStage(
                name="knowledge_integration",
                processor="knowledge_integrator",
                input_types=["analyzed_content"],
                output_type="integrated_knowledge",
                dependencies=["ai_analysis"]
            ),
            ProcessingStage(
                name="indexing",
                processor="search_indexer",
                input_types=["integrated_knowledge"],
                output_type="indexed_artifact",
                dependencies=["knowledge_integration"]
            )
        ]
    
    def _initialize_processors(self) -> Dict[str, Any]:
        """Initialize processor instances"""
        return {
            "file_ingester": self._process_ingestion,
            "content_extractor": self._process_content_extraction,
            "ai_analyzer": self._process_ai_analysis,
            "knowledge_integrator": self._process_knowledge_integration,
            "search_indexer": self._process_indexing
        }
    
    async def process_artifact(self, file_path: Union[str, Path], 
                              metadata_override: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Process a single artifact through the complete pipeline
        """
        
        file_path = Path(file_path)
        if not file_path.exists():
            return {"success": False, "error": f"File not found: {file_path}"}
        
        pipeline_id = f"pipeline_{uuid4().hex[:8]}"
        
        try:
            # Create pipeline state in procedural memory
            pipeline_state = {
                "pipeline_id": pipeline_id,
                "file_path": str(file_path),
                "stages_completed": [],
                "current_stage": None,
                "started_at": datetime.now().isoformat(),
                "metadata": metadata_override or {}
            }
            
            await self._store_pipeline_state(pipeline_id, pipeline_state)
            
            # Execute pipeline stages
            current_data = {"file_path": file_path}
            
            for stage in self.stages:
                print(f"📍 Processing stage: {stage.name}")
                
                # Update pipeline state
                pipeline_state["current_stage"] = stage.name
                await self._store_pipeline_state(pipeline_id, pipeline_state)
                
                # Execute stage
                processor = self.processors.get(stage.processor)
                if not processor:
                    raise Exception(f"Processor not found: {stage.processor}")
                
                stage_result = await processor(current_data, stage, pipeline_state)
                
                if not stage_result.get("success", False):
                    raise Exception(f"Stage {stage.name} failed: {stage_result.get('error', 'Unknown error')}")
                
                # Update data for next stage
                current_data.update(stage_result.get("data", {}))
                
                # Mark stage as completed
                pipeline_state["stages_completed"].append(stage.name)
                await self._store_pipeline_state(pipeline_id, pipeline_state)
                
                print(f"✅ Stage {stage.name} completed")
            
            # Pipeline completed successfully
            pipeline_state["completed_at"] = datetime.now().isoformat()
            pipeline_state["current_stage"] = None
            pipeline_state["status"] = "completed"
            
            await self._store_pipeline_state(pipeline_id, pipeline_state)
            
            return {
                "success": True,
                "pipeline_id": pipeline_id,
                "artifact_id": current_data.get("artifact_id"),
                "processed_data": current_data
            }
            
        except Exception as e:
            # Store failure state
            pipeline_state["status"] = "failed"
            pipeline_state["error"] = str(e)
            pipeline_state["failed_at"] = datetime.now().isoformat()
            
            await self._store_pipeline_state(pipeline_id, pipeline_state)
            
            return {
                "success": False,
                "pipeline_id": pipeline_id,
                "error": str(e)
            }
    
    async def _store_pipeline_state(self, pipeline_id: str, state: Dict[str, Any]):
        """Store pipeline state in procedural memory"""
        
        entry = MemoryEntry(
            entry_id=f"pipeline_state_{pipeline_id}",
            layer=MemoryLayer.PROCEDURAL,
            namespace=f"processing/pipelines/{pipeline_id}",
            content_type="pipeline_state",
            data=state,
            metadata={
                "pipeline_id": pipeline_id,
                "last_updated": datetime.now().isoformat()
            },
            tags=["pipeline", "processing", state.get("status", "running")],
            visibility="system"
        )
        
        await self.memory_manager.store(entry)
    
    async def _process_ingestion(self, data: Dict[str, Any], stage: ProcessingStage, 
                                pipeline_state: Dict[str, Any]) -> Dict[str, Any]:
        """Stage 1: Ingest file and create artifact entry"""
        
        file_path = Path(data["file_path"])
        
        # Calculate file hash
        with open(file_path, 'rb') as f:
            content = f.read()
            file_hash = hashlib.sha256(content).hexdigest()
        
        # Get basic file info
        file_stats = file_path.stat()
        mime_type, _ = mimetypes.guess_type(str(file_path))
        
        # Create artifact metadata
        artifact_metadata = ArtifactMetadata(
            file_hash=file_hash,
            file_size=file_stats.st_size,
            mime_type=mime_type or "application/octet-stream",
            created_at=datetime.fromtimestamp(file_stats.st_ctime).isoformat(),
            processed_at=datetime.now().isoformat(),
            processing_stages=["ingestion"],
            tags=["ingested"]
        )
        
        # Store in artifact layer
        artifact_id = f"artifact_{file_hash[:16]}"
        
        # Copy file to artifact storage
        artifact_storage_path = self.artifact_base_path / file_hash[:2] / file_hash[2:4] / f"{file_hash}.dat"
        artifact_storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        if not artifact_storage_path.exists():
            with open(artifact_storage_path, 'wb') as f:
                f.write(content)
        
        # Store artifact entry
        artifact_entry = MemoryEntry(
            entry_id=artifact_id,
            layer=MemoryLayer.ARTIFACTS,
            namespace=f"artifacts/files/{file_hash[:4]}",
            content_type="file_artifact",
            data={
                "original_path": str(file_path),
                "storage_path": str(artifact_storage_path),
                "metadata": asdict(artifact_metadata),
                "content_preview": content[:500].decode('utf-8', errors='ignore') if len(content) > 0 else ""
            },
            metadata=asdict(artifact_metadata),
            tags=["artifact", "file", "ingested"],
            visibility="lab"
        )
        
        await self.memory_manager.store(artifact_entry)
        
        return {
            "success": True,
            "data": {
                "artifact_id": artifact_id,
                "file_hash": file_hash,
                "storage_path": str(artifact_storage_path),
                "content": content,
                "metadata": artifact_metadata
            }
        }
    
    async def _process_content_extraction(self, data: Dict[str, Any], stage: ProcessingStage, 
                                        pipeline_state: Dict[str, Any]) -> Dict[str, Any]:
        """Stage 2: Extract readable content from the artifact"""
        
        content = data["content"]
        metadata = data["metadata"]
        
        # Simple content extraction based on MIME type
        extracted_text = ""
        
        if metadata.mime_type.startswith("text/"):
            extracted_text = content.decode('utf-8', errors='ignore')
        elif metadata.mime_type == "application/json":
            try:
                json_data = json.loads(content.decode('utf-8'))
                extracted_text = json.dumps(json_data, indent=2)
            except:
                extracted_text = content.decode('utf-8', errors='ignore')
        else:
            # For binary files, just extract the first part as text
            extracted_text = content[:1000].decode('utf-8', errors='ignore')
        
        return {
            "success": True,
            "data": {
                "extracted_text": extracted_text,
                "content_length": len(extracted_text),
                "extraction_method": f"basic_{metadata.mime_type.split('/')[0]}"
            }
        }
    
    async def _process_ai_analysis(self, data: Dict[str, Any], stage: ProcessingStage, 
                                 pipeline_state: Dict[str, Any]) -> Dict[str, Any]:
        """Stage 3: AI-powered content analysis"""
        
        if not self.llm or not self.analysis_parser:
            # Fallback analysis without AI
            return {
                "success": True,
                "data": {
                    "analysis_result": {
                        "content_summary": "Content analysis unavailable (no AI)",
                        "key_entities": [],
                        "content_type": "unknown",
                        "quality_score": 0.5,
                        "tags": ["unanalyzed"],
                        "metadata": {}
                    },
                    "ai_used": False
                }
            }
        
        extracted_text = data.get("extracted_text", "")
        
        if not extracted_text.strip():
            return {
                "success": True,
                "data": {
                    "analysis_result": {
                        "content_summary": "Empty or binary content",
                        "key_entities": [],
                        "content_type": "empty",
                        "quality_score": 0.0,
                        "tags": ["empty"],
                        "metadata": {}
                    },
                    "ai_used": False
                }
            }
        
        try:
            # Prepare AI analysis prompt
            analysis_prompt = f"""
            Analyze the following content and provide structured insights:
            
            Content (first 1000 characters):
            {extracted_text[:1000]}
            
            Please analyze this content and provide:
            1. A brief summary (1-2 sentences)
            2. Key entities or topics mentioned
            3. Content classification
            4. Quality assessment
            5. Relevant tags
            """
            
            messages = [
                SystemMessage(content="You are an expert content analyst. Provide detailed analysis of documents and files."),
                HumanMessage(content=analysis_prompt),
                HumanMessage(content=f"Format your response as: {self.analysis_parser.get_format_instructions()}")
            ]
            
            response = await self.llm.ainvoke(messages)
            analysis_result = self.analysis_parser.parse(response.content)
            
            return {
                "success": True,
                "data": {
                    "analysis_result": analysis_result.model_dump(),
                    "ai_used": True
                }
            }
            
        except Exception as e:
            print(f"⚠️  AI analysis failed: {e}")
            # Fallback to basic analysis
            return {
                "success": True,
                "data": {
                    "analysis_result": {
                        "content_summary": f"Analysis failed: {str(e)[:100]}",
                        "key_entities": [],
                        "content_type": "error",
                        "quality_score": 0.1,
                        "tags": ["analysis_failed"],
                        "metadata": {"error": str(e)}
                    },
                    "ai_used": False
                }
            }
    
    async def _process_knowledge_integration(self, data: Dict[str, Any], stage: ProcessingStage, 
                                           pipeline_state: Dict[str, Any]) -> Dict[str, Any]:
        """Stage 4: Integrate analyzed content into knowledge base"""
        
        analysis_result = data.get("analysis_result", {})
        artifact_id = data.get("artifact_id")
        
        # Store analyzed content in semantic memory
        knowledge_entry = MemoryEntry(
            entry_id=f"knowledge_{artifact_id}",
            layer=MemoryLayer.SEMANTIC,
            namespace=f"knowledge/artifacts/{analysis_result.get('content_type', 'unknown')}",
            content_type="analyzed_artifact",
            data={
                "artifact_id": artifact_id,
                "summary": analysis_result.get("content_summary", ""),
                "entities": analysis_result.get("key_entities", []),
                "quality_score": analysis_result.get("quality_score", 0.0),
                "analysis_metadata": analysis_result.get("metadata", {}),
                "extracted_text_preview": data.get("extracted_text", "")[:500]
            },
            metadata={
                "artifact_id": artifact_id,
                "content_type": analysis_result.get("content_type", "unknown"),
                "quality_score": analysis_result.get("quality_score", 0.0),
                "processing_pipeline": pipeline_state.get("pipeline_id")
            },
            tags=["knowledge", "analyzed"] + analysis_result.get("tags", []),
            visibility="lab"
        )
        
        await self.memory_manager.store(knowledge_entry)
        
        # Create cross-references to similar content
        similar_content = await self._find_similar_content(analysis_result)
        
        return {
            "success": True,
            "data": {
                "knowledge_entry_id": knowledge_entry.entry_id,
                "similar_content_count": len(similar_content),
                "cross_references": [entry.entry_id for entry in similar_content[:5]]
            }
        }
    
    async def _find_similar_content(self, analysis_result: Dict[str, Any]) -> List[MemoryEntry]:
        """Find similar content in the knowledge base"""
        
        # Simple similarity search based on content type and tags
        query = {
            "content_type": "analyzed_artifact",
            "namespace_prefix": "knowledge/artifacts",
            "limit": 10
        }
        
        similar_entries = await self.memory_manager.retrieve(MemoryLayer.SEMANTIC, query)
        
        # Filter by content type or tags similarity
        content_type = analysis_result.get("content_type", "")
        tags = set(analysis_result.get("tags", []))
        
        filtered_similar = []
        for entry in similar_entries:
            entry_content_type = entry.metadata.get("content_type", "")
            entry_tags = set(entry.tags)
            
            # Basic similarity scoring
            similarity = 0
            if entry_content_type == content_type:
                similarity += 0.5
            if tags & entry_tags:  # Tag intersection
                similarity += 0.3
            
            if similarity > 0.3:
                filtered_similar.append(entry)
        
        return filtered_similar
    
    async def _process_indexing(self, data: Dict[str, Any], stage: ProcessingStage, 
                               pipeline_state: Dict[str, Any]) -> Dict[str, Any]:
        """Stage 5: Create search indexes and final artifact registration"""
        
        artifact_id = data.get("artifact_id")
        knowledge_entry_id = data.get("knowledge_entry_id")
        
        # Create final index entry
        index_entry = MemoryEntry(
            entry_id=f"index_{artifact_id}",
            layer=MemoryLayer.SEMANTIC,
            namespace="search/artifact_index",
            content_type="artifact_index",
            data={
                "artifact_id": artifact_id,
                "knowledge_entry_id": knowledge_entry_id,
                "pipeline_id": pipeline_state.get("pipeline_id"),
                "searchable_text": data.get("extracted_text", "")[:2000],  # First 2000 chars for search
                "processing_summary": {
                    "stages_completed": len(pipeline_state.get("stages_completed", [])),
                    "processing_time": datetime.now().isoformat(),
                    "ai_analysis_used": data.get("ai_used", False)
                }
            },
            metadata={
                "artifact_id": artifact_id,
                "indexed_at": datetime.now().isoformat(),
                "searchable": True
            },
            tags=["index", "searchable", "processed"],
            visibility="lab"
        )
        
        await self.memory_manager.store(index_entry)
        
        return {
            "success": True,
            "data": {
                "index_entry_id": index_entry.entry_id,
                "fully_processed": True
            }
        }
    
    async def search_artifacts(self, query: str, content_type: str = None, 
                              limit: int = 10) -> List[Dict[str, Any]]:
        """Search processed artifacts"""
        
        search_query = {
            "content_type": "artifact_index",
            "namespace": "search/artifact_index",
            "limit": limit
        }
        
        index_entries = await self.memory_manager.retrieve(MemoryLayer.SEMANTIC, search_query)
        
        # Simple text matching (in a real system, you'd use proper search indexing)
        query_lower = query.lower()
        results = []
        
        for entry in index_entries:
            searchable_text = entry.data.get("searchable_text", "").lower()
            if query_lower in searchable_text:
                if content_type is None or entry.metadata.get("content_type") == content_type:
                    results.append({
                        "artifact_id": entry.data.get("artifact_id"),
                        "relevance_score": searchable_text.count(query_lower) / len(searchable_text) if searchable_text else 0,
                        "summary": searchable_text[:200] + "..." if len(searchable_text) > 200 else searchable_text,
                        "metadata": entry.metadata
                    })
        
        # Sort by relevance
        results.sort(key=lambda x: x["relevance_score"], reverse=True)
        return results


async def demo_artifact_processing():
    """Demonstrate the artifact processing pipeline"""
    
    print("=== Artifact Processing Pipeline Demo ===\n")
    
    # Check for API key (optional for this demo)
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  OPENAI_API_KEY not found - AI features will be disabled")
        print("The demo will continue with basic processing capabilities\n")
    
    # Load configuration
    config_file = Path(__file__).parent / "config" / "memory_test_config.json"
    
    if not config_file.exists():
        print("Creating minimal test configuration...")
        config = {
            "memory": {
                "enabled": True,
                "base_path": "./memory_test",
                "layers": {
                    "episodic": {"ttl_hours": 24},
                    "semantic": {"enabled": True},
                    "procedural": {"enabled": True},
                    "artifacts": {"enabled": True}
                }
            },
            "artifact_storage": "./artifacts_test"
        }
    else:
        with open(config_file, 'r') as f:
            config = json.load(f)
    
    # Initialize memory manager
    memory_manager = MemoryManager(config.get("memory", {}))
    await memory_manager.initialize()
    
    # Initialize artifact processor
    print("🔧 Initializing Artifact Processing Pipeline...")
    processor = ArtifactProcessor(memory_manager, config)
    
    # Create test artifacts
    test_dir = Path("./test_artifacts")
    test_dir.mkdir(exist_ok=True)
    
    # Sample JSON document
    json_doc = {
        "experiment": "quantum_dots_synthesis",
        "date": "2024-01-15",
        "parameters": {
            "temperature": "20 mK",
            "voltage_range": "-100mV to +100mV"
        },
        "results": {
            "yield": 0.85,
            "quality": "excellent",
            "notes": "Clear quantum dot formation observed"
        }
    }
    
    json_file = test_dir / "experiment_001.json"
    with open(json_file, 'w') as f:
        json.dump(json_doc, f, indent=2)
    
    # Sample text document
    text_doc = """
    Lab Report: Quantum Dot Synthesis

    Objective: Synthesize high-quality quantum dots for quantum computing applications.
    
    Method:
    1. Prepare substrate at 20 mK
    2. Apply gate voltage sweep from -100mV to +100mV
    3. Monitor conductance and current flow
    4. Record microscope images
    
    Results:
    - Successfully synthesized 15 quantum dots
    - Average diameter: 50nm ± 5nm
    - Quality assessment: Excellent uniformity
    - Conductance: 2.3e-5 S
    
    Conclusion:
    The synthesis process yielded high-quality quantum dots suitable for 
    quantum information processing experiments.
    """
    
    text_file = test_dir / "lab_report_001.txt"
    with open(text_file, 'w') as f:
        f.write(text_doc)
    
    # Sample configuration file
    config_doc = {
        "instrument_settings": {
            "microscope": {
                "objective": "100x",
                "illumination": "LED_white",
                "exposure_ms": 500
            },
            "voltage_source": {
                "range": "±200mV",
                "compliance": "1mA"
            }
        },
        "safety_limits": {
            "max_voltage": "200mV",
            "max_current": "1mA"
        }
    }
    
    config_file_test = test_dir / "instrument_config.json"
    with open(config_file_test, 'w') as f:
        json.dump(config_doc, f, indent=2)
    
    print(f"📁 Created test artifacts in {test_dir}")
    
    # Process each test artifact
    test_files = [json_file, text_file, config_file_test]
    processing_results = []
    
    for test_file in test_files:
        print(f"\n🚀 Processing: {test_file.name}")
        print("-" * 50)
        
        start_time = datetime.now()
        result = await processor.process_artifact(test_file)
        end_time = datetime.now()
        
        processing_time = (end_time - start_time).total_seconds()
        
        if result["success"]:
            print(f"✅ Processing completed in {processing_time:.2f}s")
            print(f"📝 Pipeline ID: {result['pipeline_id']}")
            print(f"🆔 Artifact ID: {result['artifact_id']}")
        else:
            print(f"❌ Processing failed: {result['error']}")
        
        processing_results.append({
            "file": test_file.name,
            "result": result,
            "processing_time": processing_time
        })
    
    # Demonstrate search capabilities
    print("\n" + "=" * 60)
    print("🔍 ARTIFACT SEARCH DEMONSTRATION")
    print("=" * 60)
    
    search_queries = [
        "quantum dots",
        "microscope",
        "voltage",
        "temperature"
    ]
    
    for query in search_queries:
        print(f"\n🔎 Searching for: '{query}'")
        search_results = await processor.search_artifacts(query)
        
        print(f"Found {len(search_results)} results:")
        for i, result in enumerate(search_results[:3], 1):
            print(f"  {i}. Artifact: {result['artifact_id']}")
            print(f"     Relevance: {result['relevance_score']:.3f}")
            print(f"     Summary: {result['summary'][:100]}...")
    
    # Show pipeline statistics
    print("\n" + "=" * 60)
    print("📊 PROCESSING STATISTICS")
    print("=" * 60)
    
    successful_processes = sum(1 for r in processing_results if r["result"]["success"])
    total_processing_time = sum(r["processing_time"] for r in processing_results)
    
    print(f"Files processed: {len(processing_results)}")
    print(f"Success rate: {successful_processes}/{len(processing_results)} ({successful_processes/len(processing_results):.1%})")
    print(f"Total processing time: {total_processing_time:.2f}s")
    print(f"Average time per file: {total_processing_time/len(processing_results):.2f}s")
    
    # Show memory utilization
    print(f"\nMemory utilization:")
    for layer in MemoryLayer:
        query = {"limit": 1000}
        entries = await memory_manager.retrieve(layer, query)
        print(f"  {layer.value}: {len(entries)} entries")
    
    print("\n" + "=" * 60)
    print("🎉 Artifact Processing Pipeline Demo Complete!")
    print("\n💡 Key Features Demonstrated:")
    print("  • Multi-stage processing pipeline with checkpoints")
    print("  • Content-addressed artifact storage with deduplication")
    print("  • AI-powered content analysis and metadata extraction")
    print("  • Knowledge integration and cross-referencing")
    print("  • Search and discovery capabilities")
    print("  • Pipeline state management and recovery")
    print("\n🔧 Production Enhancements Available:")
    print("  • Advanced content extractors (PDF, Office docs, images)")
    print("  • Vector similarity search with embeddings")
    print("  • Distributed processing for large files")
    print("  • Real-time processing triggers")
    print("  • Advanced AI analysis with domain-specific models")
    
    # Cleanup
    await memory_manager.shutdown()
    
    # Clean up test files
    for test_file in test_files:
        if test_file.exists():
            test_file.unlink()
    if test_dir.exists() and not list(test_dir.iterdir()):
        test_dir.rmdir()


if __name__ == "__main__":
    # Run the demo
    asyncio.run(demo_artifact_processing())