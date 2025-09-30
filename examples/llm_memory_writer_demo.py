#!/usr/bin/env python3
"""
LLM-Driven Memory Writer Demo

Demonstrates how LLMs can intelligently control memory operations:

1. LLM decides what information is worth remembering
2. LLM chooses appropriate memory layers and organization
3. LLM structures data optimally for storage and retrieval
4. LLM performs memory consolidation and compression
5. LLM manages knowledge relationships and citations

This example shows LLMs as active memory managers rather than
passive data generators, enabling autonomous knowledge management.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
import uuid
from typing import Dict, Any, List, Optional

# Add parent directory to Python path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from lab_agent.agents.base_agent import BaseAgent
from lab_agent.memory import MemoryLayer, MemoryEntry
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import Tool
from langchain.agents import initialize_agent, AgentType
from pydantic import BaseModel, Field


class MemoryOperation(BaseModel):
    """Structure for memory operations decided by LLM"""
    operation: str = Field(..., description="store|retrieve|update|consolidate")
    layer: str = Field(..., description="episodic|semantic|procedural|artifacts")
    namespace: str = Field(..., description="Memory namespace")
    content_type: str = Field(..., description="Type of content")
    data: Dict[str, Any] = Field(..., description="Data to store/update")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Metadata")
    tags: List[str] = Field(default_factory=list, description="Tags")
    ttl_days: Optional[int] = Field(None, description="TTL in days")
    reasoning: str = Field(..., description="Why this memory operation is needed")


class LLMMemoryWriter(BaseAgent):
    """
    LLM Memory Writer Agent
    
    An agent that uses GPT-4 to intelligently manage its own memory,
    making autonomous decisions about what to store, how to organize it,
    and when to consolidate or update existing memories.
    """
    
    def __init__(self, config):
        super().__init__("LLMMemoryWriter", config)
        self.chat_model = None
        self.memory_tools = []
    
    async def initialize(self):
        """Initialize the LLM memory writer with tools"""
        
        # Initialize ChatOpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key not found")
        
        self.chat_model = ChatOpenAI(
            model="gpt-4o",
            temperature=0.3,  # Balance creativity with consistency
            max_tokens=1200,
            api_key=api_key
        )
        
        # Create memory management tools for the LLM
        self._create_memory_tools()
        
        self.logger.info("LLM Memory Writer initialized with autonomous memory tools")
    
    def _create_memory_tools(self):
        """Create tools that LLM can use to manage memory"""
        
        self.memory_tools = [
            Tool(
                name="analyze_and_store",
                description="Analyze information and decide how to store it in memory",
                func=self._analyze_and_store_wrapper
            ),
            Tool(
                name="retrieve_relevant_memories",
                description="Retrieve relevant memories based on context",
                func=self._retrieve_relevant_wrapper
            ),
            Tool(
                name="consolidate_memories",
                description="Consolidate related memories to reduce redundancy",
                func=self._consolidate_memories_wrapper
            ),
            Tool(
                name="update_existing_memory",
                description="Update existing memory with new information",
                func=self._update_memory_wrapper
            )
        ]
    
    async def process_task(self, task):
        """Process various memory management tasks"""
        
        task_type = task.get("type", "")
        
        if task_type == "learn_from_text":
            return await self._learn_from_text(task)
        elif task_type == "organize_knowledge":
            return await self._organize_knowledge(task)
        elif task_type == "memory_reflection":
            return await self._memory_reflection(task)
        elif task_type == "intelligent_retrieval":
            return await self._intelligent_retrieval(task)
        elif task_type == "memory_consolidation":
            return await self._memory_consolidation(task)
        else:
            return {"success": False, "error": f"Unknown task type: {task_type}"}
    
    async def _learn_from_text(self, task):
        """LLM learns from text and decides what to remember"""
        
        text = task.get("text", "")
        context = task.get("context", "")
        
        if not text:
            return {"success": False, "error": "No text provided"}
        
        print(f"🧠 LLM analyzing text for learning: {text[:100]}...")
        
        # Ask LLM to analyze the text and decide what to remember
        analysis_prompt = f"""Analyze this text and decide what information should be stored in memory:

Text: {text}
Context: {context}

Please decide:
1. What key information should be remembered?
2. What memory layer is most appropriate? (episodic, semantic, procedural, artifacts)
3. How should it be organized? (namespace, content_type, tags)
4. What metadata is important?
5. Should this information be linked to existing memories?

Provide your reasoning and specific memory operations to perform.
"""
        
        messages = [
            SystemMessage(content="""You are an intelligent memory manager. Your job is to analyze information and decide how to store it optimally for future retrieval and use. Consider:
- Episodic: temporary, event-based information with TTL
- Semantic: persistent knowledge, facts, relationships
- Procedural: workflow steps, processes, instructions
- Artifacts: files, documents, datasets

Be selective - only store information that adds value."""),
            HumanMessage(content=analysis_prompt)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        analysis = response.content
        
        print(f"   📝 LLM analysis: {analysis[:200]}...")
        
        # Now ask LLM to structure the memory operations
        structure_prompt = f"""Based on your analysis:
{analysis}

Now create specific memory operations. For each piece of information you want to store, provide:
- operation: "store"
- layer: episodic|semantic|procedural|artifacts
- namespace: appropriate namespace (e.g., "knowledge/concepts", "events/experiments")
- content_type: descriptive content type
- data: structured data to store
- metadata: relevant metadata
- tags: useful tags for retrieval
- ttl_days: if episodic, how many days to keep
- reasoning: why this storage decision makes sense

Format as JSON objects, one per line."""
        
        messages = [
            SystemMessage(content="You are creating structured memory operations. Output valid JSON objects only, one per line."),
            HumanMessage(content=structure_prompt)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        
        # Parse LLM's memory operations
        memory_operations = []
        stored_entries = []
        
        for line in response.content.split('\n'):
            line = line.strip()
            if line and line.startswith('{'):
                try:
                    operation_data = json.loads(line)
                    memory_operations.append(operation_data)
                except json.JSONDecodeError:
                    continue
        
        print(f"   🎯 LLM planned {len(memory_operations)} memory operations")
        
        # Execute the memory operations
        for i, op in enumerate(memory_operations, 1):
            try:
                if op.get("operation") == "store":
                    layer = MemoryLayer(op["layer"])
                    
                    # Add TTL if specified
                    ttl = None
                    if op.get("ttl_days") and layer == MemoryLayer.EPISODIC:
                        ttl = datetime.now() + timedelta(days=op["ttl_days"])
                    
                    entry_id = await self.store_memory(
                        layer=layer,
                        namespace=op["namespace"],
                        content_type=op["content_type"],
                        data=op["data"],
                        metadata=op.get("metadata", {}),
                        tags=op.get("tags", [])
                    )
                    
                    if entry_id:
                        stored_entries.append({
                            "entry_id": entry_id,
                            "layer": op["layer"],
                            "reasoning": op.get("reasoning", "")
                        })
                        print(f"   ✅ Stored operation {i}: {op['content_type']} in {op['layer']}")
                    else:
                        print(f"   ❌ Failed operation {i}: {op.get('reasoning', '')}")
                
            except Exception as e:
                print(f"   ❌ Error in operation {i}: {e}")
        
        return {
            "success": True,
            "text_analyzed": len(text),
            "operations_planned": len(memory_operations),
            "operations_executed": len(stored_entries),
            "stored_entries": stored_entries,
            "llm_analysis": analysis[:300] + "..."
        }
    
    async def _organize_knowledge(self, task):
        """LLM organizes existing knowledge in memory"""
        
        topic = task.get("topic", "")
        
        # Get existing memories related to the topic
        existing_memories = await self._get_topic_memories(topic)
        
        if not existing_memories:
            return {"success": False, "error": f"No memories found for topic: {topic}"}
        
        print(f"📚 LLM organizing {len(existing_memories)} memories about: {topic}")
        
        # Ask LLM to analyze and organize the memories
        organize_prompt = f"""Analyze these existing memories about "{topic}" and suggest how to organize them better:

Existing memories:
{json.dumps([{
    'id': mem.entry_id[:8],
    'layer': mem.layer.value,
    'namespace': mem.namespace,
    'content_type': mem.content_type,
    'data': str(mem.data)[:200],
    'tags': mem.tags
} for mem in existing_memories], indent=2)}

Suggest:
1. Better namespace organization
2. Missing connections between memories
3. Redundant information that could be consolidated
4. New tags or metadata that would improve retrieval
5. Any memories that should be moved to different layers

Provide specific reorganization actions."""
        
        messages = [
            SystemMessage(content="You are a knowledge organizer. Analyze existing memories and suggest improvements for better organization and retrieval."),
            HumanMessage(content=organize_prompt)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        
        organization_suggestions = response.content
        
        print(f"   💡 LLM suggestions: {organization_suggestions[:200]}...")
        
        # Store the organization analysis itself
        analysis_id = await self.store_memory(
            layer=MemoryLayer.SEMANTIC,
            namespace="knowledge/meta/organization",
            content_type="organization_analysis",
            data={
                "topic": topic,
                "memories_analyzed": len(existing_memories),
                "suggestions": organization_suggestions,
                "analysis_date": datetime.now().isoformat()
            },
            tags=["organization", "meta", topic.lower().replace(" ", "_")],
            metadata={"analyzed_by": self.name}
        )
        
        return {
            "success": True,
            "topic": topic,
            "memories_analyzed": len(existing_memories),
            "suggestions": organization_suggestions,
            "analysis_id": analysis_id
        }
    
    async def _memory_reflection(self, task):
        """LLM reflects on its memory usage and learning patterns"""
        
        # Get memory statistics from different layers
        memory_stats = await self._get_comprehensive_memory_stats()
        
        print("🤔 LLM reflecting on memory usage patterns...")
        
        reflection_prompt = f"""Reflect on your memory usage patterns and learning:

Memory Statistics:
{json.dumps(memory_stats, indent=2)}

Analyze:
1. What patterns do you see in your memory usage?
2. What types of information do you store most/least?
3. Are you using the memory layers appropriately?
4. What knowledge gaps exist?
5. How could your memory strategy be improved?
6. What have you learned effectively vs. poorly?

Provide insights about your learning and memory behavior."""
        
        messages = [
            SystemMessage(content="You are reflecting on your own learning and memory patterns. Be thoughtful and self-aware about your knowledge management."),
            HumanMessage(content=reflection_prompt)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        reflection = response.content
        
        print(f"   🧘 LLM reflection: {reflection[:200]}...")
        
        # Store the reflection as meta-knowledge
        reflection_id = await self.store_memory(
            layer=MemoryLayer.SEMANTIC,
            namespace="knowledge/meta/reflection",
            content_type="memory_reflection",
            data={
                "reflection": reflection,
                "memory_stats": memory_stats,
                "reflection_date": datetime.now().isoformat(),
                "reflector": self.name
            },
            tags=["reflection", "meta", "learning"],
            metadata={"type": "self_reflection"}
        )
        
        return {
            "success": True,
            "reflection": reflection,
            "reflection_id": reflection_id,
            "memory_stats": memory_stats
        }
    
    async def _intelligent_retrieval(self, task):
        """LLM performs intelligent memory retrieval"""
        
        query = task.get("query", "")
        context = task.get("context", "")
        
        if not query:
            return {"success": False, "error": "No query provided"}
        
        print(f"🔍 LLM performing intelligent retrieval for: {query}")
        
        # Ask LLM to plan the retrieval strategy
        strategy_prompt = f"""Plan a retrieval strategy for this query:

Query: {query}
Context: {context}

Determine:
1. What types of information would be most relevant?
2. Which memory layers should be searched?
3. What keywords, tags, or namespaces to focus on?
4. How to prioritize and filter results?
5. What follow-up searches might be needed?

Provide a structured retrieval plan."""
        
        messages = [
            SystemMessage(content="You are planning an intelligent memory retrieval strategy. Think about what information would be most useful and where it might be stored."),
            HumanMessage(content=strategy_prompt)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        strategy = response.content
        
        print(f"   📋 LLM retrieval strategy: {strategy[:200]}...")
        
        # Perform multiple targeted searches based on strategy
        search_results = []
        
        # Search semantic memory for knowledge
        semantic_results = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "text_search": query,
            "limit": 5
        })
        search_results.extend(semantic_results)
        
        # Search episodic memory for experiences
        episodic_results = await self.retrieve_memory(MemoryLayer.EPISODIC, {
            "text_search": query,
            "limit": 3
        })
        search_results.extend(episodic_results)
        
        # Ask LLM to synthesize the results
        synthesis_prompt = f"""Based on your retrieval strategy and the found results, synthesize a response:

Original Query: {query}
Retrieval Strategy: {strategy}

Found Results:
{json.dumps([{
    'id': result.entry_id[:8],
    'layer': result.layer.value,
    'content_type': result.content_type,
    'data': str(result.data)[:300],
    'relevance': 'high'  # Could calculate relevance score
} for result in search_results], indent=2)}

Provide:
1. A synthesized answer to the query
2. Which results were most relevant and why
3. What information might be missing
4. Suggestions for follow-up queries"""
        
        messages = [
            SystemMessage(content="You are synthesizing search results to answer a query. Provide a comprehensive and thoughtful response."),
            HumanMessage(content=synthesis_prompt)
        ]
        
        synthesis_response = await self.chat_model.ainvoke(messages)
        synthesis = synthesis_response.content
        
        print(f"   💬 LLM synthesis: {synthesis[:200]}...")
        
        return {
            "success": True,
            "query": query,
            "retrieval_strategy": strategy,
            "results_found": len(search_results),
            "synthesis": synthesis,
            "results": [{
                "entry_id": r.entry_id,
                "layer": r.layer.value,
                "content_type": r.content_type
            } for r in search_results]
        }
    
    async def _memory_consolidation(self, task):
        """LLM consolidates related memories to reduce redundancy"""
        
        namespace = task.get("namespace", "")
        
        if not namespace:
            return {"success": False, "error": "No namespace provided"}
        
        # Get all memories in the namespace
        memories = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace_prefix": namespace,
            "limit": 20
        })
        
        if len(memories) < 2:
            return {"success": False, "error": "Need at least 2 memories to consolidate"}
        
        print(f"🔗 LLM consolidating {len(memories)} memories in namespace: {namespace}")
        
        # Ask LLM to identify consolidation opportunities
        consolidation_prompt = f"""Analyze these memories and identify consolidation opportunities:

Namespace: {namespace}
Memories:
{json.dumps([{
    'id': mem.entry_id[:8],
    'content_type': mem.content_type,
    'data': str(mem.data)[:400],
    'tags': mem.tags,
    'created': mem.created_at.isoformat()
} for mem in memories], indent=2)}

Identify:
1. Memories that contain duplicate information
2. Memories that could be merged into comprehensive entries
3. Information that could be summarized or compressed
4. Relationships between memories that should be made explicit

Suggest specific consolidation actions."""
        
        messages = [
            SystemMessage(content="You are consolidating memories to reduce redundancy while preserving important information. Be thoughtful about what to merge and what to keep separate."),
            HumanMessage(content=consolidation_prompt)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        consolidation_plan = response.content
        
        print(f"   📝 LLM consolidation plan: {consolidation_plan[:200]}...")
        
        # Store the consolidation analysis
        consolidation_id = await self.store_memory(
            layer=MemoryLayer.SEMANTIC,
            namespace="knowledge/meta/consolidation",
            content_type="consolidation_analysis",
            data={
                "target_namespace": namespace,
                "memories_analyzed": len(memories),
                "consolidation_plan": consolidation_plan,
                "analysis_date": datetime.now().isoformat()
            },
            tags=["consolidation", "meta", "optimization"],
            metadata={"analyzed_by": self.name}
        )
        
        return {
            "success": True,
            "namespace": namespace,
            "memories_analyzed": len(memories),
            "consolidation_plan": consolidation_plan,
            "consolidation_id": consolidation_id
        }
    
    async def _get_topic_memories(self, topic):
        """Get memories related to a topic across layers"""
        
        topic_keywords = topic.lower().split()
        all_memories = []
        
        for layer in [MemoryLayer.SEMANTIC, MemoryLayer.EPISODIC]:
            memories = await self.retrieve_memory(layer, {
                "text_search": topic,
                "limit": 10
            })
            all_memories.extend(memories)
            
            # Also search by tags
            for keyword in topic_keywords[:3]:
                tag_memories = await self.retrieve_memory(layer, {
                    "tags": [keyword],
                    "limit": 5
                })
                all_memories.extend(tag_memories)
        
        # Remove duplicates
        unique_memories = []
        seen_ids = set()
        for memory in all_memories:
            if memory.entry_id not in seen_ids:
                unique_memories.append(memory)
                seen_ids.add(memory.entry_id)
        
        return unique_memories
    
    async def _get_comprehensive_memory_stats(self):
        """Get comprehensive memory statistics"""
        
        stats = {}
        
        for layer in MemoryLayer:
            layer_memories = await self.retrieve_memory(layer, {"limit": 100})
            
            stats[layer.value] = {
                "total_entries": len(layer_memories),
                "content_types": {},
                "namespaces": {},
                "recent_entries": 0
            }
            
            recent_cutoff = datetime.now() - timedelta(days=7)
            
            for memory in layer_memories:
                # Count content types
                content_type = memory.content_type
                stats[layer.value]["content_types"][content_type] = stats[layer.value]["content_types"].get(content_type, 0) + 1
                
                # Count namespaces
                namespace = memory.namespace.split('/')[0] if '/' in memory.namespace else memory.namespace
                stats[layer.value]["namespaces"][namespace] = stats[layer.value]["namespaces"].get(namespace, 0) + 1
                
                # Count recent entries
                if memory.created_at > recent_cutoff:
                    stats[layer.value]["recent_entries"] += 1
        
        return stats
    
    # Wrapper functions for tool integration
    def _analyze_and_store_wrapper(self, text_info: str) -> str:
        """Wrapper for analyze_and_store tool"""
        # This would be used if integrating with function-calling agents
        return f"Would analyze and store: {text_info[:100]}..."
    
    def _retrieve_relevant_wrapper(self, query: str) -> str:
        """Wrapper for retrieve tool"""
        return f"Would retrieve memories for: {query}"
    
    def _consolidate_memories_wrapper(self, namespace: str) -> str:
        """Wrapper for consolidation tool"""
        return f"Would consolidate memories in: {namespace}"
    
    def _update_memory_wrapper(self, update_info: str) -> str:
        """Wrapper for memory update tool"""
        return f"Would update memory: {update_info}"


async def demo_llm_memory_writer():
    """Demonstrate LLM-driven memory operations"""
    
    print("=== LLM-Driven Memory Writer Demo ===\\n")
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not found in environment")
        print("Please set your OpenAI API key for this demo\\n")
        return
    
    # Load test configuration
    config_file = Path(__file__).parent / "config" / "memory_test_config.json"
    
    if not config_file.exists():
        print("❌ Test configuration not found")
        return
    
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    # Initialize LLM memory writer
    print("🤖 Initializing LLM Memory Writer...")
    writer = LLMMemoryWriter(config)
    
    try:
        await writer.start()
        
        print("✅ LLM Memory Writer initialized\\n")
        
        # Phase 1: LLM learns from text and decides what to remember
        print("📚 Phase 1: LLM Learning and Autonomous Memory Storage")
        print("=" * 52)
        
        learning_texts = [
            {
                "text": "Quantum dots are nanoscale semiconductor crystals that exhibit quantum mechanical properties due to their size. They have applications in quantum computing, displays, and medical imaging. The energy levels are size-dependent, making them tunable light sources.",
                "context": "Research literature review"
            },
            {
                "text": "Today we successfully completed a gate voltage sweep on device D14. The measurement showed clear Coulomb blockade diamonds, indicating good quantum dot formation. Temperature was stable at 20mK throughout the 4-hour measurement.",
                "context": "Laboratory experiment log"
            },
            {
                "text": "To fabricate quantum dots: 1) Start with clean silicon wafer, 2) Deposit and pattern metal gates using e-beam lithography, 3) Etch gate structures, 4) Test electrical connectivity before cooldown.",
                "context": "Fabrication procedure"
            }
        ]
        
        learning_results = []
        for i, text_data in enumerate(learning_texts, 1):
            print(f"\\nText {i}: {text_data['context']}")
            print(f"Content: {text_data['text'][:80]}...")
            
            result = await writer.safe_process_task({
                "type": "learn_from_text",
                "text": text_data["text"],
                "context": text_data["context"]
            })
            
            if result.get("success"):
                print(f"✅ LLM processed {result['text_analyzed']} chars")
                print(f"   📊 Planned {result['operations_planned']} operations")
                print(f"   💾 Executed {result['operations_executed']} storage operations")
                learning_results.append(result)
            else:
                print(f"❌ Learning failed: {result.get('error')}")
        
        # Phase 2: LLM organizes knowledge
        print("\\n\\n🗂️ Phase 2: LLM Knowledge Organization")
        print("=" * 35)
        
        organization_result = await writer.safe_process_task({
            "type": "organize_knowledge",
            "topic": "quantum dots"
        })
        
        if organization_result.get("success"):
            print(f"📚 LLM organized {organization_result['memories_analyzed']} memories")
            print(f"💡 Organization suggestions:")
            print(f"   {organization_result['suggestions'][:200]}...")
        else:
            print(f"❌ Organization failed: {organization_result.get('error')}")
        
        # Phase 3: Intelligent retrieval
        print("\\n\\n🔍 Phase 3: LLM Intelligent Retrieval")
        print("=" * 35)
        
        retrieval_queries = [
            "What are the applications of quantum dots?",
            "How do you fabricate quantum dot devices?",
            "What did we learn from device D14 measurements?"
        ]
        
        for query in retrieval_queries:
            print(f"\\nQuery: {query}")
            
            retrieval_result = await writer.safe_process_task({
                "type": "intelligent_retrieval",
                "query": query,
                "context": "User question"
            })
            
            if retrieval_result.get("success"):
                print(f"✅ Found {retrieval_result['results_found']} relevant memories")
                print(f"💬 LLM synthesis: {retrieval_result['synthesis'][:150]}...")
            else:
                print(f"❌ Retrieval failed: {retrieval_result.get('error')}")
        
        # Phase 4: Memory reflection
        print("\\n\\n🤔 Phase 4: LLM Memory Reflection")
        print("=" * 30)
        
        reflection_result = await writer.safe_process_task({
            "type": "memory_reflection"
        })
        
        if reflection_result.get("success"):
            print("🧘 LLM Self-Reflection:")
            print(reflection_result["reflection"][:400] + "...")
            
            stats = reflection_result["memory_stats"]
            print(f"\\n📊 Memory Statistics:")
            for layer, layer_stats in stats.items():
                print(f"   {layer}: {layer_stats['total_entries']} entries, {layer_stats['recent_entries']} recent")
        else:
            print(f"❌ Reflection failed: {reflection_result.get('error')}")
        
        # Phase 5: Memory consolidation
        print("\\n\\n🔗 Phase 5: LLM Memory Consolidation")
        print("=" * 35)
        
        consolidation_result = await writer.safe_process_task({
            "type": "memory_consolidation",
            "namespace": "knowledge"
        })
        
        if consolidation_result.get("success"):
            print(f"🔗 LLM analyzed {consolidation_result['memories_analyzed']} memories")
            print("💡 Consolidation plan:")
            print(f"   {consolidation_result['consolidation_plan'][:200]}...")
        else:
            print(f"❌ Consolidation failed: {consolidation_result.get('error')}")
        
        # Show final statistics
        print("\\n\\n📈 Final Memory System State")
        print("=" * 28)
        
        status = writer.get_status()
        if "memory_stats" in status:
            memory_stats = status["memory_stats"]
            print(f"Memory system: {memory_stats['initialized']}")
            print(f"Active layers: {memory_stats['layers']}")
        
        print("\\n" + "=" * 60)
        print("🎉 LLM-Driven Memory Writer Demo Complete!")
        print("💡 The LLM demonstrated:")
        print("   • Autonomous decision-making about what to remember")
        print("   • Intelligent selection of memory layers and organization")  
        print("   • Self-reflection on learning and memory patterns")
        print("   • Strategic retrieval and knowledge synthesis")
        print("   • Proactive memory consolidation and optimization")
        print("🔧 Check all memory layers to see LLM-organized knowledge")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        await writer.stop()


if __name__ == "__main__":
    # Run the demo
    asyncio.run(demo_llm_memory_writer())