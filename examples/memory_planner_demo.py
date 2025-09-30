#!/usr/bin/env python3
"""
Memory-Enhanced Agent Planner Demo

Demonstrates how the AgentPlanner can use memory to:
1. Remember previous task graphs and reuse successful patterns
2. Learn from task execution history  
3. Store and retrieve planning knowledge
4. Track planning performance over time

This example shows the integration between LLMs (GPT-4) and the memory system
for intelligent task planning with continuous learning.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta

# Add parent directory to Python path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from lab_agent.agents.agent_planner import AgentPlanner
from lab_agent.memory import MemoryLayer, MemoryEntry
from lab_agent.planner.task_graph import RunLevel, Priority


class MemoryEnhancedPlanner(AgentPlanner):
    """
    Enhanced planner that uses memory to improve planning over time
    
    Adds memory-based learning capabilities:
    - Stores successful task graphs for reuse
    - Learns from failed planning attempts
    - Builds knowledge base of planning patterns
    - Provides context-aware planning suggestions
    """
    
    def __init__(self, config):
        super().__init__(config)
        self.planning_session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    async def process_task(self, task):
        """Enhanced task processing with memory integration"""
        
        # First, try to find similar tasks in memory
        similar_tasks = await self._find_similar_tasks(task)
        
        if similar_tasks:
            self.logger.info(f"Found {len(similar_tasks)} similar tasks in memory")
            task["context"] = {
                "similar_tasks": [entry.data for entry in similar_tasks[:3]],
                "learning_enabled": True
            }
        
        # Process the task with the original logic
        result = await super().process_task(task)
        
        # Store the planning result in memory
        if result.get("success"):
            await self._store_planning_result(task, result)
        else:
            await self._store_planning_failure(task, result)
        
        return result
    
    async def _find_similar_tasks(self, task):
        """Find similar tasks in semantic memory"""
        
        if not self.memory_manager:
            return []
        
        intent = task.get("intent", "")
        task_type = task.get("type", "")
        
        # Search for similar planning tasks
        query = {
            "namespace_prefix": "knowledge/planning",
            "content_type": "planning_result", 
            "tags": ["planning", task_type],
            "limit": 5
        }
        
        return await self.memory_manager.retrieve(MemoryLayer.SEMANTIC, query)
    
    async def _store_planning_result(self, task, result):
        """Store successful planning result in semantic memory"""
        
        if not self.memory_manager:
            return
        
        # Extract key information
        intent = task.get("intent", "")
        task_graph = result.get("task_graph", {})
        
        planning_data = {
            "intent": intent,
            "task_input": task,
            "task_graph": task_graph,
            "success": True,
            "planning_time": datetime.now().isoformat(),
            "node_count": len(task_graph.get("nodes", {})),
            "complexity_score": self._calculate_complexity(task_graph)
        }
        
        # Store in semantic memory for reuse
        entry = MemoryEntry(
            entry_id=f"planning_success_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            layer=MemoryLayer.SEMANTIC,
            namespace="knowledge/planning/successes",
            content_type="planning_result",
            data=planning_data,
            metadata={
                "intent_keywords": self._extract_keywords(intent),
                "task_type": task.get("type", "unknown"),
                "runlevel": task.get("runlevel", "dry-run"),
                "complexity": planning_data["complexity_score"]
            },
            tags=["planning", "success", task.get("type", "unknown")],
            visibility="lab"
        )
        
        await self.memory_manager.store(entry)
        self.logger.info(f"Stored successful planning result: {entry.entry_id}")
    
    async def _store_planning_failure(self, task, result):
        """Store planning failure for learning"""
        
        if not self.memory_manager:
            return
        
        failure_data = {
            "intent": task.get("intent", ""),
            "task_input": task,
            "error": result.get("error", ""),
            "failure_time": datetime.now().isoformat(),
            "success": False
        }
        
        # Store in episodic memory (temporary)
        entry = MemoryEntry(
            entry_id=f"planning_failure_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            layer=MemoryLayer.EPISODIC,
            namespace=f"agents/planner/sessions/{self.planning_session_id}",
            content_type="planning_failure",
            data=failure_data,
            metadata={
                "agent_name": self.name,
                "session_id": self.planning_session_id
            },
            tags=["planning", "failure"],
            ttl=datetime.now() + timedelta(days=7)
        )
        
        await self.memory_manager.store(entry)
        self.logger.warning(f"Stored planning failure: {entry.entry_id}")
    
    def _extract_keywords(self, text):
        """Extract keywords from intent text for indexing"""
        # Simple keyword extraction (in practice, could use NLP libraries)
        common_words = {"a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"}
        words = text.lower().split()
        keywords = [word.strip('.,!?') for word in words if word not in common_words and len(word) > 2]
        return keywords[:10]  # Return top 10 keywords
    
    def _calculate_complexity(self, task_graph):
        """Calculate complexity score for task graph"""
        nodes = task_graph.get("nodes", {})
        node_count = len(nodes)
        
        # Factor in connections, tools, etc.
        total_tools = sum(len(node.get("tools", [])) for node in nodes.values())
        total_conditions = sum(len(node.get("guards", [])) for node in nodes.values())
        
        complexity = node_count + (total_tools * 0.5) + (total_conditions * 0.3)
        return round(complexity, 2)
    
    async def get_planning_insights(self):
        """Get insights from planning history"""
        
        if not self.memory_manager:
            return {"error": "Memory system not available"}
        
        # Get recent successes
        success_query = {
            "namespace": "knowledge/planning/successes",
            "content_type": "planning_result",
            "limit": 10
        }
        
        successes = await self.memory_manager.retrieve(MemoryLayer.SEMANTIC, success_query)
        
        # Get recent failures
        failure_query = {
            "namespace_prefix": "agents/planner",
            "content_type": "planning_failure",
            "limit": 10
        }
        
        failures = await self.memory_manager.retrieve(MemoryLayer.EPISODIC, failure_query)
        
        # Generate insights
        insights = {
            "total_planning_attempts": len(successes) + len(failures),
            "success_rate": len(successes) / (len(successes) + len(failures)) if (successes or failures) else 0,
            "average_complexity": sum(s.metadata.get("complexity", 0) for s in successes) / len(successes) if successes else 0,
            "common_task_types": {},
            "recent_trends": []
        }
        
        # Analyze task type distribution
        for success in successes:
            task_type = success.metadata.get("task_type", "unknown")
            insights["common_task_types"][task_type] = insights["common_task_types"].get(task_type, 0) + 1
        
        return insights


async def demo_memory_enhanced_planning():
    """Demonstrate memory-enhanced planning capabilities"""
    
    print("=== Memory-Enhanced Agent Planner Demo ===\n")
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not found in environment")
        print("Please set your OpenAI API key for this demo\n")
        return
    
    # Load test configuration
    config_file = Path(__file__).parent / "config" / "memory_test_config.json"
    
    if not config_file.exists():
        print("❌ Test configuration not found")
        return
    
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    config["config_dir"] = "./lab_agent/config/planner"
    
    # Initialize memory-enhanced planner
    print("🧠 Initializing Memory-Enhanced Planner...")
    planner = MemoryEnhancedPlanner(config)
    
    try:
        await planner.start()
        
        if not planner.is_available():
            print("❌ Planner not available")
            return
        
        print("✅ Planner initialized with memory and safety systems\n")
        
        # Test scenarios that demonstrate memory learning
        test_scenarios = [
            {
                "name": "Device Cooldown Task",
                "task": {
                    "type": "create_task_graph",
                    "intent": "Cool down device D14 to 20 mK and stabilize temperature",
                    "owner": "test_user",
                    "runlevel": "dry-run"
                }
            },
            {
                "name": "Similar Device Cooldown (should use memory)",
                "task": {
                    "type": "create_task_graph", 
                    "intent": "Cool device D15 to 20 mK for measurement preparation",
                    "owner": "test_user",
                    "runlevel": "dry-run"
                }
            },
            {
                "name": "Gate Sweep Measurement",
                "task": {
                    "type": "create_task_graph",
                    "intent": "Run gate voltage sweep from -100mV to +100mV on device D14",
                    "owner": "test_user", 
                    "runlevel": "dry-run"
                }
            },
            {
                "name": "Similar Gate Sweep (should learn from previous)",
                "task": {
                    "type": "create_task_graph",
                    "intent": "Perform gate sweep measurement on device D15 from -50mV to +50mV",
                    "owner": "test_user",
                    "runlevel": "dry-run"
                }
            },
            {
                "name": "Complex Multi-Step Task",
                "task": {
                    "type": "create_task_graph",
                    "intent": "Cool device D14 to 20mK, run gate map, then take microscope images",
                    "owner": "test_user",
                    "runlevel": "dry-run"
                }
            }
        ]
        
        # Execute test scenarios
        for i, scenario in enumerate(test_scenarios, 1):
            print(f"🧪 Test {i}: {scenario['name']}")
            print(f"📝 Intent: {scenario['task']['intent']}")
            
            start_time = datetime.now()
            result = await planner.safe_process_task(scenario['task'])
            end_time = datetime.now()
            
            planning_time = (end_time - start_time).total_seconds()
            
            if result.get("success"):
                task_graph = result.get("task_graph", {})
                node_count = len(task_graph.get("nodes", {}))
                
                print(f"✅ Planning successful!")
                print(f"📊 Generated {node_count} nodes in {planning_time:.2f}s")
                print(f"🆔 Graph ID: {task_graph.get('graph_id', 'N/A')}")
                
                # Show memory integration info
                if "context" in scenario['task']:
                    similar_count = len(scenario['task']['context'].get('similar_tasks', []))
                    print(f"🧠 Used {similar_count} similar tasks from memory")
                
            else:
                print(f"❌ Planning failed: {result.get('error', 'Unknown error')}")
            
            print(f"⏱️  Processing time: {planning_time:.2f} seconds")
            print("-" * 60 + "\n")
            
            # Small delay between scenarios
            await asyncio.sleep(1)
        
        # Show planning insights
        print("📈 Planning Insights from Memory:")
        insights = await planner.get_planning_insights()
        
        print(f"  • Total planning attempts: {insights.get('total_planning_attempts', 0)}")
        print(f"  • Success rate: {insights.get('success_rate', 0):.1%}")
        print(f"  • Average complexity: {insights.get('average_complexity', 0):.1f}")
        
        common_types = insights.get('common_task_types', {})
        if common_types:
            print("  • Common task types:")
            for task_type, count in common_types.items():
                print(f"    - {task_type}: {count} tasks")
        
        print("\n" + "=" * 60)
        print("🎉 Memory-Enhanced Planning Demo Complete!")
        print("💡 The planner learned from previous tasks and stored knowledge for future use")
        print("🔧 Check the memory storage directories to see stored planning data")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        await planner.stop()


if __name__ == "__main__":
    # Run the demo
    asyncio.run(demo_memory_enhanced_planning())