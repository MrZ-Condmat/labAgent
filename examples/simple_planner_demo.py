#!/usr/bin/env python3
"""
Simple Agent Planner Demo

Demonstrates the new simple agent-based planner that converts
natural language intents into task graphs using GPT-4o.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

# Add the parent directory to the Python path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from lab_agent.agents.agent_planner import AgentPlanner


async def demo_agent_planner():
    """Demonstrate the agent planner functionality"""
    
    print("=== Simple Agent Planner Demo ===\n")
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not found in environment")
        print("Please set your OpenAI API key:")
        print("export OPENAI_API_KEY='your-api-key-here'\n")
        return
    
    # Initialize the agent planner
    print("🤖 Initializing Agent Planner...")
    config = {
        "config_dir": "./lab_agent/config/planner"
    }
    
    planner = AgentPlanner(config)
    
    try:
        await planner.start()
        
        if not planner.is_available():
            print("❌ Agent Planner not available")
            return
        
        print("✅ Agent Planner initialized successfully\n")
        
        # Test cases
        test_cases = [
            {
                "intent": "Cool down device D14 to 20 mK and run a gate sweep from -50 to +50 mV",
                "description": "Complex measurement workflow"
            },
            {
                "intent": "Find recent papers about topological insulators from the last month",
                "description": "Literature research task"
            },
            {
                "intent": "Process receipt for lab equipment purchase",
                "description": "Administrative workflow"
            },
            {
                "intent": "Take microscope image of sample A1 at 10x magnification",
                "description": "Imaging task"
            }
        ]
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"🧪 Test {i}: {test_case['description']}")
            print(f"📝 Intent: {test_case['intent']}")
            print("⏳ Generating task graph...")
            
            # Create task graph
            task = {
                "type": "create_task_graph",
                "intent": test_case["intent"],
                "owner": "demo_user",
                "priority": "normal",
                "runlevel": "dry-run"
            }
            
            result = await planner.process_task(task)
            
            if result["success"]:
                task_graph = result["task_graph"]
                validation_errors = result.get("validation_errors", [])
                
                print("✅ Task graph generated successfully!")
                print(f"📊 Graph ID: {task_graph['graph_id']}")
                print(f"🔢 Nodes: {len(task_graph['nodes'])}")
                print(f"⏱️  Estimated duration: {task_graph.get('estimated_duration', 'unknown')}")
                
                if validation_errors:
                    print(f"⚠️  Validation warnings: {len(validation_errors)}")
                
                # Show first few nodes
                nodes = task_graph['nodes']
                node_ids = list(nodes.keys())[:3]  # Show first 3 nodes
                
                print("\n📋 Sample nodes:")
                for node_id in node_ids:
                    node = nodes[node_id]
                    print(f"  • {node_id}: {node['agent']} with {len(node['tools'])} tools")
                
            else:
                print(f"❌ Failed to generate task graph: {result['error']}")
            
            print("-" * 60 + "\n")
        
        # Test parameter extraction
        print("🔍 Testing parameter extraction...")
        param_task = {
            "type": "extract_parameters",
            "text": "Cool device D14 to 20 mK using rate of 5 mK/min, then sweep gate voltage from -100 mV to +100 mV"
        }
        
        param_result = await planner.process_task(param_task)
        
        if param_result["success"]:
            params = param_result["parameters"]
            print("✅ Parameters extracted:")
            for key, value in params.items():
                if value:
                    print(f"  • {key}: {value}")
        else:
            print(f"❌ Parameter extraction failed: {param_result['error']}")
        
        print("\n" + "=" * 60)
        print("🎉 Demo completed successfully!")
        print("💡 The agent planner can convert natural language into structured task graphs")
        print("🔧 Task graphs can be executed by appropriate workflow engines")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        await planner.stop()


def print_task_graph_details(task_graph_data):
    """Print detailed task graph information"""
    
    print(f"\n📊 Detailed Task Graph: {task_graph_data['graph_id']}")
    print(f"🎯 Goal: {task_graph_data['task_spec']['goal']}")
    print(f"👤 Owner: {task_graph_data['task_spec']['owner']}")
    print(f"🚦 Run level: {task_graph_data['task_spec']['runlevel']}")
    print(f"🔗 Entry points: {', '.join(task_graph_data.get('entry_points', []))}")
    
    if task_graph_data.get('safety_requirements'):
        print(f"🛡️  Safety requirements: {len(task_graph_data['safety_requirements'])}")
    
    print("\n📋 All nodes:")
    for node_id, node in task_graph_data['nodes'].items():
        print(f"\n  🔹 {node_id}")
        print(f"    Agent: {node['agent']}")
        print(f"    Tools: {', '.join(node['tools']) if node['tools'] else 'none'}")
        if node['params']:
            print(f"    Params: {json.dumps(node['params'], indent=6)}")
        if node['guards']:
            print(f"    Guards: {', '.join(node['guards'])}")
        if node['on_success']:
            print(f"    On success: {', '.join(node['on_success'])}")
        if node['on_fail']:
            print(f"    On fail: {', '.join(node['on_fail'])}")


if __name__ == "__main__":
    # Run the demo
    asyncio.run(demo_agent_planner())