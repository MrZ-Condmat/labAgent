#!/usr/bin/env python3
"""
Workflow Checkpoint Demo

Demonstrates procedural memory for resumable workflows:

1. Creates multi-step laboratory workflows with checkpoints
2. Simulates workflow interruptions and recovery
3. Shows state serialization and deserialization
4. Demonstrates workflow resumption from any checkpoint
5. Tracks workflow execution history and performance

This example showcases how procedural memory enables fault-tolerant
and resumable laboratory automation workflows.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
import uuid
import random

# Add parent directory to Python path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from lab_agent.agents.base_agent import BaseAgent
from lab_agent.memory import MemoryLayer, MemoryEntry
from lab_agent.memory.procedural_memory import WorkflowStatus
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


class WorkflowStep:
    """Represents a single step in a workflow"""
    
    def __init__(self, step_id, name, action, params=None, duration=1.0, failure_rate=0.1):
        self.step_id = step_id
        self.name = name
        self.action = action
        self.params = params or {}
        self.duration = duration  # Simulated duration in seconds
        self.failure_rate = failure_rate
        self.result = None
        self.completed = False
        self.error = None
    
    async def execute(self):
        """Execute this workflow step"""
        print(f"  🔄 Executing step: {self.name}")
        
        # Simulate work
        await asyncio.sleep(self.duration * 0.1)  # Scale down for demo
        
        # Simulate potential failure
        if random.random() < self.failure_rate:
            self.error = f"Simulated failure in {self.name}"
            print(f"    ❌ Step failed: {self.error}")
            return False
        
        self.completed = True
        self.result = {
            "step_id": self.step_id,
            "status": "completed",
            "timestamp": datetime.now().isoformat(),
            "output": f"Successfully completed {self.name}"
        }
        print(f"    ✅ Step completed: {self.name}")
        return True


class WorkflowEngine(BaseAgent):
    """
    Workflow Engine with Checkpoint Capabilities
    
    Manages multi-step workflows with automatic checkpointing
    and recovery from failures.
    """
    
    def __init__(self, config):
        super().__init__("WorkflowEngine", config)
        self.chat_model = None
        self.active_workflows = {}
    
    async def initialize(self):
        """Initialize the workflow engine"""
        
        # Initialize ChatOpenAI for intelligent workflow decisions
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            self.chat_model = ChatOpenAI(
                model="gpt-4o",
                temperature=0.3,
                max_tokens=500,
                api_key=api_key
            )
        
        self.logger.info("Workflow Engine initialized")
    
    async def process_task(self, task):
        """Process workflow-related tasks"""
        
        task_type = task.get("type", "")
        
        if task_type == "start_workflow":
            return await self._start_workflow(task)
        elif task_type == "resume_workflow":
            return await self._resume_workflow(task)
        elif task_type == "get_workflow_status":
            return await self._get_workflow_status(task)
        elif task_type == "list_checkpoints":
            return await self._list_checkpoints(task)
        elif task_type == "analyze_workflow":
            return await self._analyze_workflow(task)
        else:
            return {
                "success": False,
                "error": f"Unknown task type: {task_type}"
            }
    
    async def _start_workflow(self, task):
        """Start a new workflow with checkpointing"""
        
        try:
            workflow_name = task.get("workflow_name", "unnamed_workflow")
            workflow_steps = task.get("steps", [])
            
            if not workflow_steps:
                return {"success": False, "error": "No workflow steps provided"}
            
            workflow_id = f"wf_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{workflow_name}"
            
            # Create workflow steps
            steps = []
            for i, step_data in enumerate(workflow_steps):
                step = WorkflowStep(
                    step_id=f"step_{i+1}",
                    name=step_data.get("name", f"Step {i+1}"),
                    action=step_data.get("action", "generic_action"),
                    params=step_data.get("params", {}),
                    duration=step_data.get("duration", 1.0),
                    failure_rate=step_data.get("failure_rate", 0.1)
                )
                steps.append(step)
            
            # Store workflow in active workflows
            workflow = {
                "workflow_id": workflow_id,
                "name": workflow_name,
                "steps": steps,
                "current_step": 0,
                "status": WorkflowStatus.RUNNING,
                "start_time": datetime.now(),
                "checkpoints": [],
                "total_steps": len(steps)
            }
            
            self.active_workflows[workflow_id] = workflow
            
            print(f"🚀 Starting workflow: {workflow_name} ({workflow_id})")
            print(f"   📋 Total steps: {len(steps)}")
            
            # Create initial checkpoint
            await self._create_checkpoint(workflow_id, "workflow_started")
            
            # Execute workflow
            result = await self._execute_workflow(workflow_id)
            
            return {
                "success": True,
                "workflow_id": workflow_id,
                "workflow_name": workflow_name,
                "execution_result": result
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to start workflow: {e}"
            }
    
    async def _execute_workflow(self, workflow_id):
        """Execute workflow with automatic checkpointing"""
        
        workflow = self.active_workflows.get(workflow_id)
        if not workflow:
            return {"success": False, "error": "Workflow not found"}
        
        try:
            steps = workflow["steps"]
            current_step = workflow["current_step"]
            
            print(f"\\n🔄 Executing workflow: {workflow['name']}")
            
            # Execute remaining steps
            for i in range(current_step, len(steps)):
                step = steps[i]
                workflow["current_step"] = i
                
                print(f"\\n📍 Step {i+1}/{len(steps)}: {step.name}")
                
                # Create checkpoint before step execution
                await self._create_checkpoint(workflow_id, f"before_step_{i+1}")
                
                # Execute step
                success = await step.execute()
                
                if success:
                    # Create checkpoint after successful step
                    await self._create_checkpoint(workflow_id, f"after_step_{i+1}")
                    
                else:
                    # Handle failure
                    workflow["status"] = WorkflowStatus.FAILED
                    workflow["error"] = step.error
                    
                    await self._create_checkpoint(workflow_id, f"failed_at_step_{i+1}")
                    
                    print(f"\\n❌ Workflow failed at step {i+1}: {step.error}")
                    return {
                        "success": False,
                        "error": f"Workflow failed at step {i+1}: {step.error}",
                        "failed_step": i+1,
                        "can_resume": True,
                        "last_checkpoint": workflow["checkpoints"][-1] if workflow["checkpoints"] else None
                    }
                
                # Small delay between steps
                await asyncio.sleep(0.2)
            
            # Workflow completed successfully
            workflow["status"] = WorkflowStatus.COMPLETED
            workflow["end_time"] = datetime.now()
            
            await self._create_checkpoint(workflow_id, "workflow_completed")
            
            print(f"\\n✅ Workflow completed successfully: {workflow['name']}")
            
            duration = workflow["end_time"] - workflow["start_time"]
            
            return {
                "success": True,
                "status": "completed",
                "total_steps": len(steps),
                "duration": str(duration),
                "checkpoints_created": len(workflow["checkpoints"])
            }
            
        except Exception as e:
            workflow["status"] = WorkflowStatus.FAILED
            workflow["error"] = str(e)
            
            await self._create_checkpoint(workflow_id, "workflow_error")
            
            return {
                "success": False,
                "error": f"Workflow execution failed: {e}"
            }
    
    async def _create_checkpoint(self, workflow_id, checkpoint_type):
        """Create a workflow checkpoint in procedural memory"""
        
        workflow = self.active_workflows.get(workflow_id)
        if not workflow:
            return
        
        try:
            # Prepare checkpoint data
            checkpoint_data = {
                "workflow_id": workflow_id,
                "checkpoint_type": checkpoint_type,
                "current_step": workflow["current_step"],
                "workflow_status": workflow["status"].value,
                "timestamp": datetime.now().isoformat()
            }
            
            # Serialize workflow state (excluding non-serializable objects)
            workflow_state = {
                "workflow_id": workflow["workflow_id"],
                "name": workflow["name"], 
                "current_step": workflow["current_step"],
                "status": workflow["status"].value,
                "start_time": workflow["start_time"].isoformat(),
                "total_steps": workflow["total_steps"],
                "step_results": [
                    {
                        "step_id": step.step_id,
                        "name": step.name,
                        "completed": step.completed,
                        "result": step.result,
                        "error": step.error
                    }
                    for step in workflow["steps"]
                ]
            }
            
            # Store checkpoint using memory manager
            if self.memory_manager:
                success = await self.memory_manager.layers[MemoryLayer.PROCEDURAL].store_checkpoint(
                    workflow_id=workflow_id,
                    checkpoint_data={
                        "checkpoint_data": checkpoint_data,
                        "state": workflow_state,
                        "execution_context": {
                            "agent_name": self.name,
                            "checkpoint_type": checkpoint_type
                        },
                        "can_resume": True
                    },
                    status=WorkflowStatus(workflow["status"].value)
                )
                
                if success:
                    workflow["checkpoints"].append(checkpoint_type)
                    print(f"    💾 Checkpoint created: {checkpoint_type}")
                else:
                    print(f"    ⚠️  Failed to create checkpoint: {checkpoint_type}")
        
        except Exception as e:
            print(f"    ❌ Checkpoint creation failed: {e}")
    
    async def _resume_workflow(self, task):
        """Resume a workflow from its latest checkpoint"""
        
        try:
            workflow_id = task.get("workflow_id", "")
            
            if not workflow_id:
                return {"success": False, "error": "No workflow_id provided"}
            
            print(f"🔄 Attempting to resume workflow: {workflow_id}")
            
            # Get latest checkpoint from procedural memory
            if self.memory_manager:
                checkpoint_data = await self.memory_manager.layers[MemoryLayer.PROCEDURAL].resume_workflow_state(workflow_id)
                
                if not checkpoint_data:
                    return {"success": False, "error": "No resumable checkpoint found"}
                
                print(f"📂 Found checkpoint from: {checkpoint_data['checkpoint_time']}")
                
                # Restore workflow state
                workflow_state = checkpoint_data["state"]
                
                # Reconstruct workflow object
                restored_workflow = {
                    "workflow_id": workflow_state["workflow_id"],
                    "name": workflow_state["name"],
                    "current_step": workflow_state["current_step"],
                    "status": WorkflowStatus(workflow_state["status"]),
                    "start_time": datetime.fromisoformat(workflow_state["start_time"]),
                    "total_steps": workflow_state["total_steps"],
                    "checkpoints": [],
                    "steps": []
                }
                
                # Reconstruct steps
                for step_data in workflow_state["step_results"]:
                    step = WorkflowStep(
                        step_id=step_data["step_id"],
                        name=step_data["name"],
                        action="restored_action",
                        duration=1.0,
                        failure_rate=0.05  # Lower failure rate for resumed workflows
                    )
                    step.completed = step_data["completed"]
                    step.result = step_data["result"]
                    step.error = step_data["error"]
                    
                    restored_workflow["steps"].append(step)
                
                # Add to active workflows
                self.active_workflows[workflow_id] = restored_workflow
                
                print(f"✅ Workflow restored at step {restored_workflow['current_step'] + 1}/{restored_workflow['total_steps']}")
                
                # Continue execution from where it left off
                result = await self._execute_workflow(workflow_id)
                
                return {
                    "success": True,
                    "workflow_id": workflow_id,
                    "resumed_from_step": restored_workflow['current_step'] + 1,
                    "execution_result": result
                }
            
            else:
                return {"success": False, "error": "Memory system not available"}
                
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to resume workflow: {e}"
            }
    
    async def _get_workflow_status(self, task):
        """Get status of a workflow"""
        
        workflow_id = task.get("workflow_id", "")
        
        if workflow_id in self.active_workflows:
            workflow = self.active_workflows[workflow_id]
            
            completed_steps = sum(1 for step in workflow["steps"] if step.completed)
            
            return {
                "success": True,
                "workflow_id": workflow_id,
                "name": workflow["name"],
                "status": workflow["status"].value,
                "current_step": workflow["current_step"] + 1,
                "total_steps": workflow["total_steps"],
                "completed_steps": completed_steps,
                "progress": f"{completed_steps}/{workflow['total_steps']}",
                "checkpoints": len(workflow["checkpoints"])
            }
        else:
            return {"success": False, "error": "Workflow not found in active workflows"}
    
    async def _list_checkpoints(self, task):
        """List checkpoints for a workflow"""
        
        workflow_id = task.get("workflow_id", "")
        
        if not workflow_id:
            return {"success": False, "error": "No workflow_id provided"}
        
        # Get checkpoints from procedural memory
        if self.memory_manager:
            checkpoints = await self.memory_manager.retrieve(MemoryLayer.PROCEDURAL, {
                "workflow_id": workflow_id,
                "content_type": "checkpoint"
            })
            
            checkpoint_list = []
            for checkpoint in checkpoints:
                checkpoint_list.append({
                    "checkpoint_id": checkpoint.entry_id,
                    "type": checkpoint.data.get("checkpoint_data", {}).get("checkpoint_type", "unknown"),
                    "step": checkpoint.data.get("checkpoint_data", {}).get("current_step", 0),
                    "timestamp": checkpoint.created_at.isoformat(),
                    "can_resume": checkpoint.metadata.get("can_resume", False)
                })
            
            # Sort by timestamp
            checkpoint_list.sort(key=lambda x: x["timestamp"])
            
            return {
                "success": True,
                "workflow_id": workflow_id,
                "checkpoints": checkpoint_list,
                "total_checkpoints": len(checkpoint_list)
            }
        else:
            return {"success": False, "error": "Memory system not available"}
    
    async def _analyze_workflow(self, task):
        """Analyze workflow performance using GPT-4"""
        
        workflow_id = task.get("workflow_id", "")
        
        if not self.chat_model:
            return {"success": False, "error": "GPT-4 not available for analysis"}
        
        # Get workflow data
        checkpoints = await self._list_checkpoints({"workflow_id": workflow_id})
        
        if not checkpoints.get("success"):
            return {"success": False, "error": "Could not retrieve workflow data"}
        
        workflow_data = checkpoints["checkpoints"]
        
        # Analyze with GPT-4
        analysis_prompt = f"""Analyze this workflow execution data:

Workflow ID: {workflow_id}
Total checkpoints: {len(workflow_data)}

Checkpoint timeline:
{json.dumps(workflow_data, indent=2)}

Please provide:
1. Workflow performance summary
2. Any issues or bottlenecks identified
3. Recommendations for optimization
4. Risk assessment based on failure patterns

Keep the analysis concise and actionable."""
        
        messages = [
            SystemMessage(content="You are a workflow analysis expert. Analyze the execution data and provide insights."),
            HumanMessage(content=analysis_prompt)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        
        return {
            "success": True,
            "workflow_id": workflow_id,
            "analysis": response.content,
            "checkpoint_count": len(workflow_data),
            "analyzed_at": datetime.now().isoformat()
        }


async def demo_workflow_checkpoints():
    """Demonstrate workflow checkpoint capabilities"""
    
    print("=== Workflow Checkpoint Demo ===\\n")
    
    # Load test configuration
    config_file = Path(__file__).parent / "config" / "memory_test_config.json"
    
    if not config_file.exists():
        print("❌ Test configuration not found")
        return
    
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    # Initialize workflow engine
    print("⚙️ Initializing Workflow Engine...")
    engine = WorkflowEngine(config)
    
    try:
        await engine.start()
        
        print("✅ Workflow Engine initialized with procedural memory\\n")
        
        # Define a complex laboratory workflow
        workflow_steps = [
            {
                "name": "Initialize Equipment",
                "action": "equipment.initialize",
                "duration": 2.0,
                "failure_rate": 0.05,
                "params": {"equipment": ["multimeter", "function_generator"]}
            },
            {
                "name": "Cool Down Cryostat",
                "action": "cryostat.cooldown", 
                "duration": 5.0,
                "failure_rate": 0.15,
                "params": {"target_temperature": "20mK", "rate": "5mK/min"}
            },
            {
                "name": "Calibrate Instruments",
                "action": "instruments.calibrate",
                "duration": 3.0,
                "failure_rate": 0.10,
                "params": {"instruments": ["lockin", "voltmeter"]}
            },
            {
                "name": "Run Gate Sweep",
                "action": "measurement.gate_sweep",
                "duration": 4.0,
                "failure_rate": 0.20,
                "params": {"voltage_range": "±100mV", "steps": 201}
            },
            {
                "name": "Analyze Data",
                "action": "analysis.process_data",
                "duration": 2.0,
                "failure_rate": 0.05,
                "params": {"analysis_type": "conductance"}
            },
            {
                "name": "Generate Report",
                "action": "report.generate",
                "duration": 1.0,
                "failure_rate": 0.02,
                "params": {"format": "pdf", "include_plots": True}
            }
        ]
        
        # Start workflow
        print("🚀 Starting Complex Laboratory Workflow")
        print("=" * 50)
        
        start_result = await engine.safe_process_task({
            "type": "start_workflow",
            "workflow_name": "quantum_dot_measurement",
            "steps": workflow_steps
        })
        
        if start_result.get("success"):
            workflow_id = start_result["workflow_id"]
            execution_result = start_result["execution_result"]
            
            print(f"\\nWorkflow ID: {workflow_id}")
            
            # Check if workflow completed or failed
            if execution_result.get("success"):
                print(f"✅ Workflow completed successfully!")
                print(f"   Duration: {execution_result['duration']}")
                print(f"   Checkpoints created: {execution_result['checkpoints_created']}")
            else:
                print(f"❌ Workflow failed: {execution_result['error']}")
                
                if execution_result.get("can_resume"):
                    print(f"💡 Workflow can be resumed from step {execution_result.get('failed_step', 'unknown')}")
                    
                    # List checkpoints
                    print("\\n📋 Available Checkpoints:")
                    checkpoints_result = await engine.safe_process_task({
                        "type": "list_checkpoints",
                        "workflow_id": workflow_id
                    })
                    
                    if checkpoints_result.get("success"):
                        checkpoints = checkpoints_result["checkpoints"]
                        for checkpoint in checkpoints[-5:]:  # Show last 5
                            step_info = f" (Step {checkpoint['step'] + 1})" if checkpoint['step'] >= 0 else ""
                            print(f"  • {checkpoint['type']}{step_info} - {checkpoint['timestamp']}")
                    
                    # Attempt to resume workflow
                    print("\\n🔄 Attempting to resume workflow...")
                    
                    resume_result = await engine.safe_process_task({
                        "type": "resume_workflow",
                        "workflow_id": workflow_id
                    })
                    
                    if resume_result.get("success"):
                        print(f"✅ Workflow resumed from step {resume_result['resumed_from_step']}")
                        
                        final_result = resume_result["execution_result"]
                        if final_result.get("success"):
                            print(f"🎉 Workflow completed after resume!")
                        else:
                            print(f"❌ Workflow failed again: {final_result.get('error')}")
                    else:
                        print(f"❌ Failed to resume workflow: {resume_result.get('error')}")
        
        else:
            print(f"❌ Failed to start workflow: {start_result.get('error')}")
            return
        
        # Show final workflow status
        print("\\n📊 Final Workflow Status:")
        print("-" * 30)
        
        status_result = await engine.safe_process_task({
            "type": "get_workflow_status",
            "workflow_id": workflow_id
        })
        
        if status_result.get("success"):
            status = status_result
            print(f"Name: {status['name']}")
            print(f"Status: {status['status']}")
            print(f"Progress: {status['progress']}")
            print(f"Completed Steps: {status['completed_steps']}/{status['total_steps']}")
            print(f"Checkpoints: {status['checkpoints']}")
        
        # Analyze workflow if GPT-4 is available
        if os.getenv("OPENAI_API_KEY"):
            print("\\n🧠 AI Workflow Analysis:")
            print("-" * 25)
            
            analysis_result = await engine.safe_process_task({
                "type": "analyze_workflow",
                "workflow_id": workflow_id
            })
            
            if analysis_result.get("success"):
                print(analysis_result["analysis"])
            else:
                print(f"Analysis failed: {analysis_result.get('error')}")
        
        # Demonstrate multiple workflow execution patterns
        print("\\n\\n🔄 Testing Multiple Workflow Patterns")
        print("=" * 40)
        
        # Quick successful workflow
        quick_workflow = [
            {"name": "Quick Test", "action": "test", "duration": 0.5, "failure_rate": 0.0},
            {"name": "Quick Analysis", "action": "analyze", "duration": 0.5, "failure_rate": 0.0}
        ]
        
        quick_result = await engine.safe_process_task({
            "type": "start_workflow",
            "workflow_name": "quick_test",
            "steps": quick_workflow
        })
        
        if quick_result.get("success"):
            print(f"✅ Quick workflow completed: {quick_result['workflow_name']}")
        
        print("\\n" + "=" * 60)
        print("🎉 Workflow Checkpoint Demo Complete!")
        print("💡 The engine demonstrated:")
        print("   • Automatic checkpointing during workflow execution")
        print("   • Recovery from failures using stored checkpoints")
        print("   • Workflow state persistence in procedural memory")
        print("   • AI-powered workflow analysis and optimization")
        print("🔧 Check the procedural memory storage to see checkpoint data")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        await engine.stop()


if __name__ == "__main__":
    # Run the demo
    asyncio.run(demo_workflow_checkpoints())