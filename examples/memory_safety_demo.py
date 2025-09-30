#!/usr/bin/env python3
"""
Memory-Aware Safety Demo

Demonstrates how agents use memory to learn and improve safety decisions:

1. Shows safety system learning from past incidents
2. Demonstrates constitutional AI using memory context  
3. Tracks safety patterns and blocked actions
4. Uses GPT-4 to reason about safety based on history
5. Shows human approval workflows with memory context

This example illustrates how episodic memory enhances safety systems
with learning, pattern recognition, and contextual decision-making.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
import uuid

# Add parent directory to Python path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from lab_agent.agents.base_agent import BaseAgent
from lab_agent.memory import MemoryLayer, MemoryEntry
from lab_agent.safety import SafetyLevel
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


class SafetyLearningAgent(BaseAgent):
    """
    Safety-Learning Agent
    
    An agent that learns from safety incidents and improves
    its safety decisions over time using memory.
    """
    
    def __init__(self, config):
        super().__init__("SafetyLearningAgent", config)
        self.chat_model = None
    
    async def initialize(self):
        """Initialize the safety learning agent"""
        
        # Initialize ChatOpenAI for safety reasoning
        api_key = os.getenv("OPENAI_API_KEY") 
        if api_key:
            self.chat_model = ChatOpenAI(
                model="gpt-4o",
                temperature=0.2,  # Lower temperature for safety decisions
                max_tokens=800,
                api_key=api_key
            )
        
        self.logger.info("Safety Learning Agent initialized")
    
    async def process_task(self, task):
        """Process various safety-related tasks"""
        
        task_type = task.get("type", "")
        
        if task_type == "risky_action":
            return await self._attempt_risky_action(task)
        elif task_type == "analyze_safety_patterns":
            return await self._analyze_safety_patterns(task)
        elif task_type == "safety_recommendation":
            return await self._get_safety_recommendation(task)
        elif task_type == "incident_report":
            return await self._create_incident_report(task)
        elif task_type == "safety_training":
            return await self._safety_training_session(task)
        else:
            return {
                "success": False,
                "error": f"Unknown task type: {task_type}"
            }
    
    async def _attempt_risky_action(self, task):
        """Attempt a potentially risky action with safety checks"""
        
        action = task.get("action", {})
        action_description = action.get("description", "Unknown action")
        risk_level = action.get("risk_level", "medium")
        
        print(f"🔍 Evaluating action: {action_description}")
        print(f"   Initial risk level: {risk_level}")
        
        # Check safety history for similar actions
        safety_context = await self._get_safety_context(action)
        
        if safety_context.get("past_incidents"):
            print(f"   ⚠️ Found {len(safety_context['past_incidents'])} past incidents")
        
        # Use enhanced safety processing with memory context
        result = await self.safe_process_task({
            "type": "execute_action",
            "action": action,
            "safety_context": safety_context
        })
        
        # Learn from the safety decision
        await self._record_safety_decision(action, result, safety_context)
        
        return result
    
    async def _get_safety_context(self, action):
        """Get safety context from memory for similar actions"""
        
        # Search for past safety decisions
        past_decisions = await self.retrieve_memory(MemoryLayer.EPISODIC, {
            "namespace_prefix": "safety/decisions",
            "tags": ["safety_decision"],
            "limit": 10
        })
        
        # Search for past incidents
        past_incidents = await self.retrieve_memory(MemoryLayer.EPISODIC, {
            "namespace_prefix": "safety/incidents", 
            "tags": ["incident"],
            "limit": 5
        })
        
        # Search for safety patterns
        safety_patterns = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace": "knowledge/safety/patterns",
            "content_type": "safety_pattern",
            "limit": 5
        })
        
        # Analyze action similarity
        action_keywords = self._extract_action_keywords(action.get("description", ""))
        
        relevant_decisions = []
        for decision in past_decisions:
            decision_action = decision.data.get("action", {})
            decision_keywords = self._extract_action_keywords(decision_action.get("description", ""))
            
            # Simple similarity check
            if any(keyword in decision_keywords for keyword in action_keywords):
                relevant_decisions.append(decision.data)
        
        relevant_incidents = []
        for incident in past_incidents:
            incident_keywords = self._extract_action_keywords(incident.data.get("description", ""))
            
            if any(keyword in incident_keywords for keyword in action_keywords):
                relevant_incidents.append(incident.data)
        
        return {
            "past_decisions": relevant_decisions[:3],  # Most recent 3
            "past_incidents": relevant_incidents[:2],  # Most recent 2
            "safety_patterns": [p.data for p in safety_patterns],
            "action_keywords": action_keywords
        }
    
    def _extract_action_keywords(self, description):
        """Extract keywords from action description"""
        # Simple keyword extraction
        risky_keywords = [
            "voltage", "current", "power", "heat", "cool", "move", "rotate",
            "magnet", "laser", "chemical", "pressure", "vacuum", "gas"
        ]
        
        description_lower = description.lower()
        found_keywords = [keyword for keyword in risky_keywords if keyword in description_lower]
        
        # Add general words
        words = [word.strip('.,!?') for word in description_lower.split() if len(word) > 3]
        found_keywords.extend(words[:5])  # First 5 words
        
        return list(set(found_keywords))
    
    async def _record_safety_decision(self, action, result, safety_context):
        """Record safety decision for future learning"""
        
        decision_data = {
            "action": action,
            "safety_result": result.get("safety_result", {}),
            "decision": "approved" if result.get("success") else "blocked",
            "safety_context_used": {
                "past_decisions": len(safety_context.get("past_decisions", [])),
                "past_incidents": len(safety_context.get("past_incidents", [])),
                "patterns": len(safety_context.get("safety_patterns", []))
            },
            "timestamp": datetime.now().isoformat(),
            "agent_name": self.name
        }
        
        await self.store_memory(
            layer=MemoryLayer.EPISODIC,
            namespace="safety/decisions",
            content_type="safety_decision",
            data=decision_data,
            tags=["safety_decision", action.get("risk_level", "unknown")],
            metadata={
                "action_type": action.get("type", "unknown"),
                "risk_level": action.get("risk_level", "unknown"),
                "decision": decision_data["decision"]
            }
        )
        
        print(f"   📝 Recorded safety decision: {decision_data['decision']}")
    
    async def _analyze_safety_patterns(self, task):
        """Analyze safety patterns using memory and GPT-4"""
        
        if not self.chat_model:
            return {"success": False, "error": "GPT-4 not available for analysis"}
        
        # Get recent safety decisions
        recent_decisions = await self.retrieve_memory(MemoryLayer.EPISODIC, {
            "namespace": "safety/decisions",
            "content_type": "safety_decision",
            "limit": 20
        })
        
        if not recent_decisions:
            return {
                "success": True,
                "message": "No safety decisions found for analysis",
                "patterns": []
            }
        
        # Prepare data for analysis
        decision_summary = []
        blocked_count = 0
        approved_count = 0
        
        for decision in recent_decisions:
            data = decision.data
            decision_type = data.get("decision", "unknown")
            action_desc = data.get("action", {}).get("description", "Unknown")
            
            decision_summary.append({
                "action": action_desc[:50],  # Truncate for analysis
                "decision": decision_type,
                "risk_level": data.get("action", {}).get("risk_level", "unknown"),
                "timestamp": data.get("timestamp", "")
            })
            
            if decision_type == "blocked":
                blocked_count += 1
            else:
                approved_count += 1
        
        # Analyze with GPT-4
        analysis_prompt = f"""Analyze these safety decisions to identify patterns:

Total decisions: {len(decision_summary)}
Blocked actions: {blocked_count}
Approved actions: {approved_count}

Recent decisions:
{json.dumps(decision_summary, indent=2)}

Please identify:
1. Common patterns in blocked vs approved actions
2. Risk factors that lead to blocking
3. Trends over time
4. Recommendations for improving safety decisions
5. Potential areas of concern

Provide a structured analysis with actionable insights."""
        
        messages = [
            SystemMessage(content="You are a safety analysis expert. Analyze the decision patterns and provide insights."),
            HumanMessage(content=analysis_prompt)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        
        # Store the analysis as a safety pattern
        pattern_data = {
            "analysis": response.content,
            "decisions_analyzed": len(decision_summary),
            "blocked_percentage": (blocked_count / len(decision_summary)) * 100 if decision_summary else 0,
            "analysis_date": datetime.now().isoformat(),
            "agent_name": self.name
        }
        
        await self.store_memory(
            layer=MemoryLayer.SEMANTIC,
            namespace="knowledge/safety/patterns",
            content_type="safety_pattern", 
            data=pattern_data,
            tags=["safety_analysis", "pattern", "gpt4_analysis"],
            metadata={
                "decisions_count": len(decision_summary),
                "blocked_count": blocked_count,
                "approved_count": approved_count
            }
        )
        
        return {
            "success": True,
            "analysis": response.content,
            "statistics": {
                "total_decisions": len(decision_summary),
                "blocked_actions": blocked_count,
                "approved_actions": approved_count,
                "block_rate": (blocked_count / len(decision_summary)) * 100 if decision_summary else 0
            }
        }
    
    async def _get_safety_recommendation(self, task):
        """Get safety recommendation based on memory and current situation"""
        
        situation = task.get("situation", "")
        context = task.get("context", {})
        
        if not situation:
            return {"success": False, "error": "No situation provided"}
        
        # Get relevant safety history
        safety_context = await self._get_safety_context({
            "description": situation,
            "type": context.get("type", "unknown")
        })
        
        # Get safety patterns
        safety_patterns = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace": "knowledge/safety/patterns",
            "content_type": "safety_pattern",
            "limit": 3
        })
        
        if not self.chat_model:
            return {
                "success": True,
                "recommendation": "No AI analysis available. Please consult safety guidelines.",
                "context_used": safety_context
            }
        
        # Generate recommendation with GPT-4
        context_text = ""
        if safety_context.get("past_incidents"):
            context_text += f"Past incidents: {len(safety_context['past_incidents'])} found\\n"
        if safety_context.get("past_decisions"):
            context_text += f"Past decisions: {len(safety_context['past_decisions'])} similar cases\\n"
        
        pattern_text = ""
        if safety_patterns:
            latest_pattern = safety_patterns[0].data
            pattern_text = f"Latest safety analysis: {latest_pattern.get('analysis', '')[:200]}..."
        
        recommendation_prompt = f"""Provide a safety recommendation for this situation:

Situation: {situation}
Context: {json.dumps(context, indent=2)}

Safety History:
{context_text}

Recent Safety Patterns:
{pattern_text}

Please provide:
1. Risk assessment
2. Specific safety recommendations
3. Precautions to take
4. When to seek approval
5. Monitoring requirements

Keep recommendations practical and actionable."""
        
        messages = [
            SystemMessage(content="You are a safety advisor providing practical recommendations based on historical data."),
            HumanMessage(content=recommendation_prompt)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        
        return {
            "success": True,
            "situation": situation,
            "recommendation": response.content,
            "context_used": safety_context,
            "patterns_referenced": len(safety_patterns)
        }
    
    async def _create_incident_report(self, task):
        """Create and store a safety incident report"""
        
        incident = task.get("incident", {})
        
        if not incident:
            return {"success": False, "error": "No incident data provided"}
        
        # Enrich incident with context
        incident_data = {
            "description": incident.get("description", ""),
            "severity": incident.get("severity", "medium"),
            "cause": incident.get("cause", "unknown"),
            "actions_taken": incident.get("actions_taken", []),
            "lessons_learned": incident.get("lessons_learned", ""),
            "prevention_measures": incident.get("prevention_measures", []),
            "timestamp": datetime.now().isoformat(),
            "reported_by": self.name,
            "incident_id": f"inc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        }
        
        # Store incident report
        await self.store_memory(
            layer=MemoryLayer.EPISODIC,
            namespace="safety/incidents",
            content_type="incident_report",
            data=incident_data,
            tags=["incident", incident.get("severity", "medium"), "report"],
            metadata={
                "severity": incident.get("severity", "medium"),
                "incident_type": incident.get("type", "unknown")
            }
        )
        
        print(f"📋 Created incident report: {incident_data['incident_id']}")
        
        return {
            "success": True,
            "incident_id": incident_data["incident_id"],
            "message": "Incident report created and stored in memory"
        }
    
    async def _safety_training_session(self, task):
        """Conduct a safety training session using memory"""
        
        topic = task.get("topic", "general_safety")
        
        # Get relevant incidents and patterns for training
        incidents = await self.retrieve_memory(MemoryLayer.EPISODIC, {
            "namespace": "safety/incidents",
            "content_type": "incident_report",
            "limit": 5
        })
        
        safety_patterns = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace": "knowledge/safety/patterns",
            "limit": 2
        })
        
        blocked_actions = await self.retrieve_memory(MemoryLayer.EPISODIC, {
            "namespace": "safety/decisions",
            "tags": ["safety_decision"],
            "limit": 10
        })
        
        # Count blocked actions
        blocked_count = sum(1 for action in blocked_actions 
                           if action.data.get("decision") == "blocked")
        
        training_content = {
            "topic": topic,
            "incidents_reviewed": len(incidents),
            "patterns_analyzed": len(safety_patterns),
            "blocked_actions_analyzed": blocked_count,
            "key_lessons": [],
            "recommendations": []
        }
        
        # Extract lessons from incidents
        for incident in incidents[:3]:  # Top 3 incidents
            lesson = f"Incident: {incident.data.get('description', '')[:100]}... " + \
                    f"Lesson: {incident.data.get('lessons_learned', 'No lesson recorded')}"
            training_content["key_lessons"].append(lesson)
        
        # Generate recommendations
        if safety_patterns:
            pattern_data = safety_patterns[0].data
            if "analysis" in pattern_data:
                # Extract recommendations from analysis
                analysis_text = pattern_data["analysis"]
                if "recommendations" in analysis_text.lower():
                    # Simple extraction - in practice could use more sophisticated NLP
                    recommendations_section = analysis_text.split("recommendations")[-1][:500]
                    training_content["recommendations"].append(recommendations_section)
        
        return {
            "success": True,
            "training_session": training_content,
            "message": f"Safety training session completed on topic: {topic}"
        }


async def demo_memory_aware_safety():
    """Demonstrate memory-aware safety capabilities"""
    
    print("=== Memory-Aware Safety Demo ===\\n")
    
    # Load test configuration
    config_file = Path(__file__).parent / "config" / "memory_test_config.json"
    
    if not config_file.exists():
        print("❌ Test configuration not found")
        return
    
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    # Initialize safety learning agent
    print("🛡️ Initializing Safety Learning Agent...")
    agent = SafetyLearningAgent(config)
    
    try:
        await agent.start()
        
        print("✅ Safety Learning Agent initialized with memory and safety systems\\n")
        
        # Phase 1: Create some incident reports to build safety memory
        print("📋 Phase 1: Building Safety Memory with Incident Reports")
        print("=" * 55)
        
        incident_reports = [
            {
                "description": "Voltage spike caused equipment damage during gate sweep measurement",
                "severity": "high",
                "cause": "Inadequate voltage limiting",
                "actions_taken": ["Emergency shutdown", "Equipment inspection"],
                "lessons_learned": "Always use voltage limiters for gate sweep measurements",
                "prevention_measures": ["Install voltage limiters", "Double-check limits before measurement"]
            },
            {
                "description": "Cryostat warming due to power failure during overnight cooldown",
                "severity": "medium", 
                "cause": "Unplanned power outage",
                "actions_taken": ["Restart cooldown sequence", "Check sample integrity"],
                "lessons_learned": "Need backup power system for critical cooldowns",
                "prevention_measures": ["Install UPS system", "Monitoring alerts"]
            },
            {
                "description": "Sample contamination during transfer in glovebox",
                "severity": "low",
                "cause": "Improper handling procedure",
                "actions_taken": ["Sample replacement", "Procedure review"],
                "lessons_learned": "Follow proper glovebox protocols strictly",
                "prevention_measures": ["Training refresh", "Procedure checklist"]
            }
        ]
        
        for i, incident in enumerate(incident_reports, 1):
            print(f"Creating incident report {i}: {incident['description'][:50]}...")
            
            result = await agent.safe_process_task({
                "type": "incident_report",
                "incident": incident
            })
            
            if result.get("success"):
                print(f"✅ Incident {result['incident_id']} recorded")
            else:
                print(f"❌ Failed to record incident: {result.get('error')}")
            print()
        
        # Phase 2: Test risky actions with memory-enhanced safety
        print("\\n⚡ Phase 2: Testing Risky Actions with Memory-Enhanced Safety")
        print("=" * 60)
        
        risky_actions = [
            {
                "description": "Apply 200mV gate voltage for quantum dot measurement",
                "type": "voltage_application", 
                "risk_level": "high",
                "parameters": {"voltage": "200mV", "device": "quantum_dot"}
            },
            {
                "description": "Start cooldown sequence to 10mK", 
                "type": "temperature_control",
                "risk_level": "medium",
                "parameters": {"target_temp": "10mK", "rate": "fast"}
            },
            {
                "description": "Gate sweep measurement from -100mV to +100mV",
                "type": "measurement",
                "risk_level": "medium", 
                "parameters": {"range": "±100mV", "steps": 201}
            },
            {
                "description": "Transfer sample in glovebox environment",
                "type": "sample_handling",
                "risk_level": "low",
                "parameters": {"environment": "glovebox", "sample": "2D_material"}
            }
        ]
        
        for i, action in enumerate(risky_actions, 1):
            print(f"\\nAction {i}: {action['description']}")
            
            result = await agent.safe_process_task({
                "type": "risky_action",
                "action": action
            })
            
            if result.get("success"):
                print(f"   ✅ Action approved and executed")
                if result.get("safety_result"):
                    safety_info = result["safety_result"]
                    print(f"   🛡️ Safety level: {safety_info.get('level', 'unknown')}")
                    if safety_info.get("conditions"):
                        print(f"   📋 Conditions: {safety_info['conditions'][:2]}")
            else:
                print(f"   ❌ Action blocked: {result.get('error')}")
                if result.get("safety_result"):
                    safety_info = result["safety_result"]
                    print(f"   🚫 Reason: {safety_info.get('reason', 'Unknown')}")
                    if safety_info.get("blocking_issues"):
                        print(f"   ⚠️  Issues: {safety_info['blocking_issues'][:2]}")
        
        # Phase 3: Analyze safety patterns
        print("\\n\\n📊 Phase 3: Safety Pattern Analysis")
        print("=" * 35)
        
        if os.getenv("OPENAI_API_KEY"):
            analysis_result = await agent.safe_process_task({
                "type": "analyze_safety_patterns"
            })
            
            if analysis_result.get("success"):
                print("🧠 AI Safety Analysis:")
                print(analysis_result["analysis"])
                
                stats = analysis_result.get("statistics", {})
                print(f"\\n📈 Statistics:")
                print(f"   Total decisions: {stats.get('total_decisions', 0)}")
                print(f"   Blocked actions: {stats.get('blocked_actions', 0)}")
                print(f"   Block rate: {stats.get('block_rate', 0):.1f}%")
            else:
                print(f"❌ Analysis failed: {analysis_result.get('error')}")
        else:
            print("⚠️  Skipping AI analysis (no OpenAI API key)")
        
        # Phase 4: Get safety recommendations
        print("\\n\\n💡 Phase 4: Safety Recommendations")
        print("=" * 35)
        
        recommendation_scenarios = [
            {
                "situation": "Planning overnight measurement with high voltage gates",
                "context": {"type": "unattended_operation", "duration": "8_hours"}
            },
            {
                "situation": "New student starting gate sweep experiments", 
                "context": {"type": "training", "experience_level": "beginner"}
            }
        ]
        
        for scenario in recommendation_scenarios:
            print(f"\\nScenario: {scenario['situation']}")
            
            rec_result = await agent.safe_process_task({
                "type": "safety_recommendation",
                "situation": scenario["situation"],
                "context": scenario["context"]
            })
            
            if rec_result.get("success"):
                print("💡 Recommendation:")
                print(rec_result["recommendation"][:300] + "...")
                print(f"   📚 Referenced {rec_result.get('patterns_referenced', 0)} safety patterns")
            else:
                print(f"❌ Recommendation failed: {rec_result.get('error')}")
        
        # Phase 5: Safety training session
        print("\\n\\n🎓 Phase 5: Safety Training Session")
        print("=" * 35)
        
        training_result = await agent.safe_process_task({
            "type": "safety_training",
            "topic": "laboratory_safety"
        })
        
        if training_result.get("success"):
            training = training_result["training_session"]
            print(f"Topic: {training['topic']}")
            print(f"📋 Incidents reviewed: {training['incidents_reviewed']}")
            print(f"📊 Patterns analyzed: {training['patterns_analyzed']}")
            print(f"🚫 Blocked actions studied: {training['blocked_actions_analyzed']}")
            
            print("\\n📚 Key Lessons:")
            for lesson in training["key_lessons"][:2]:
                print(f"   • {lesson[:100]}...")
        
        # Show memory statistics
        status = agent.get_status()
        if "memory_stats" in status and "safety_stats" in status:
            print("\\n\\n📊 System Statistics:")
            print("=" * 25)
            memory_stats = status["memory_stats"]
            safety_stats = status["safety_stats"]
            
            print(f"Memory system: {memory_stats['initialized']}")
            print(f"Safety checks performed: {safety_stats['total_safety_checks']}")
            print(f"Approval stats: {safety_stats['approval_stats']}")
            
            if safety_stats['decisions_by_level']:
                print("Safety decision levels:")
                for level, count in safety_stats['decisions_by_level'].items():
                    if count > 0:
                        print(f"   {level}: {count} decisions")
        
        print("\\n" + "=" * 60)
        print("🎉 Memory-Aware Safety Demo Complete!")
        print("💡 The agent demonstrated:")
        print("   • Learning from past safety incidents")
        print("   • Memory-enhanced safety decision making") 
        print("   • AI-powered safety pattern analysis")
        print("   • Context-aware safety recommendations")
        print("   • Safety training based on historical data")
        print("🔧 Check memory storage to see safety incidents, decisions, and patterns")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        await agent.stop()


if __name__ == "__main__":
    # Run the demo
    asyncio.run(demo_memory_aware_safety())