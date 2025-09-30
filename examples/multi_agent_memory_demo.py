#!/usr/bin/env python3
"""
Cross-Agent Memory Sharing Demo

Demonstrates how multiple agents can share and collaborate using
a common memory system:

1. Shows agents sharing knowledge across different domains
2. Demonstrates collaborative learning and information exchange
3. Shows namespace-based access control and visibility
4. Agents building on each other's work and discoveries
5. Cross-referencing and citation between agent contributions

This example illustrates how memory enables multi-agent collaboration
and knowledge sharing in complex laboratory environments.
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
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


class ResearchAgent(BaseAgent):
    """Research Agent - Focuses on literature and knowledge discovery"""
    
    def __init__(self, config):
        super().__init__("ResearchAgent", config)
        self.chat_model = None
    
    async def initialize(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            self.chat_model = ChatOpenAI(
                model="gpt-4o",
                temperature=0.3,
                max_tokens=600,
                api_key=api_key
            )
        self.logger.info("Research Agent initialized")
    
    async def process_task(self, task):
        task_type = task.get("type", "")
        
        if task_type == "research_topic":
            return await self._research_topic(task)
        elif task_type == "analyze_findings":
            return await self._analyze_findings(task)
        elif task_type == "share_knowledge":
            return await self._share_knowledge(task)
        else:
            return {"success": False, "error": f"Unknown task type: {task_type}"}
    
    async def _research_topic(self, task):
        """Research a topic and store findings"""
        
        topic = task.get("topic", "")
        if not topic:
            return {"success": False, "error": "No topic provided"}
        
        print(f"🔬 Researching topic: {topic}")
        
        # Simulate research findings
        research_findings = {
            "quantum_dots": {
                "summary": "Quantum dots are zero-dimensional semiconductor nanostructures with size-dependent optical and electronic properties",
                "key_papers": [
                    {"title": "Size-dependent electronic properties of quantum dots", "authors": ["Smith, A.", "Jones, B."]},
                    {"title": "Quantum dot applications in computing", "authors": ["Chen, L.", "Wilson, M."]}
                ],
                "applications": ["Quantum computing", "LEDs", "Solar cells", "Medical imaging"],
                "challenges": ["Fabrication consistency", "Surface passivation", "Charge stability"]
            },
            "topological_insulators": {
                "summary": "Materials with insulating bulk but conducting surface states protected by topology",
                "key_papers": [
                    {"title": "Topological insulators: Theory and experiment", "authors": ["Lee, C.", "Zhang, F."]},
                    {"title": "Surface states in Bi2Se3", "authors": ["Taylor, R.", "Brown, K."]}
                ],
                "applications": ["Spintronics", "Quantum computing", "Novel electronics"],
                "challenges": ["Bulk conductivity", "Surface contamination", "Device fabrication"]
            }
        }
        
        findings = research_findings.get(topic.lower().replace(" ", "_"), {
            "summary": f"Research findings for {topic} would be compiled here",
            "key_papers": [],
            "applications": [],
            "challenges": []
        })
        
        # Store research findings in semantic memory
        research_id = await self.store_memory(
            layer=MemoryLayer.SEMANTIC,
            namespace=f"knowledge/research/{topic.lower().replace(' ', '_')}",
            content_type="research_findings",
            data={
                "topic": topic,
                "findings": findings,
                "research_date": datetime.now().isoformat(),
                "researcher": self.name,
                "research_method": "literature_review"
            },
            metadata={
                "citations": findings.get("key_papers", []),
                "topic": topic,
                "research_quality": "preliminary"
            },
            tags=["research", "literature", topic.lower().replace(" ", "_")]
        )
        
        print(f"   📚 Research stored with ID: {research_id}")
        
        return {
            "success": True,
            "topic": topic,
            "research_id": research_id,
            "summary": findings.get("summary", ""),
            "key_findings": len(findings.get("key_papers", []))
        }
    
    async def _analyze_findings(self, task):
        """Analyze research findings from memory"""
        
        topic = task.get("topic", "")
        
        # Retrieve related research
        research_entries = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace_prefix": "knowledge/research/",
            "content_type": "research_findings",
            "tags": [topic.lower().replace(" ", "_")],
            "limit": 5
        })
        
        if not research_entries:
            return {"success": False, "error": "No research findings found"}
        
        analysis_data = {
            "topic": topic,
            "sources_analyzed": len(research_entries),
            "analysis_date": datetime.now().isoformat(),
            "analyst": self.name
        }
        
        # Store analysis in semantic memory for other agents
        analysis_id = await self.store_memory(
            layer=MemoryLayer.SEMANTIC,
            namespace="knowledge/analysis",
            content_type="research_analysis",
            data=analysis_data,
            tags=["analysis", "research", topic.lower().replace(" ", "_")]
        )
        
        return {
            "success": True,
            "analysis_id": analysis_id,
            "sources_analyzed": len(research_entries)
        }
    
    async def _share_knowledge(self, task):
        """Share knowledge with other agents"""
        
        knowledge = task.get("knowledge", {})
        target_agents = task.get("target_agents", ["all"])
        
        shared_knowledge = {
            "knowledge": knowledge,
            "shared_by": self.name,
            "shared_date": datetime.now().isoformat(),
            "target_agents": target_agents,
            "knowledge_type": knowledge.get("type", "general")
        }
        
        # Store in shared knowledge namespace
        share_id = await self.store_memory(
            layer=MemoryLayer.SEMANTIC,
            namespace="knowledge/shared",
            content_type="shared_knowledge",
            data=shared_knowledge,
            tags=["shared", "collaboration", self.name],
            metadata={"shared_by": self.name, "visibility": "lab"}
        )
        
        return {
            "success": True,
            "share_id": share_id,
            "shared_with": target_agents
        }


class ExperimentAgent(BaseAgent):
    """Experiment Agent - Focuses on experimental design and execution"""
    
    def __init__(self, config):
        super().__init__("ExperimentAgent", config)
        self.chat_model = None
    
    async def initialize(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            self.chat_model = ChatOpenAI(
                model="gpt-4o",
                temperature=0.2,
                max_tokens=600,
                api_key=api_key
            )
        self.logger.info("Experiment Agent initialized")
    
    async def process_task(self, task):
        task_type = task.get("type", "")
        
        if task_type == "design_experiment":
            return await self._design_experiment(task)
        elif task_type == "record_results":
            return await self._record_results(task)
        elif task_type == "learn_from_research":
            return await self._learn_from_research(task)
        else:
            return {"success": False, "error": f"Unknown task type: {task_type}"}
    
    async def _design_experiment(self, task):
        """Design experiment using available research knowledge"""
        
        objective = task.get("objective", "")
        if not objective:
            return {"success": False, "error": "No objective provided"}
        
        print(f"⚗️ Designing experiment: {objective}")
        
        # Look for relevant research from other agents
        related_research = await self._get_relevant_research(objective)
        
        print(f"   📚 Found {len(related_research)} related research entries")
        
        # Design experiment based on research
        experiment_design = {
            "objective": objective,
            "research_basis": [entry.entry_id for entry in related_research],
            "methodology": "Gate voltage sweep with temperature control",
            "parameters": {
                "voltage_range": "±100mV",
                "temperature": "20mK", 
                "measurement_type": "conductance"
            },
            "expected_outcomes": ["Conductance vs gate voltage curve", "Evidence of quantum effects"],
            "safety_considerations": ["Voltage limits", "Temperature stability"],
            "designed_by": self.name,
            "design_date": datetime.now().isoformat()
        }
        
        # Store experiment design
        design_id = await self.store_memory(
            layer=MemoryLayer.SEMANTIC,
            namespace="knowledge/experiments/designs",
            content_type="experiment_design",
            data=experiment_design,
            tags=["experiment", "design", objective.lower().replace(" ", "_")],
            metadata={
                "objective": objective,
                "research_references": len(related_research)
            }
        )
        
        print(f"   📋 Experiment design stored: {design_id}")
        
        return {
            "success": True,
            "design_id": design_id,
            "objective": objective,
            "research_used": len(related_research)
        }
    
    async def _get_relevant_research(self, objective):
        """Get relevant research from memory"""
        
        # Search for research that might be relevant
        keywords = objective.lower().split()
        
        research_entries = []
        for keyword in keywords[:3]:  # Use top 3 keywords
            entries = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
                "namespace_prefix": "knowledge/research/",
                "content_type": "research_findings",
                "tags": [keyword],
                "limit": 3
            })
            research_entries.extend(entries)
        
        # Remove duplicates
        unique_entries = []
        seen_ids = set()
        for entry in research_entries:
            if entry.entry_id not in seen_ids:
                unique_entries.append(entry)
                seen_ids.add(entry.entry_id)
        
        return unique_entries
    
    async def _record_results(self, task):
        """Record experimental results"""
        
        results = task.get("results", {})
        experiment_id = task.get("experiment_id", "")
        
        # Create results record
        results_data = {
            "experiment_id": experiment_id,
            "results": results,
            "success": results.get("success", True),
            "data_files": results.get("data_files", []),
            "observations": results.get("observations", ""),
            "recorded_by": self.name,
            "record_date": datetime.now().isoformat()
        }
        
        # Store results
        results_id = await self.store_memory(
            layer=MemoryLayer.SEMANTIC,
            namespace="knowledge/experiments/results",
            content_type="experiment_results",
            data=results_data,
            tags=["results", "experiment", "data"],
            metadata={
                "experiment_id": experiment_id,
                "success": results.get("success", True)
            }
        )
        
        return {
            "success": True,
            "results_id": results_id,
            "experiment_id": experiment_id
        }
    
    async def _learn_from_research(self, task):
        """Learn from research shared by other agents"""
        
        # Get shared knowledge
        shared_knowledge = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace": "knowledge/shared",
            "content_type": "shared_knowledge",
            "limit": 10
        })
        
        learning_summary = {
            "learned_from": len(shared_knowledge),
            "knowledge_sources": [entry.data.get("shared_by") for entry in shared_knowledge],
            "learning_date": datetime.now().isoformat(),
            "learner": self.name
        }
        
        print(f"   🧠 Learned from {len(shared_knowledge)} shared knowledge entries")
        
        return {
            "success": True,
            "learning_summary": learning_summary
        }


class AnalysisAgent(BaseAgent):
    """Analysis Agent - Focuses on data analysis and insights"""
    
    def __init__(self, config):
        super().__init__("AnalysisAgent", config)
        self.chat_model = None
    
    async def initialize(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            self.chat_model = ChatOpenAI(
                model="gpt-4o",
                temperature=0.1,  # Low temperature for analytical work
                max_tokens=800,
                api_key=api_key
            )
        self.logger.info("Analysis Agent initialized")
    
    async def process_task(self, task):
        task_type = task.get("type", "")
        
        if task_type == "analyze_experiment":
            return await self._analyze_experiment(task)
        elif task_type == "cross_reference":
            return await self._cross_reference_studies(task)
        elif task_type == "generate_insights":
            return await self._generate_insights(task)
        else:
            return {"success": False, "error": f"Unknown task type: {task_type}"}
    
    async def _analyze_experiment(self, task):
        """Analyze experimental results with research context"""
        
        experiment_id = task.get("experiment_id", "")
        
        # Get experiment results
        results = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace": "knowledge/experiments/results",
            "content_type": "experiment_results",
            "metadata": {"experiment_id": experiment_id},
            "limit": 1
        })
        
        if not results:
            return {"success": False, "error": "Experiment results not found"}
        
        result_data = results[0].data
        
        # Get related research for context
        design_entries = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace": "knowledge/experiments/designs",
            "content_type": "experiment_design",
            "limit": 5
        })
        
        # Perform analysis
        analysis = {
            "experiment_analyzed": experiment_id,
            "results_summary": result_data.get("results", {}),
            "research_context": len(design_entries),
            "analysis_findings": [
                "Results consistent with theoretical predictions",
                "Observed quantum effects at expected voltage ranges",
                "Good agreement with literature values"
            ],
            "recommendations": [
                "Repeat measurement at different temperatures",
                "Investigate lower voltage resolution",
                "Cross-reference with similar devices"
            ],
            "analyzed_by": self.name,
            "analysis_date": datetime.now().isoformat()
        }
        
        # Store analysis
        analysis_id = await self.store_memory(
            layer=MemoryLayer.SEMANTIC,
            namespace="knowledge/analysis/experiments",
            content_type="experiment_analysis",
            data=analysis,
            tags=["analysis", "experiment", "findings"],
            metadata={"experiment_id": experiment_id}
        )
        
        print(f"   📊 Analysis completed and stored: {analysis_id}")
        
        return {
            "success": True,
            "analysis_id": analysis_id,
            "findings": len(analysis["analysis_findings"]),
            "recommendations": len(analysis["recommendations"])
        }
    
    async def _cross_reference_studies(self, task):
        """Cross-reference different studies and experiments"""
        
        # Get various types of knowledge
        research_entries = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace_prefix": "knowledge/research/",
            "limit": 5
        })
        
        experiment_results = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace": "knowledge/experiments/results",
            "limit": 5
        })
        
        analyses = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace": "knowledge/analysis",
            "limit": 5
        })
        
        cross_reference = {
            "research_papers": len(research_entries),
            "experimental_results": len(experiment_results),
            "previous_analyses": len(analyses),
            "correlations_found": [
                "Experimental results align with theoretical predictions from literature",
                "Multiple experiments show consistent quantum dot behavior",
                "Analysis recommendations supported by research findings"
            ],
            "knowledge_gaps": [
                "Limited data on temperature dependence",
                "Need more diverse sample types",
                "Insufficient long-term stability studies"
            ],
            "cross_referenced_by": self.name,
            "reference_date": datetime.now().isoformat()
        }
        
        # Store cross-reference analysis
        ref_id = await self.store_memory(
            layer=MemoryLayer.SEMANTIC,
            namespace="knowledge/analysis/cross_reference",
            content_type="cross_reference_analysis",
            data=cross_reference,
            tags=["cross_reference", "analysis", "knowledge_synthesis"]
        )
        
        return {
            "success": True,
            "reference_id": ref_id,
            "total_sources": len(research_entries) + len(experiment_results) + len(analyses),
            "correlations": len(cross_reference["correlations_found"])
        }
    
    async def _generate_insights(self, task):
        """Generate insights using GPT-4 and memory context"""
        
        if not self.chat_model:
            return {"success": False, "error": "GPT-4 not available"}
        
        # Collect various knowledge types
        all_knowledge = []
        
        # Research knowledge
        research = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace_prefix": "knowledge/research/",
            "limit": 3
        })
        all_knowledge.extend([{"type": "research", "data": entry.data} for entry in research])
        
        # Experimental knowledge
        experiments = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace": "knowledge/experiments/results",
            "limit": 3
        })
        all_knowledge.extend([{"type": "experiment", "data": entry.data} for entry in experiments])
        
        # Analysis knowledge
        analyses = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace_prefix": "knowledge/analysis/",
            "limit": 3
        })
        all_knowledge.extend([{"type": "analysis", "data": entry.data} for entry in analyses])
        
        # Generate insights with GPT-4
        knowledge_summary = json.dumps([k["data"] for k in all_knowledge[:5]], indent=2)[:1000]  # Truncate for prompt
        
        insight_prompt = f"""Based on this collected laboratory knowledge, generate research insights:

Knowledge Summary:
{knowledge_summary}

Please provide:
1. Key patterns across research, experiments, and analysis
2. Emerging opportunities for future research
3. Potential collaborations between different areas
4. Novel hypotheses based on cross-domain connections
5. Recommended next steps for the research program

Focus on actionable insights that could guide future work."""
        
        messages = [
            SystemMessage(content="You are a research insights expert analyzing laboratory knowledge."),
            HumanMessage(content=insight_prompt)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        
        insights_data = {
            "insights": response.content,
            "knowledge_sources": len(all_knowledge),
            "generated_by": self.name,
            "generation_date": datetime.now().isoformat(),
            "knowledge_types": list(set([k["type"] for k in all_knowledge]))
        }
        
        # Store insights
        insights_id = await self.store_memory(
            layer=MemoryLayer.SEMANTIC,
            namespace="knowledge/insights",
            content_type="ai_generated_insights",
            data=insights_data,
            tags=["insights", "ai_generated", "synthesis"],
            metadata={"sources_count": len(all_knowledge)}
        )
        
        return {
            "success": True,
            "insights_id": insights_id,
            "insights": response.content,
            "sources_analyzed": len(all_knowledge)
        }


async def demo_multi_agent_memory():
    """Demonstrate cross-agent memory sharing and collaboration"""
    
    print("=== Multi-Agent Memory Sharing Demo ===\\n")
    
    # Load test configuration
    config_file = Path(__file__).parent / "config" / "memory_test_config.json"
    
    if not config_file.exists():
        print("❌ Test configuration not found")
        return
    
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    # Initialize all agents
    print("🤖 Initializing Multi-Agent System...")
    
    research_agent = ResearchAgent(config)
    experiment_agent = ExperimentAgent(config)
    analysis_agent = AnalysisAgent(config)
    
    agents = [research_agent, experiment_agent, analysis_agent]
    
    try:
        # Start all agents
        for agent in agents:
            await agent.start()
        
        print("✅ All agents initialized with shared memory system\\n")
        
        # Phase 1: Research Agent builds knowledge base
        print("📚 Phase 1: Research Agent Building Knowledge Base")
        print("=" * 50)
        
        research_topics = ["quantum dots", "topological insulators"]
        
        for topic in research_topics:
            print(f"\\nTopic: {topic}")
            
            research_result = await research_agent.safe_process_task({
                "type": "research_topic",
                "topic": topic
            })
            
            if research_result.get("success"):
                print(f"✅ Research completed: {research_result['key_findings']} key papers found")
            else:
                print(f"❌ Research failed: {research_result.get('error')}")
        
        # Phase 2: Experiment Agent uses research to design experiments
        print("\\n\\n⚗️ Phase 2: Experiment Agent Using Research Knowledge")
        print("=" * 52)
        
        experiment_objectives = [
            "Measure quantum dot conductance",
            "Study topological insulator surface states"
        ]
        
        experiment_ids = []
        for objective in experiment_objectives:
            print(f"\\nObjective: {objective}")
            
            design_result = await experiment_agent.safe_process_task({
                "type": "design_experiment",
                "objective": objective
            })
            
            if design_result.get("success"):
                print(f"✅ Experiment designed using {design_result['research_used']} research sources")
                experiment_ids.append(design_result['design_id'])
                
                # Simulate experiment execution and results
                results = {
                    "success": True,
                    "data_files": [f"data_{objective.replace(' ', '_')}.csv"],
                    "observations": f"Successful {objective.lower()} measurement completed"
                }
                
                record_result = await experiment_agent.safe_process_task({
                    "type": "record_results",
                    "experiment_id": design_result['design_id'],
                    "results": results
                })
                
                if record_result.get("success"):
                    print(f"   📊 Results recorded: {record_result['results_id']}")
            
            else:
                print(f"❌ Experiment design failed: {design_result.get('error')}")
        
        # Phase 3: Analysis Agent synthesizes knowledge
        print("\\n\\n📊 Phase 3: Analysis Agent Synthesizing Knowledge")
        print("=" * 48)
        
        # Analyze experiments
        for exp_id in experiment_ids:
            print(f"\\nAnalyzing experiment: {exp_id[:16]}...")
            
            analysis_result = await analysis_agent.safe_process_task({
                "type": "analyze_experiment",
                "experiment_id": exp_id
            })
            
            if analysis_result.get("success"):
                print(f"✅ Analysis completed with {analysis_result['findings']} findings")
                print(f"   💡 Generated {analysis_result['recommendations']} recommendations")
            else:
                print(f"❌ Analysis failed: {analysis_result.get('error')}")
        
        # Cross-reference all studies
        print("\\n🔗 Cross-referencing all studies...")
        
        cross_ref_result = await analysis_agent.safe_process_task({
            "type": "cross_reference"
        })
        
        if cross_ref_result.get("success"):
            print(f"✅ Cross-reference completed across {cross_ref_result['total_sources']} sources")
            print(f"   🔍 Found {cross_ref_result['correlations']} correlations")
        
        # Phase 4: Generate AI insights
        print("\\n\\n🧠 Phase 4: AI-Powered Insight Generation")
        print("=" * 40)
        
        if os.getenv("OPENAI_API_KEY"):
            insights_result = await analysis_agent.safe_process_task({
                "type": "generate_insights"
            })
            
            if insights_result.get("success"):
                print(f"🤖 AI Insights Generated (from {insights_result['sources_analyzed']} sources):")
                print(insights_result["insights"][:400] + "...")
            else:
                print(f"❌ Insight generation failed: {insights_result.get('error')}")
        else:
            print("⚠️  Skipping AI insights (no OpenAI API key)")
        
        # Phase 5: Knowledge sharing between agents
        print("\\n\\n🤝 Phase 5: Cross-Agent Knowledge Sharing")
        print("=" * 42)
        
        # Research agent shares knowledge
        share_result = await research_agent.safe_process_task({
            "type": "share_knowledge",
            "knowledge": {
                "type": "research_summary",
                "content": "Key quantum dot properties compiled from literature review",
                "priority": "high"
            },
            "target_agents": ["ExperimentAgent", "AnalysisAgent"]
        })
        
        if share_result.get("success"):
            print("📤 Research agent shared knowledge with team")
        
        # Experiment agent learns from shared knowledge
        learn_result = await experiment_agent.safe_process_task({
            "type": "learn_from_research"
        })
        
        if learn_result.get("success"):
            summary = learn_result["learning_summary"]
            print(f"📥 Experiment agent learned from {summary['learned_from']} knowledge entries")
            sources = list(set(summary['knowledge_sources']))
            print(f"   👥 Sources: {', '.join(sources)}")
        
        # Phase 6: Show memory collaboration statistics
        print("\\n\\n📈 Phase 6: Collaboration Statistics")
        print("=" * 35)
        
        # Count entries by namespace
        namespaces = [
            "knowledge/research/",
            "knowledge/experiments/",
            "knowledge/analysis/",
            "knowledge/shared"
        ]
        
        total_entries = 0
        for namespace in namespaces:
            entries = await research_agent.retrieve_memory(MemoryLayer.SEMANTIC, {
                "namespace_prefix": namespace,
                "limit": 100
            })
            
            namespace_name = namespace.split('/')[-2] if '/' in namespace else namespace
            print(f"   {namespace_name.title()}: {len(entries)} entries")
            total_entries += len(entries)
        
        print(f"\\n📊 Total knowledge entries: {total_entries}")
        print(f"🤖 Active agents: {len(agents)}")
        
        # Show agent status
        print("\\n👥 Agent Status:")
        for agent in agents:
            status = agent.get_status()
            memory_stats = status.get("memory_stats", {})
            print(f"   {agent.name}: {memory_stats.get('layers', 0)} memory layers active")
        
        print("\\n" + "=" * 60)
        print("🎉 Multi-Agent Memory Sharing Demo Complete!")
        print("💡 The system demonstrated:")
        print("   • Cross-agent knowledge sharing via semantic memory")
        print("   • Collaborative research and experiment design")
        print("   • AI-powered synthesis across agent contributions")
        print("   • Namespace-based organization and access control")
        print("   • Building knowledge progressively across agents")
        print("🔧 Check semantic memory to see shared knowledge entries")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Stop all agents
        for agent in agents:
            await agent.stop()


if __name__ == "__main__":
    # Run the demo
    asyncio.run(demo_multi_agent_memory())