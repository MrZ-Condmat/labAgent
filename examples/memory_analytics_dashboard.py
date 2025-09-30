#!/usr/bin/env python3
"""
Memory Analytics Dashboard

Provides comprehensive analytics and visualization of memory system operations.
Demonstrates advanced memory introspection capabilities including:

1. Memory utilization across all 4 layers
2. Performance metrics and trends
3. Content analysis and insights
4. Memory efficiency recommendations
5. Real-time monitoring capabilities

This dashboard serves both as a monitoring tool and as an example of
how to build analytics on top of the memory system.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from collections import defaultdict, Counter
import hashlib

# Add parent directory to Python path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from lab_agent.memory import MemoryManager, MemoryEntry, MemoryLayer
from lab_agent.agents.base_agent import BaseAgent


class MemoryAnalytics:
    """
    Comprehensive memory analytics system
    
    Provides detailed insights into memory usage patterns,
    performance metrics, and system health.
    """
    
    def __init__(self, memory_manager: MemoryManager):
        self.memory_manager = memory_manager
        self.analytics_cache = {}
        self.last_analysis = None
    
    async def analyze_all_layers(self) -> Dict[str, Any]:
        """Comprehensive analysis across all memory layers"""
        
        analysis = {
            "timestamp": datetime.now().isoformat(),
            "layer_analysis": {},
            "cross_layer_insights": {},
            "performance_metrics": {},
            "recommendations": []
        }
        
        # Analyze each layer
        for layer in MemoryLayer:
            layer_data = await self._analyze_layer(layer)
            analysis["layer_analysis"][layer.value] = layer_data
        
        # Cross-layer insights
        analysis["cross_layer_insights"] = await self._analyze_cross_layer_patterns(
            analysis["layer_analysis"]
        )
        
        # Performance metrics
        analysis["performance_metrics"] = await self._calculate_performance_metrics()
        
        # Generate recommendations
        analysis["recommendations"] = self._generate_recommendations(analysis)
        
        self.last_analysis = analysis
        return analysis
    
    async def _analyze_layer(self, layer: MemoryLayer) -> Dict[str, Any]:
        """Analyze a specific memory layer"""
        
        # Get all entries for this layer
        all_entries_query = {"limit": 10000}  # Large limit to get all entries
        entries = await self.memory_manager.retrieve(layer, all_entries_query)
        
        if not entries:
            return {
                "total_entries": 0,
                "total_size_bytes": 0,
                "namespaces": {},
                "content_types": {},
                "age_distribution": {},
                "tag_analysis": {},
                "health_score": 100
            }
        
        # Basic stats
        total_entries = len(entries)
        total_size = sum(self._estimate_entry_size(entry) for entry in entries)
        
        # Namespace analysis
        namespaces = defaultdict(int)
        for entry in entries:
            namespace = entry.namespace
            namespaces[namespace] += 1
        
        # Content type analysis
        content_types = defaultdict(int)
        for entry in entries:
            content_types[entry.content_type] += 1
        
        # Age distribution
        age_distribution = self._analyze_age_distribution(entries)
        
        # Tag analysis
        tag_analysis = self._analyze_tags(entries)
        
        # Health score
        health_score = self._calculate_layer_health(layer, entries)
        
        return {
            "total_entries": total_entries,
            "total_size_bytes": total_size,
            "namespaces": dict(namespaces),
            "content_types": dict(content_types),
            "age_distribution": age_distribution,
            "tag_analysis": tag_analysis,
            "health_score": health_score,
            "sample_entries": [
                {
                    "entry_id": entry.entry_id,
                    "namespace": entry.namespace,
                    "content_type": entry.content_type,
                    "created_at": entry.created_at.isoformat(),
                    "tags": entry.tags
                }
                for entry in entries[:5]  # First 5 as samples
            ]
        }
    
    def _estimate_entry_size(self, entry: MemoryEntry) -> int:
        """Estimate memory size of an entry"""
        # Rough estimation based on JSON serialization
        try:
            serialized = json.dumps({
                "entry_id": entry.entry_id,
                "data": entry.data,
                "metadata": entry.metadata,
                "tags": entry.tags,
                "namespace": entry.namespace,
                "content_type": entry.content_type
            })
            return len(serialized.encode('utf-8'))
        except Exception:
            return 1000  # Fallback estimate
    
    def _analyze_age_distribution(self, entries: List[MemoryEntry]) -> Dict[str, int]:
        """Analyze age distribution of entries"""
        now = datetime.now()
        age_buckets = {
            "last_hour": 0,
            "last_day": 0,
            "last_week": 0,
            "last_month": 0,
            "older": 0
        }
        
        for entry in entries:
            age = now - entry.created_at
            
            if age <= timedelta(hours=1):
                age_buckets["last_hour"] += 1
            elif age <= timedelta(days=1):
                age_buckets["last_day"] += 1
            elif age <= timedelta(weeks=1):
                age_buckets["last_week"] += 1
            elif age <= timedelta(days=30):
                age_buckets["last_month"] += 1
            else:
                age_buckets["older"] += 1
        
        return age_buckets
    
    def _analyze_tags(self, entries: List[MemoryEntry]) -> Dict[str, Any]:
        """Analyze tag usage patterns"""
        all_tags = []
        for entry in entries:
            all_tags.extend(entry.tags)
        
        tag_counts = Counter(all_tags)
        
        return {
            "total_unique_tags": len(tag_counts),
            "most_common_tags": tag_counts.most_common(10),
            "tag_distribution": dict(tag_counts)
        }
    
    def _calculate_layer_health(self, layer: MemoryLayer, entries: List[MemoryEntry]) -> float:
        """Calculate health score for a memory layer"""
        if not entries:
            return 100.0
        
        health_score = 100.0
        
        # Check for expired entries (if layer supports TTL)
        if layer in [MemoryLayer.EPISODIC]:
            expired_count = 0
            for entry in entries:
                if entry.ttl and datetime.now() > entry.ttl:
                    expired_count += 1
            
            if expired_count > 0:
                expiry_penalty = min(30, (expired_count / len(entries)) * 100)
                health_score -= expiry_penalty
        
        # Check for namespace organization
        namespaces = set(entry.namespace for entry in entries)
        if len(namespaces) == 1 and len(entries) > 50:
            # Poor namespace organization
            health_score -= 10
        
        # Check for content diversity
        content_types = set(entry.content_type for entry in entries)
        if len(content_types) == 1 and len(entries) > 100:
            # Poor content type diversity might indicate redundancy
            health_score -= 5
        
        return max(0.0, health_score)
    
    async def _analyze_cross_layer_patterns(self, layer_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze patterns across memory layers"""
        
        cross_layer = {
            "total_system_entries": 0,
            "total_system_size_bytes": 0,
            "layer_distribution": {},
            "namespace_overlap": {},
            "content_migration_patterns": {},
            "system_health_score": 0
        }
        
        # Aggregate stats
        for layer_name, data in layer_analysis.items():
            cross_layer["total_system_entries"] += data["total_entries"]
            cross_layer["total_system_size_bytes"] += data["total_size_bytes"]
            cross_layer["layer_distribution"][layer_name] = {
                "entries": data["total_entries"],
                "size_bytes": data["total_size_bytes"]
            }
        
        # Find namespace overlaps
        all_namespaces = {}
        for layer_name, data in layer_analysis.items():
            for namespace in data["namespaces"]:
                if namespace not in all_namespaces:
                    all_namespaces[namespace] = []
                all_namespaces[namespace].append(layer_name)
        
        # Identify cross-layer namespaces
        cross_layer["namespace_overlap"] = {
            namespace: layers for namespace, layers in all_namespaces.items()
            if len(layers) > 1
        }
        
        # Calculate overall system health
        layer_healths = [data["health_score"] for data in layer_analysis.values()]
        cross_layer["system_health_score"] = sum(layer_healths) / len(layer_healths) if layer_healths else 100
        
        return cross_layer
    
    async def _calculate_performance_metrics(self) -> Dict[str, Any]:
        """Calculate system performance metrics"""
        
        # For demonstration, we'll simulate performance metrics
        # In a real system, these would be collected from actual operations
        
        return {
            "average_store_latency_ms": 15.2,
            "average_retrieve_latency_ms": 8.7,
            "cache_hit_rate": 0.73,
            "error_rate": 0.001,
            "throughput_ops_per_minute": 450,
            "memory_utilization_percent": 34.2,
            "disk_utilization_percent": 12.8
        }
    
    def _generate_recommendations(self, analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate actionable recommendations based on analysis"""
        
        recommendations = []
        
        # Check system health
        system_health = analysis["cross_layer_insights"]["system_health_score"]
        if system_health < 80:
            recommendations.append({
                "priority": "high",
                "category": "health",
                "title": "System Health Below Threshold",
                "description": f"Overall system health is {system_health:.1f}%. Consider cleanup and optimization.",
                "action": "Review expired entries and namespace organization"
            })
        
        # Check storage efficiency
        total_entries = analysis["cross_layer_insights"]["total_system_entries"]
        total_size_mb = analysis["cross_layer_insights"]["total_system_size_bytes"] / (1024 * 1024)
        
        if total_size_mb > 100:  # More than 100MB
            recommendations.append({
                "priority": "medium",
                "category": "storage",
                "title": "High Memory Usage",
                "description": f"System using {total_size_mb:.1f}MB across {total_entries} entries.",
                "action": "Consider archiving old entries or implementing compression"
            })
        
        # Check namespace organization
        overlap_count = len(analysis["cross_layer_insights"]["namespace_overlap"])
        if overlap_count > 10:
            recommendations.append({
                "priority": "low",
                "category": "organization",
                "title": "Namespace Overlap",
                "description": f"{overlap_count} namespaces span multiple layers.",
                "action": "Review namespace strategy for better layer separation"
            })
        
        # Layer-specific recommendations
        for layer_name, layer_data in analysis["layer_analysis"].items():
            if layer_data["health_score"] < 70:
                recommendations.append({
                    "priority": "medium",
                    "category": "layer_health",
                    "title": f"{layer_name} Layer Health Issue",
                    "description": f"Health score: {layer_data['health_score']:.1f}%",
                    "action": f"Review {layer_name} layer for cleanup opportunities"
                })
        
        return recommendations


class MemoryDashboard:
    """
    Interactive memory dashboard for real-time monitoring
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.memory_manager: Optional[MemoryManager] = None
        self.analytics: Optional[MemoryAnalytics] = None
        self.refresh_interval = config.get("refresh_interval", 30)  # seconds
    
    async def initialize(self):
        """Initialize the dashboard"""
        
        # Initialize memory manager
        memory_config = self.config.get("memory", {})
        self.memory_manager = MemoryManager(memory_config)
        await self.memory_manager.initialize()
        
        # Initialize analytics
        self.analytics = MemoryAnalytics(self.memory_manager)
        
        print("📊 Memory Analytics Dashboard initialized!")
    
    async def run_dashboard(self):
        """Run the interactive dashboard"""
        
        while True:
            try:
                # Clear screen (simple version)
                print("\n" * 50)
                print("=" * 80)
                print("🧠 MEMORY ANALYTICS DASHBOARD")
                print("=" * 80)
                
                # Run analysis
                print("📈 Analyzing memory system...")
                analysis = await self.analytics.analyze_all_layers()
                
                # Display results
                self._display_analysis(analysis)
                
                # Wait for next refresh
                print(f"\n⏰ Next refresh in {self.refresh_interval} seconds...")
                print("Press Ctrl+C to exit")
                await asyncio.sleep(self.refresh_interval)
                
            except KeyboardInterrupt:
                print("\n👋 Dashboard stopped by user")
                break
            except Exception as e:
                print(f"\n❌ Dashboard error: {e}")
                await asyncio.sleep(5)
    
    def _display_analysis(self, analysis: Dict[str, Any]):
        """Display analysis results in a formatted way"""
        
        # System overview
        print("\n📋 SYSTEM OVERVIEW")
        print("-" * 40)
        cross_layer = analysis["cross_layer_insights"]
        print(f"Total Entries: {cross_layer['total_system_entries']:,}")
        print(f"Total Size: {cross_layer['total_system_size_bytes'] / (1024*1024):.2f} MB")
        print(f"System Health: {cross_layer['system_health_score']:.1f}%")
        
        # Layer breakdown
        print("\n🗂️ LAYER BREAKDOWN")
        print("-" * 40)
        for layer_name, layer_data in analysis["layer_analysis"].items():
            health_icon = "🟢" if layer_data["health_score"] >= 80 else "🟡" if layer_data["health_score"] >= 60 else "🔴"
            print(f"{health_icon} {layer_name.upper()}: {layer_data['total_entries']} entries, "
                  f"{layer_data['total_size_bytes'] / 1024:.1f} KB, "
                  f"{layer_data['health_score']:.1f}% health")
        
        # Performance metrics
        print("\n⚡ PERFORMANCE METRICS")
        print("-" * 40)
        perf = analysis["performance_metrics"]
        print(f"Store Latency: {perf['average_store_latency_ms']:.1f}ms")
        print(f"Retrieve Latency: {perf['average_retrieve_latency_ms']:.1f}ms")
        print(f"Cache Hit Rate: {perf['cache_hit_rate']:.1%}")
        print(f"Error Rate: {perf['error_rate']:.1%}")
        print(f"Throughput: {perf['throughput_ops_per_minute']} ops/min")
        
        # Recommendations
        recommendations = analysis["recommendations"]
        if recommendations:
            print("\n💡 RECOMMENDATIONS")
            print("-" * 40)
            for rec in recommendations[:3]:  # Show top 3
                priority_icon = "🔴" if rec["priority"] == "high" else "🟡" if rec["priority"] == "medium" else "🟢"
                print(f"{priority_icon} {rec['title']}")
                print(f"   {rec['description']}")
        else:
            print("\n✅ All systems operating optimally!")
        
        # Recent activity (top namespaces)
        print("\n📊 TOP ACTIVE NAMESPACES")
        print("-" * 40)
        all_namespaces = {}
        for layer_data in analysis["layer_analysis"].values():
            for namespace, count in layer_data["namespaces"].items():
                all_namespaces[namespace] = all_namespaces.get(namespace, 0) + count
        
        sorted_namespaces = sorted(all_namespaces.items(), key=lambda x: x[1], reverse=True)
        for namespace, count in sorted_namespaces[:5]:
            print(f"  {namespace}: {count} entries")


async def demo_memory_analytics():
    """Demonstrate the memory analytics dashboard"""
    
    print("=== Memory Analytics Dashboard Demo ===\n")
    
    # Load configuration
    config_file = Path(__file__).parent / "config" / "memory_test_config.json"
    
    if not config_file.exists():
        print("❌ Test configuration not found")
        print("Creating minimal test configuration...")
        
        # Create basic config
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
            "refresh_interval": 10
        }
    else:
        with open(config_file, 'r') as f:
            config = json.load(f)
    
    # Add some test data to make the dashboard interesting
    print("🔧 Setting up test memory data...")
    
    # Create a temporary base agent to populate memory
    class TestAgent(BaseAgent):
        async def initialize(self): pass
        async def process_task(self, task): return {"success": True}
        async def cleanup(self): pass
    
    test_agent = TestAgent("TestAgent", config)
    await test_agent.start()
    
    # Add test entries across all layers
    test_data = [
        # Episodic entries
        {"layer": MemoryLayer.EPISODIC, "namespace": "agents/test_agent/session_1", 
         "content_type": "agent_event", "data": {"event": "task_started", "timestamp": datetime.now().isoformat()}},
        {"layer": MemoryLayer.EPISODIC, "namespace": "agents/test_agent/session_1", 
         "content_type": "agent_event", "data": {"event": "task_completed", "result": "success"}},
        
        # Semantic entries  
        {"layer": MemoryLayer.SEMANTIC, "namespace": "knowledge/science/physics", 
         "content_type": "research_finding", "data": {"finding": "Quantum entanglement demonstration", "confidence": 0.95}},
        {"layer": MemoryLayer.SEMANTIC, "namespace": "knowledge/procedures/microscopy", 
         "content_type": "procedure", "data": {"name": "sample_preparation", "steps": ["clean", "mount", "focus"]}},
        
        # Procedural entries
        {"layer": MemoryLayer.PROCEDURAL, "namespace": "workflows/sample_analysis", 
         "content_type": "checkpoint", "data": {"step": "preparation", "progress": 0.3, "state": {"sample_id": "S001"}}},
        
        # Artifact entries
        {"layer": MemoryLayer.ARTIFACTS, "namespace": "experiments/exp_001/data", 
         "content_type": "measurement", "data": {"type": "spectra", "filename": "sample_001.csv", "hash": "abc123"}}
    ]
    
    for entry_data in test_data:
        await test_agent.store_memory(
            layer=entry_data["layer"],
            namespace=entry_data["namespace"],
            content_type=entry_data["content_type"],
            data=entry_data["data"],
            tags=["demo", "analytics_test"]
        )
    
    await test_agent.stop()
    
    # Initialize and run dashboard
    dashboard = MemoryDashboard(config)
    await dashboard.initialize()
    
    print("\n🚀 Starting Memory Analytics Dashboard...")
    print("The dashboard will refresh every 10 seconds")
    print("Press Ctrl+C to stop\n")
    
    # Run for a limited time in demo mode
    try:
        # Run just one analysis cycle for demo
        analysis = await dashboard.analytics.analyze_all_layers()
        dashboard._display_analysis(analysis)
        
        print("\n" + "=" * 80)
        print("📊 Memory Analytics Demo Complete!")
        print("\n💡 Key Features Demonstrated:")
        print("  • Cross-layer memory analysis")
        print("  • Performance metrics tracking")
        print("  • Health scoring system")
        print("  • Automated recommendations")
        print("  • Real-time dashboard interface")
        print("\n🔧 In production, this dashboard would:")
        print("  • Auto-refresh continuously")
        print("  • Send alerts on health issues")
        print("  • Export reports and metrics")
        print("  • Integrate with monitoring systems")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        if dashboard.memory_manager:
            await dashboard.memory_manager.shutdown()


if __name__ == "__main__":
    # Run the demo
    asyncio.run(demo_memory_analytics())