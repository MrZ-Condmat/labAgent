"""
Agent Planner - Simple LLM-based task planning agent

Converts natural language intents/events into Task Graphs (DAGs) using GPT-4o.
Inherits from BaseAgent for consistent agent interface.
"""

import json
import os
from typing import Dict, Any, List, Optional
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field, ValidationError

from .base_agent import BaseAgent
from ..planner.task_graph import TaskGraph, TaskSpec, TaskNode, RunLevel, Priority
from ..utils.logger import get_logger


class ExtractedParameters(BaseModel):
    """Parameters extracted from natural language"""
    temperature: Optional[str] = Field(None, description="Target temperature with units")
    voltage_range: Optional[str] = Field(None, description="Voltage range or limit") 
    device_id: Optional[str] = Field(None, description="Device identifier")
    time_window: Optional[str] = Field(None, description="Time constraint")
    measurement_type: Optional[str] = Field(None, description="Type of measurement")
    duration: Optional[str] = Field(None, description="Expected duration")
    additional_params: Dict[str, Any] = Field(default_factory=dict, description="Other parameters")


class TaskGraphOutput(BaseModel):
    """Structured task graph output from LLM"""
    nodes: Dict[str, Dict[str, Any]] = Field(..., description="Task graph nodes")
    entry_points: List[str] = Field(default_factory=list, description="Starting nodes")
    execution_summary: str = Field(..., description="High-level summary")
    estimated_duration: str = Field(..., description="Estimated execution time")
    safety_requirements: List[str] = Field(default_factory=list, description="Safety requirements")


class AgentPlanner(BaseAgent):
    """
    Simple LLM-based task planner agent
    
    Converts user intents into executable task graphs using GPT-4o.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__("AgentPlanner", config)
        
        # Configuration paths
        config_dir = self.config.get("config_dir", "./lab_agent/config/planner")
        self.config_path = Path(config_dir)
        
        # LLM components
        self.chat_model: Optional[ChatOpenAI] = None
        self.param_parser = PydanticOutputParser(pydantic_object=ExtractedParameters)
        self.graph_parser = PydanticOutputParser(pydantic_object=TaskGraphOutput)
        
        # Configuration data
        self.llm_config = {}
        self.prompts = {}
        self.templates = {}
    
    async def initialize(self) -> None:
        """Initialize the agent and load configurations"""
        self.logger.info("Initializing Agent Planner")
        
        try:
            # Load configurations
            self._load_configurations()
            
            # Initialize LangChain model
            self._initialize_chat_model()
            
            self.logger.info("Agent Planner initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Agent Planner: {e}")
            raise
    
    def _load_configurations(self) -> None:
        """Load configuration files"""
        
        # Load LLM config
        llm_config_path = self.config_path / "llm_config.json"
        if llm_config_path.exists():
            with open(llm_config_path, 'r') as f:
                self.llm_config = json.load(f)
        else:
            self.logger.warning(f"LLM config not found: {llm_config_path}")
        
        # Load prompts
        prompts_path = self.config_path / "prompts.json"
        if prompts_path.exists():
            with open(prompts_path, 'r') as f:
                self.prompts = json.load(f)
        else:
            self.logger.warning(f"Prompts not found: {prompts_path}")
        
        # Load templates
        templates_path = self.config_path / "task_templates.json"
        if templates_path.exists():
            with open(templates_path, 'r') as f:
                self.templates = json.load(f)
        else:
            self.logger.warning(f"Templates not found: {templates_path}")
    
    def _initialize_chat_model(self) -> None:
        """Initialize the ChatOpenAI model"""
        
        api_key_env = self.llm_config.get("api_key_env", "OPENAI_API_KEY")
        api_key = os.getenv(api_key_env)
        
        if not api_key:
            raise ValueError(f"OpenAI API key not found in environment variable: {api_key_env}")
        
        self.chat_model = ChatOpenAI(
            model=self.llm_config.get("model", "gpt-4o"),
            temperature=self.llm_config.get("temperature", 0.2),
            max_tokens=self.llm_config.get("max_tokens", 2000),
            api_key=api_key
        )
        
        self.logger.info(f"Initialized ChatOpenAI with model: {self.llm_config.get('model', 'gpt-4o')}")
    
    async def process_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """Process a planning task"""
        
        task_type = task.get('type', 'create_task_graph')
        
        if task_type == 'create_task_graph':
            return await self._create_task_graph(task)
        elif task_type == 'extract_parameters':
            return await self._extract_parameters_task(task)
        elif task_type == 'validate_graph':
            return self._validate_graph_task(task)
        else:
            return {
                'success': False,
                'error': f'Unknown task type: {task_type}'
            }
    
    async def _create_task_graph(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """Create a task graph from user intent"""
        
        try:
            user_intent = task.get('intent', task.get('goal', ''))
            owner = task.get('owner', 'user')
            priority = Priority(task.get('priority', 'normal'))
            runlevel = RunLevel(task.get('runlevel', 'dry-run'))
            
            if not user_intent:
                return {
                    'success': False,
                    'error': 'No user intent provided'
                }
            
            # Extract parameters first
            extracted_params = await self._extract_parameters(user_intent)
            
            # Generate task graph
            task_graph = await self._generate_task_graph(
                user_intent, extracted_params, owner, priority, runlevel
            )
            
            # Validate the graph
            validation_errors = task_graph.validate()
            if validation_errors:
                self.logger.warning(f"Task graph validation warnings: {validation_errors}")
            
            return {
                'success': True,
                'task_graph': task_graph.to_dict(),
                'validation_errors': validation_errors
            }
            
        except Exception as e:
            self.logger.error(f"Failed to create task graph: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    async def _extract_parameters(self, user_intent: str) -> ExtractedParameters:
        """Extract parameters from natural language using LLM"""
        
        try:
            prompt = self.prompts.get("parameter_extraction", 
                "Extract specific laboratory parameters from the given text. "
                "Look for temperatures, voltages, device IDs, time windows, etc.")
            
            messages = [
                SystemMessage(content=prompt),
                HumanMessage(content=f"Extract parameters from: {user_intent}"),
                HumanMessage(content=f"Format response as: {self.param_parser.get_format_instructions()}")
            ]
            
            response = await self.chat_model.ainvoke(messages)
            extracted = self.param_parser.parse(response.content)
            
            self.logger.info(f"Extracted parameters: {extracted.model_dump()}")
            return extracted
            
        except Exception as e:
            self.logger.error(f"Parameter extraction failed: {e}")
            return ExtractedParameters()
    
    async def _generate_task_graph(self, user_intent: str, extracted_params: ExtractedParameters,
                                  owner: str, priority: Priority, runlevel: RunLevel) -> TaskGraph:
        """Generate task graph using LLM"""
        
        try:
            # Get task decomposition prompt
            prompt = self.prompts.get("task_decomposition",
                "Convert the user request into a structured task graph. "
                "Create nodes with agents, tools, and parameters.")
            
            # Add few-shot examples if available
            examples_text = ""
            if "few_shot_examples" in self.templates:
                for name, example in self.templates["few_shot_examples"].items():
                    examples_text += f"\\nExample - {name}:\\n"
                    examples_text += f"Input: {example['input']}\\n"
                    examples_text += f"Output: {json.dumps(example['output'], indent=2)}\\n"
            
            # Build context
            context = f"""
            User Intent: {user_intent}
            Extracted Parameters: {json.dumps(extracted_params.model_dump(), indent=2)}
            Priority: {priority}
            Runlevel: {runlevel}
            
            Generate a task graph that accomplishes this request safely and efficiently.
            """
            
            messages = [
                SystemMessage(content=f"{prompt}\\n\\nExamples:{examples_text}"),
                HumanMessage(content=context),
                HumanMessage(content=f"Format response as: {self.graph_parser.get_format_instructions()}")
            ]
            
            response = await self.chat_model.ainvoke(messages)
            graph_output = self.graph_parser.parse(response.content)
            
            # Create TaskSpec
            task_id = f"tg_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:4]}"
            task_spec = TaskSpec(
                task_id=task_id,
                goal=user_intent,
                owner=owner,
                priority=priority,
                runlevel=runlevel,
                tags=["llm_generated"]
            )
            
            # Create TaskGraph
            task_graph = TaskGraph(
                graph_id=f"graph_{task_id}",
                task_spec=task_spec,
                entry_points=graph_output.entry_points,
                estimated_duration=graph_output.estimated_duration,
                safety_requirements=graph_output.safety_requirements
            )
            
            # Add nodes
            for node_id, node_data in graph_output.nodes.items():
                try:
                    node = TaskNode(
                        node_id=node_id,
                        agent=node_data.get("agent", "worker.generic"),
                        tools=node_data.get("tools", []),
                        params=node_data.get("params", {}),
                        guards=node_data.get("guards", []),
                        on_success=node_data.get("on_success", []),
                        on_fail=node_data.get("on_fail", [])
                    )
                    task_graph.add_node(node)
                except ValidationError as e:
                    self.logger.error(f"Invalid node {node_id}: {e}")
                    continue
            
            self.logger.info(f"Generated task graph with {len(task_graph.nodes)} nodes")
            return task_graph
            
        except Exception as e:
            self.logger.error(f"Task graph generation failed: {e}")
            return self._create_fallback_graph(user_intent, owner, priority, runlevel)
    
    def _create_fallback_graph(self, user_intent: str, owner: str, 
                              priority: Priority, runlevel: RunLevel) -> TaskGraph:
        """Create a simple fallback task graph"""
        
        task_id = f"fallback_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        task_spec = TaskSpec(
            task_id=task_id,
            goal=user_intent,
            owner=owner,
            priority=priority,
            runlevel=runlevel,
            tags=["fallback"]
        )
        
        task_graph = TaskGraph(
            graph_id=f"graph_{task_id}",
            task_spec=task_spec,
            entry_points=["execute_task"],
            estimated_duration="unknown"
        )
        
        # Simple generic task
        execute_node = TaskNode(
            node_id="execute_task",
            agent="worker.generic",
            tools=["generic.execute"],
            params={"goal": user_intent},
            on_success=["complete"],
            on_fail=[]
        )
        
        complete_node = TaskNode(
            node_id="complete",
            agent="info_center.brief",
            tools=["brief.update"],
            params={"type": "completion"},
            on_success=[],
            on_fail=[]
        )
        
        task_graph.add_node(execute_node)
        task_graph.add_node(complete_node)
        
        return task_graph
    
    async def _extract_parameters_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """Task to extract parameters from text"""
        
        try:
            text = task.get('text', '')
            if not text:
                return {
                    'success': False,
                    'error': 'No text provided'
                }
            
            extracted = await self._extract_parameters(text)
            return {
                'success': True,
                'parameters': extracted.model_dump()
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _validate_graph_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """Task to validate a task graph"""
        
        try:
            graph_data = task.get('graph', {})
            if not graph_data:
                return {
                    'success': False,
                    'error': 'No graph data provided'
                }
            
            task_graph = TaskGraph.from_dict(graph_data)
            errors = task_graph.validate()
            
            return {
                'success': True,
                'valid': len(errors) == 0,
                'errors': errors
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def is_available(self) -> bool:
        """Check if the planner is available"""
        try:
            return (self.chat_model is not None and 
                   os.getenv(self.llm_config.get("api_key_env", "OPENAI_API_KEY")) is not None)
        except Exception:
            return False
    
    async def cleanup(self) -> None:
        """Cleanup resources"""
        self.logger.info("Cleaning up Agent Planner")
        self.chat_model = None