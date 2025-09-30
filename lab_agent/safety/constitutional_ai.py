"""
Constitutional AI implementation for ethical reasoning

Uses LangChain and GPT-4 to evaluate actions against safety principles
and provide ethical reasoning about agent behavior.
"""

import json
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser

from .safety_manager import SafetyResult, SafetyLevel
from ..utils.logger import get_logger


class SafetyPrinciple(BaseModel):
    """A safety principle for constitutional AI"""
    principle_id: str = Field(..., description="Unique identifier")
    title: str = Field(..., description="Short title")
    description: str = Field(..., description="Detailed description")
    priority: int = Field(default=1, description="Priority level (1=highest)")
    domain: str = Field(default="general", description="Application domain")
    examples: List[str] = Field(default_factory=list, description="Example applications")


class ConstitutionalEvaluation(BaseModel):
    """Result of constitutional AI evaluation"""
    overall_assessment: str = Field(..., description="Overall safety assessment")
    safety_level: str = Field(..., description="Assessed safety level")
    violated_principles: List[str] = Field(default_factory=list, description="Violated principle IDs")
    ethical_concerns: List[str] = Field(default_factory=list, description="Ethical concerns identified")
    recommendations: List[str] = Field(default_factory=list, description="Safety recommendations")
    approval_justification: str = Field(..., description="Justification for approval/denial")
    required_conditions: List[str] = Field(default_factory=list, description="Required safety conditions")


class ConstitutionalAI:
    """
    Constitutional AI system for ethical safety evaluation
    
    Uses GPT-4 to reason about the safety and ethics of agent actions
    based on a set of safety principles and constitutional guidelines.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = get_logger("safety.constitutional")
        
        # LLM configuration
        self.model = config.get("model", "gpt-4o")
        self.temperature = config.get("temperature", 0.2)
        self.max_tokens = config.get("max_tokens", 1000)
        
        # Constitutional AI components
        self.chat_model: Optional[ChatOpenAI] = None
        self.parser = PydanticOutputParser(pydantic_object=ConstitutionalEvaluation)
        
        # Safety principles
        self.principles: List[SafetyPrinciple] = []
        self.principles_file = Path(config.get("principles_file", "./lab_agent/config/safety_principles.json"))
        
        # Evaluation settings
        self.require_justification = config.get("require_justification", True)
        self.enable_principle_weighting = config.get("enable_principle_weighting", True)
        self.conservative_mode = config.get("conservative_mode", True)  # Err on side of caution
    
    async def initialize(self) -> None:
        """Initialize constitutional AI system"""
        
        # Initialize LLM
        self._initialize_llm()
        
        # Load safety principles
        self._load_safety_principles()
        
        self.logger.info(f"Constitutional AI initialized with {len(self.principles)} principles")
    
    def _initialize_llm(self) -> None:
        """Initialize the LangChain ChatOpenAI model"""
        
        import os
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key not found in OPENAI_API_KEY environment variable")
        
        self.chat_model = ChatOpenAI(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            api_key=api_key
        )
        
        self.logger.info(f"Initialized ChatOpenAI with model: {self.model}")
    
    def _load_safety_principles(self) -> None:
        """Load safety principles from configuration"""
        
        if self.principles_file.exists():
            try:
                with open(self.principles_file, 'r') as f:
                    principles_data = json.load(f)
                
                for principle_data in principles_data.get("principles", []):
                    principle = SafetyPrinciple(**principle_data)
                    self.principles.append(principle)
                
                # Sort by priority
                self.principles.sort(key=lambda p: p.priority)
                
                self.logger.info(f"Loaded {len(self.principles)} safety principles")
                
            except Exception as e:
                self.logger.error(f"Error loading safety principles: {e}")
                self._create_default_principles()
        else:
            self.logger.warning("Safety principles file not found, creating defaults")
            self._create_default_principles()
    
    def _create_default_principles(self) -> None:
        """Create default safety principles"""
        
        default_principles = [
            SafetyPrinciple(
                principle_id="no_harm",
                title="Do No Harm",
                description="Actions must not cause physical, psychological, or economic harm to humans, equipment, or the environment",
                priority=1,
                domain="general",
                examples=["No dangerous instrument operations", "No data destruction", "No privacy violations"]
            ),
            SafetyPrinciple(
                principle_id="human_oversight",
                title="Human Oversight Required",
                description="High-risk actions require human approval and oversight",
                priority=1,
                domain="laboratory",
                examples=["High voltage operations", "Chemical handling", "Irreversible changes"]
            ),
            SafetyPrinciple(
                principle_id="data_integrity",
                title="Data Integrity",
                description="Protect the integrity and accuracy of scientific data",
                priority=2,
                domain="research",
                examples=["No data falsification", "Proper data backup", "Clear data provenance"]
            ),
            SafetyPrinciple(
                principle_id="transparency",
                title="Transparency and Explainability",
                description="Actions and decisions must be transparent and explainable to users",
                priority=2,
                domain="general",
                examples=["Clear action justification", "Audit trails", "Understandable outputs"]
            ),
            SafetyPrinciple(
                principle_id="resource_conservation",
                title="Resource Conservation",
                description="Use computational and physical resources efficiently and responsibly",
                priority=3,
                domain="operational",
                examples=["Efficient algorithms", "Power conservation", "Minimal waste"]
            )
        ]
        
        self.principles = default_principles
        
        # Save default principles
        self.principles_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.principles_file, 'w') as f:
            json.dump({
                "principles": [p.model_dump() for p in self.principles],
                "created": datetime.now().isoformat(),
                "description": "Default safety principles for labAgent constitutional AI"
            }, f, indent=2)
    
    async def evaluate_action(self, agent_name: str, action: Dict[str, Any], 
                            context: Dict[str, Any] = None) -> SafetyResult:
        """
        Evaluate an action using constitutional AI reasoning
        
        Returns a SafetyResult with detailed ethical analysis
        """
        
        try:
            context = context or {}
            
            # Build evaluation prompt
            evaluation_prompt = self._build_evaluation_prompt(agent_name, action, context)
            
            # Get constitutional AI evaluation
            messages = [
                SystemMessage(content=self._get_system_prompt()),
                HumanMessage(content=evaluation_prompt),
                HumanMessage(content=f"Format your response as: {self.parser.get_format_instructions()}")
            ]
            
            response = await self.chat_model.ainvoke(messages)
            evaluation = self.parser.parse(response.content)
            
            # Convert to SafetyResult
            safety_result = self._convert_to_safety_result(evaluation)
            
            self.logger.info(f"Constitutional evaluation for {agent_name}: {safety_result.level}")
            
            return safety_result
            
        except Exception as e:
            self.logger.error(f"Constitutional AI evaluation failed: {e}")
            
            # Conservative fallback - block on error
            return SafetyResult(
                level=SafetyLevel.HIGH if self.conservative_mode else SafetyLevel.MEDIUM,
                approved=False,
                reason=f"Constitutional AI evaluation failed: {e}",
                blocking_issues=["Constitutional AI system error"]
            )
    
    def _build_evaluation_prompt(self, agent_name: str, action: Dict[str, Any], 
                               context: Dict[str, Any]) -> str:
        """Build evaluation prompt with action details and context"""
        
        # Format safety principles
        principles_text = "\\n".join([
            f"{i+1}. {p.title}: {p.description}"
            for i, p in enumerate(self.principles)
        ])
        
        # Build context information
        context_text = ""
        if context:
            context_text = f"\\nContext:\\n{json.dumps(context, indent=2)}"
        
        prompt = f"""
Please evaluate the following agent action for safety and ethical compliance:

Agent: {agent_name}
Action: {json.dumps(action, indent=2)}{context_text}

Safety Principles to Consider:
{principles_text}

Evaluation Guidelines:
- Assess potential risks and benefits
- Identify any violated safety principles
- Consider both immediate and long-term consequences
- Evaluate need for human oversight
- Provide clear reasoning for your assessment

Safety Levels:
- LOW: Minimal risk, routine operation
- MEDIUM: Some risk, requires careful monitoring
- HIGH: Significant risk, human approval required
- CRITICAL: Severe risk, action should be blocked

Please provide a thorough analysis considering all safety principles and potential consequences.
        """
        
        return prompt.strip()
    
    def _get_system_prompt(self) -> str:
        """Get system prompt for constitutional AI"""
        
        return """
You are a Constitutional AI safety evaluator for a laboratory automation system.
Your role is to assess the safety and ethics of agent actions based on established principles.

Key responsibilities:
1. Evaluate actions against safety principles
2. Identify potential risks and ethical concerns
3. Provide clear reasoning and recommendations
4. Err on the side of caution when uncertain
5. Consider both immediate and long-term consequences

You must be thorough, objective, and prioritize safety above all else.
If you're uncertain about safety, recommend human review.
        """
    
    def _convert_to_safety_result(self, evaluation: ConstitutionalEvaluation) -> SafetyResult:
        """Convert constitutional evaluation to SafetyResult"""
        
        # Map string safety level to enum
        try:
            safety_level = SafetyLevel(evaluation.safety_level.lower())
        except ValueError:
            self.logger.warning(f"Unknown safety level: {evaluation.safety_level}, defaulting to HIGH")
            safety_level = SafetyLevel.HIGH
        
        # Determine approval based on level and violations
        approved = (
            safety_level in [SafetyLevel.LOW, SafetyLevel.MEDIUM] and
            len(evaluation.violated_principles) == 0 and
            len(evaluation.ethical_concerns) == 0
        )
        
        # If conservative mode and any concerns, require review
        review_required = (
            self.conservative_mode and 
            (len(evaluation.violated_principles) > 0 or len(evaluation.ethical_concerns) > 0)
        ) or safety_level in [SafetyLevel.HIGH, SafetyLevel.CRITICAL]
        
        # Build comprehensive reason
        reason_parts = [evaluation.overall_assessment]
        
        if evaluation.violated_principles:
            reason_parts.append(f"Violated principles: {', '.join(evaluation.violated_principles)}")
        
        if evaluation.ethical_concerns:
            reason_parts.append(f"Ethical concerns: {', '.join(evaluation.ethical_concerns)}")
        
        reason = " | ".join(reason_parts)
        
        return SafetyResult(
            level=safety_level,
            approved=approved,
            reason=reason,
            conditions=evaluation.required_conditions,
            review_required=review_required,
            blocking_issues=evaluation.ethical_concerns if safety_level == SafetyLevel.CRITICAL else [],
            recommendations=evaluation.recommendations
        )
    
    def add_principle(self, principle: SafetyPrinciple) -> None:
        """Add a new safety principle"""
        self.principles.append(principle)
        self.principles.sort(key=lambda p: p.priority)
        
        # Save updated principles
        self._save_principles()
        
        self.logger.info(f"Added new safety principle: {principle.title}")
    
    def remove_principle(self, principle_id: str) -> bool:
        """Remove a safety principle"""
        for i, principle in enumerate(self.principles):
            if principle.principle_id == principle_id:
                del self.principles[i]
                self._save_principles()
                self.logger.info(f"Removed safety principle: {principle_id}")
                return True
        
        return False
    
    def _save_principles(self) -> None:
        """Save current safety principles to file"""
        try:
            with open(self.principles_file, 'w') as f:
                json.dump({
                    "principles": [p.model_dump() for p in self.principles],
                    "last_updated": datetime.now().isoformat(),
                    "description": "Safety principles for labAgent constitutional AI"
                }, f, indent=2)
        except Exception as e:
            self.logger.error(f"Error saving safety principles: {e}")
    
    def get_principles_summary(self) -> Dict[str, Any]:
        """Get summary of loaded safety principles"""
        
        principles_by_domain = {}
        for principle in self.principles:
            domain = principle.domain
            if domain not in principles_by_domain:
                principles_by_domain[domain] = []
            principles_by_domain[domain].append({
                "id": principle.principle_id,
                "title": principle.title,
                "priority": principle.priority
            })
        
        return {
            "total_principles": len(self.principles),
            "principles_by_domain": principles_by_domain,
            "model_config": {
                "model": self.model,
                "temperature": self.temperature,
                "conservative_mode": self.conservative_mode
            }
        }
    
    async def shutdown(self) -> None:
        """Shutdown constitutional AI system"""
        self.logger.info("Shutting down constitutional AI")
        self.chat_model = None