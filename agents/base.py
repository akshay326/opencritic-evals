"""Base agent interface for evaluation."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class AgentResponse:
    """Standardized response from any agent."""
    
    response: str
    model: str
    success: bool
    error: Optional[str] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class Agent(ABC):
    """Abstract base class for all agents.
    
    This interface allows easy swapping between:
    - Direct OpenAI API calls
    - LangGraph-based agents (via REST API)
    - Any future agent implementations
    """
    
    @abstractmethod
    def run(self, prompt: str, **kwargs) -> AgentResponse:
        """Execute the agent with given prompt.
        
        Args:
            prompt: The input prompt/problem to solve
            **kwargs: Additional agent-specific parameters
            
        Returns:
            AgentResponse with the result
        """
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Return a human-readable name for this agent."""
        pass

