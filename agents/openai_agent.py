"""OpenAI API-based agent implementation."""

import traceback
from typing import Optional

from openai import OpenAI

from .base import Agent, AgentResponse


class OpenAIAgent(Agent):
    """Direct OpenAI API agent for benchmarking."""
    
    def __init__(
        self,
        model: str = "gpt-5-mini",
        api_key: Optional[str] = None,
        timeout: int = 60,
    ):
        """Initialize OpenAI agent.
        
        Args:
            model: OpenAI model name (e.g., gpt-5, gpt-5-mini, gpt-5-nano)
            api_key: OpenAI API key (if None, uses OPENAI_API_KEY env var)
            timeout: Request timeout in seconds
        """
        self.model = model
        self.timeout = timeout
        self.client = OpenAI(api_key=api_key, timeout=timeout)
    
    def run(self, prompt: str, **kwargs) -> AgentResponse:
        """Run the agent on given prompt.
        
        Args:
            prompt: Input problem/task
            
        Returns:
            AgentResponse with result
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert coding assistant. Analyze the code and provide accurate, helpful responses.",
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            
            content = response.choices[0].message.content or ""
            
            return AgentResponse(
                response=content,
                model=self.model,
                success=True,
                metadata={
                    "usage": response.usage.model_dump() if response.usage else {},
                    "finish_reason": response.choices[0].finish_reason,
                },
            )
            
        except Exception as e:
            return AgentResponse(
                response="",
                model=self.model,
                success=False,
                error=f"{str(e)}\n\n{traceback.format_exc()}",
            )
    
    def get_name(self) -> str:
        """Return agent name."""
        return f"OpenAI-{self.model}"

