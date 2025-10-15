"""LangGraph agent implementation via REST API."""

import traceback
from typing import Optional

import requests
from dotenv import load_dotenv

from .base import Agent, AgentResponse

load_dotenv()


class LangGraphAgent(Agent):
    """LangGraph-based agent accessed via LangGraph Cloud API.
    
    Uses the standard LangGraph Cloud API pattern:
    1. Discover assistant_id (or use provided one)
    2. Create thread for conversation state
    3. Run agent via /threads/{thread_id}/runs/wait
    
    API docs: https://<your-deployment>/docs
    """
    
    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        assistant_id: Optional[str] = None,
        timeout: int = 120,
    ):
        """Initialize LangGraph agent.
        
        Args:
            base_url: Base URL of the LangGraph deployment (e.g., https://your-deployment.us.langgraph.app)
            api_key: LangSmith API key for authentication (X-Api-Key header)
            assistant_id: Optional assistant ID. If not provided, will auto-discover from deployment
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.assistant_id = assistant_id
        self.timeout = timeout
        self._assistant_id_cache = None
    
    def _get_headers(self):
        """Get common request headers."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-Api-Key"] = self.api_key
        return headers
    
    def _discover_assistant_id(self) -> Optional[str]:
        """Discover assistant_id from the deployment."""
        if self._assistant_id_cache:
            return self._assistant_id_cache
        
        try:
            response = requests.post(
                f"{self.base_url}/assistants/search",
                json={"metadata": {}, "limit": 1, "offset": 0},
                headers=self._get_headers(),
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            
            if data and len(data) > 0:
                self._assistant_id_cache = data[0].get("assistant_id")
                return self._assistant_id_cache
        except Exception:
            pass
        
        return None
    
    def _get_assistant_id(self) -> str:
        """Get assistant_id (from config or discovery)."""
        if self.assistant_id:
            return self.assistant_id
        
        discovered = self._discover_assistant_id()
        if discovered:
            return discovered
        
        raise ValueError(
            "Could not determine assistant_id. Please provide it explicitly or ensure "
            f"your deployment has assistants available. Check {self.base_url}/docs"
        )
    
    def run(self, prompt: str, **kwargs) -> AgentResponse:
        """Run the LangGraph agent via REST API.
        
        Args:
            prompt: Input problem/task
            **kwargs: Additional config (not used in current implementation)
            
        Returns:
            AgentResponse with result
        """
        try:
            headers = self._get_headers()
            
            # Step 1: Get assistant_id
            assistant_id = self._get_assistant_id()
            
            # Step 2: Create thread
            thread_response = requests.post(
                f"{self.base_url}/threads",
                json={},
                headers=headers,
                timeout=self.timeout,
            )
            thread_response.raise_for_status()
            thread_id = thread_response.json().get("thread_id")
            
            if not thread_id:
                raise ValueError("Failed to create thread - no thread_id in response")
            
            # Step 3: Run agent and wait for completion
            run_payload = {
                "assistant_id": assistant_id,
                "input": {
                    "messages": [
                        {"role": "user", "content": prompt}
                    ]
                }
            }
            
            run_response = requests.post(
                f"{self.base_url}/threads/{thread_id}/runs/wait",
                json=run_payload,
                headers=headers,
                timeout=self.timeout,
            )
            run_response.raise_for_status()
            
            data = run_response.json()
            
            # Extract the agent's response from the output
            response_text = self._extract_response(data)
            
            return AgentResponse(
                response=response_text,
                model="langgraph-agent",
                success=True,
                metadata={
                    "thread_id": thread_id,
                    "assistant_id": assistant_id,
                    "raw_output": data,
                },
            )
            
        except Exception as e:
            error_msg = f"Request failed: {str(e)}"
            
            # Add helpful context for common errors
            if "403" in str(e):
                if not self.api_key:
                    error_msg += (
                        "\n\n💡 Hint: No API key provided. "
                        "Set LANGGRAPH_API_KEY environment variable."
                    )
                else:
                    error_msg += (
                        "\n\n💡 Hint: 403 Forbidden - check that your API key is valid "
                        "and has access to this endpoint."
                    )
            elif "404" in str(e):
                error_msg += (
                    f"\n\n💡 Hint: Endpoint not found. "
                    f"Check your deployment at {self.base_url}/docs"
                )
            
            return AgentResponse(
                response="",
                model="langgraph-agent",
                success=False,
                error=f"{error_msg}\n\n{traceback.format_exc()}",
            )
    
    def _extract_response(self, run_output: dict) -> str:
        """Extract the agent's response from the run output.
        
        Args:
            run_output: The raw output from /threads/{thread_id}/runs/wait
            
        Returns:
            Extracted response text
        """
        try:
            # Try to get messages - check both top-level and nested in "output"
            messages = run_output.get("messages", [])
            if not messages:
                messages = run_output.get("output", {}).get("messages", [])
            if messages:
                # Filter for AI messages only and collect their content
                ai_messages = []
                for msg in messages:
                    if isinstance(msg, dict):
                        # Check if it's an AI message
                        msg_type = msg.get("type", "")
                        role = msg.get("role", "")
                        
                        if msg_type == "ai" or role == "ai" or role == "assistant":
                            content = msg.get("content", "")
                            
                            # Handle different content types
                            if isinstance(content, str) and content.strip():
                                ai_messages.append(content.strip())
                            elif isinstance(content, list):
                                # Handle structured content
                                text = " ".join(str(item) for item in content if item)
                                if text.strip():
                                    ai_messages.append(text.strip())
                
                # Return the last non-empty AI message (the final response)
                if ai_messages:
                    return ai_messages[-1]
            
            # Fallback: try to get any text from output
            output = run_output.get("output", {})
            if isinstance(output, str):
                return output
            
            # Last resort: return JSON representation
            return str(output)
            
        except Exception as e:
            # Log the error for debugging
            import traceback
            print(f"Error extracting response: {e}")
            print(traceback.format_exc())
            return str(run_output)
    
    def get_name(self) -> str:
        """Return agent name."""
        return "LangGraph-Agent"

