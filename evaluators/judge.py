"""LLM-as-Judge evaluator for code review responses."""

import json
from typing import Dict, Optional

from openai import OpenAI


class LLMJudge:
    """Uses a strong LLM to evaluate response quality across multiple dimensions."""
    
    RUBRIC = """You are an expert code reviewer evaluating an AI assistant's code review response.

Compare the EXPECTED response with the ACTUAL response and score across three dimensions:

**1. Bug Identification (0.0 - 1.0)**
- Did the response identify the same bugs/issues as the expected answer?
- 1.0 = Identified all bugs correctly
- 0.5 = Identified some bugs, missed others
- 0.0 = Missed all major bugs or identified wrong issues

**2. Explanation Quality (0.0 - 1.0)**
- How well did they explain what's wrong and why?
- 1.0 = Clear, accurate explanations with good reasoning
- 0.5 = Partial explanations, some unclear points
- 0.0 = Confusing, incorrect, or missing explanations

**3. Code Correction (0.0 - 1.0)**
- If corrections were provided, are they accurate and complete?
- 1.0 = Provided correct, working fixes
- 0.5 = Fixes are partially correct or incomplete
- 0.0 = No fixes provided or fixes are wrong
- N/A if neither response provides corrections

Respond ONLY with valid JSON (no markdown, no extra text):
{
  "bug_identification": 0.0-1.0,
  "explanation_quality": 0.0-1.0,
  "code_correction": 0.0-1.0 or null,
  "reasoning": "brief explanation of scores"
}"""

    def __init__(
        self,
        model: str = "gpt-5",
        api_key: Optional[str] = None,
    ):
        """Initialize LLM judge.
        
        Args:
            model: Model to use for judging (default: gpt-5)
            api_key: OpenAI API key
        """
        self.model = model
        self.client = OpenAI(api_key=api_key)
    
    def evaluate(
        self,
        prompt: str,
        expected: str,
        actual: str,
    ) -> Dict[str, float]:
        """Evaluate a response using LLM judge.
        
        Args:
            prompt: The original prompt/question
            expected: Expected/reference response
            actual: Actual response from agent
            
        Returns:
            Dictionary with scores:
            - bug_identification: 0.0-1.0
            - explanation_quality: 0.0-1.0
            - code_correction: 0.0-1.0 or None
            - overall_score: Average of available scores
            - reasoning: Brief explanation
        """
        evaluation_prompt = self._build_prompt(prompt, expected, actual)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.RUBRIC},
                    {"role": "user", "content": evaluation_prompt},
                ],
                response_format={"type": "json_object"},
            )
            
            content = response.choices[0].message.content
            scores = json.loads(content)
            
            # Calculate overall score from available dimensions
            available_scores = [
                scores["bug_identification"],
                scores["explanation_quality"],
            ]
            if scores.get("code_correction") is not None:
                available_scores.append(scores["code_correction"])
            
            scores["overall_score"] = sum(available_scores) / len(available_scores)
            
            return scores
            
        except Exception as e:
            # Return default low scores on error
            return {
                "bug_identification": 0.0,
                "explanation_quality": 0.0,
                "code_correction": None,
                "overall_score": 0.0,
                "reasoning": f"Evaluation failed: {str(e)}",
            }
    
    def _build_prompt(self, prompt: str, expected: str, actual: str) -> str:
        """Build evaluation prompt."""
        return f"""**Original Prompt:**
```
{prompt}
```

**Expected Response:**
```
{expected}
```

**Actual Response:**
```
{actual}
```

Evaluate the actual response against the expected response using the rubric.
Return only valid JSON with the scores and reasoning."""

