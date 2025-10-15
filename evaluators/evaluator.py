"""Simple evaluator for comparing agent responses."""

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm

from agents.base import Agent
from data.loader import Example
from evaluators.judge import LLMJudge


def has_content(text: str) -> bool:
    """Check if response has meaningful content (not error/empty)."""
    lower = text.lower().strip()
    empty_phrases = ["your message is empty", "please provide", "no code provided"]
    
    if len(text) < 50:
        return False
    
    if len(text) < 200:
        for phrase in empty_phrases:
            if phrase in lower:
                return False
    
    return True


@dataclass
class Result:
    """Single evaluation result."""
    id: str
    prompt: str
    expected: str
    response: str
    has_content: bool
    latency: float
    judge_scores: Optional[Dict[str, float]] = None


def evaluate(agent: Agent, examples: List[Example], save_dir: Path = Path("results"), use_judge: bool = True) -> None:
    """Evaluate agent on examples and print results.
    
    Args:
        agent: Agent to evaluate
        examples: List of examples
        save_dir: Directory to save results
        use_judge: Whether to use LLM judge for quality scoring (default: True)
    """
    print(f"\n🔍 Evaluating: {agent.get_name()}")
    print(f"📊 Examples: {len(examples)}")
    
    # Initialize judge if requested
    judge = None
    if use_judge:
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            print(f"⚖️  Using LLM Judge: gpt-5\n")
            judge = LLMJudge(model="gpt-5", api_key=api_key)
        else:
            print("⚠️  OPENAI_API_KEY not set, skipping judge evaluation\n")
    
    results = []
    start = time.time()
    
    # Phase 1: Run agent responses
    print("Phase 1: Running agent...")
    failed_responses = []
    for example in tqdm(examples, desc="Generating responses"):
        t0 = time.time()
        agent_response = agent.run(example.prompt)
        latency = time.time() - t0
        
        # Track failures
        if not agent_response.success:
            failed_responses.append({
                "id": example.id,
                "error": agent_response.error,
            })
        
        content = has_content(agent_response.response)
        
        results.append(Result(
            id=example.id,
            prompt=example.prompt,
            expected=example.expected,
            response=agent_response.response,
            has_content=content,
            latency=latency,
            judge_scores=None,
        ))
    
    # Show errors if any
    if failed_responses:
        print(f"\n⚠️  {len(failed_responses)} responses failed:")
        for fail in failed_responses[:3]:  # Show first 3 errors
            print(f"\n   Example {fail['id']}:")
            print(f"   {fail['error'][:200]}...")  # First 200 chars
    
    # Phase 2: Judge evaluation (if enabled)
    if judge:
        print("\nPhase 2: Judging responses...")
        for result in tqdm(results, desc="Evaluating quality"):
            if result.has_content:
                scores = judge.evaluate(
                    prompt=result.prompt,
                    expected=result.expected,
                    actual=result.response,
                )
                result.judge_scores = scores
    
    total_time = time.time() - start
    
    # Calculate metrics
    with_content = sum(1 for r in results if r.has_content)
    content_rate = with_content / len(results)
    avg_latency = sum(r.latency for r in results) / len(results)
    
    # Calculate judge metrics
    if judge:
        judged_results = [r for r in results if r.judge_scores]
        if judged_results:
            avg_overall = sum(r.judge_scores["overall_score"] for r in judged_results) / len(judged_results)
            avg_bug_id = sum(r.judge_scores["bug_identification"] for r in judged_results) / len(judged_results)
            avg_explanation = sum(r.judge_scores["explanation_quality"] for r in judged_results) / len(judged_results)
            
            # Code correction (may be None for some)
            correction_scores = [
                r.judge_scores["code_correction"] 
                for r in judged_results 
                if r.judge_scores.get("code_correction") is not None
            ]
            avg_correction = sum(correction_scores) / len(correction_scores) if correction_scores else None
            
            # Quality tiers
            excellent = sum(1 for r in judged_results if r.judge_scores["overall_score"] >= 0.8)
            good = sum(1 for r in judged_results if 0.6 <= r.judge_scores["overall_score"] < 0.8)
            fair = sum(1 for r in judged_results if 0.4 <= r.judge_scores["overall_score"] < 0.6)
            poor = sum(1 for r in judged_results if r.judge_scores["overall_score"] < 0.4)
            
            # True success rate (quality-based)
            high_quality = sum(1 for r in judged_results if r.judge_scores["overall_score"] >= 0.7)
            quality_rate = high_quality / len(judged_results)
        else:
            avg_overall = avg_bug_id = avg_explanation = 0.0
            avg_correction = None
            excellent = good = fair = poor = 0
            high_quality = 0
            quality_rate = 0.0
    
    # Count failures
    failures = len([r for r in results if not r.response or len(r.response.strip()) == 0])
    
    # Print summary
    print(f"\n📈 Results Summary:")
    print(f"\n Technical Metrics:")
    print(f"   Responses Generated: {len(results)}/{len(examples)}")
    if failures > 0:
        print(f"   ❌ Failed/Empty:     {failures}/{len(results)} ({failures/len(results):.0%})")
    print(f"   ✅ Has Content:      {with_content}/{len(results)} ({content_rate:.0%})")
    print(f"   Avg Latency:         {avg_latency:.2f}s")
    print(f"   Total Time:          {total_time:.1f}s")
    
    if judge and judged_results:
        print(f"\n Quality Scores (LLM Judge):")
        print(f"   Overall Score:       {avg_overall:.3f}")
        print(f"   Bug Identification:  {avg_bug_id:.3f}")
        print(f"   Explanation Quality: {avg_explanation:.3f}")
        if avg_correction is not None:
            print(f"   Code Correction:     {avg_correction:.3f}")
        
        print(f"\n Quality Distribution:")
        print(f"   🟢 Excellent (≥0.8): {excellent} ({excellent/len(judged_results):.0%})")
        print(f"   🟡 Good (0.6-0.8):   {good} ({good/len(judged_results):.0%})")
        print(f"   🟠 Fair (0.4-0.6):   {fair} ({fair/len(judged_results):.0%})")
        print(f"   🔴 Poor (<0.4):      {poor} ({poor/len(judged_results):.0%})")
        
        print(f"\n Success Rate:")
        print(f"   High Quality (≥0.7): {high_quality}/{len(judged_results)} ({quality_rate:.0%})")
    
    # Save results
    save_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = agent.get_name().replace("/", "-")
    
    output_file = save_dir / f"{name}_{timestamp}.json"
    
    metrics_dict = {
        "technical": {
            "responses_generated": len(results),
            "content_rate": content_rate,
            "avg_latency": avg_latency,
            "total_time": total_time,
        }
    }
    
    if judge and judged_results:
        metrics_dict["quality"] = {
            "overall_score": avg_overall,
            "bug_identification": avg_bug_id,
            "explanation_quality": avg_explanation,
            "code_correction": avg_correction,
            "high_quality_count": high_quality,
            "high_quality_rate": quality_rate,
        }
        metrics_dict["quality_distribution"] = {
            "excellent": excellent,
            "good": good,
            "fair": fair,
            "poor": poor,
        }
    
    with open(output_file, "w") as f:
        json.dump({
            "agent": agent.get_name(),
            "timestamp": timestamp,
            "metrics": metrics_dict,
            "results": [
                {
                    "id": r.id,
                    "prompt": r.prompt,
                    "expected": r.expected,
                    "response": r.response,
                    "has_content": r.has_content,
                    "latency": r.latency,
                    "judge_scores": r.judge_scores,
                }
                for r in results
            ]
        }, f, indent=2)
    
    print(f"\n💾 Saved: {output_file}\n")

