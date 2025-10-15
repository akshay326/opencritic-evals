#!/usr/bin/env python3
"""Run evaluations on agents."""

import argparse
import os
import sys

from dotenv import load_dotenv

from agents import LangGraphAgent, OpenAIAgent
from data import load_dataset
from evaluators import evaluate

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Evaluate agents on OpenCriticGPT")
    parser.add_argument("--model", action="append", help="OpenAI model(s) to test")
    parser.add_argument("--langgraph-url", help="LangGraph agent URL")
    parser.add_argument(
        "--assistant-id",
        help="LangGraph assistant ID (optional, will auto-discover if not provided)",
    )
    parser.add_argument("--num", type=int, default=10, help="Number of examples (default: 10)")
    args = parser.parse_args()
    
    # Load data
    print(f"📦 Loading {args.num} examples...")
    examples = load_dataset(num_examples=args.num)
    
    # Create agents
    agents = []
    
    if args.langgraph_url:
        agents.append(
            LangGraphAgent(
                base_url=args.langgraph_url,
                api_key=os.getenv("LANGGRAPH_API_KEY"),
                assistant_id=args.assistant_id,
            )
        )
    
    if args.model:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("❌ OPENAI_API_KEY not set")
            sys.exit(1)
        
        for model in args.model:
            agents.append(OpenAIAgent(model=model, api_key=api_key))
    
    if not agents:
        # Default: gpt-5-mini
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("❌ OPENAI_API_KEY not set")
            sys.exit(1)
        agents.append(OpenAIAgent(model="gpt-5-mini", api_key=api_key))
    
    # Run evaluations
    for agent in agents:
        evaluate(agent, examples)
    
    print("✅ Done!")


if __name__ == "__main__":
    main()
