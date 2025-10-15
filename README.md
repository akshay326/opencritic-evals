# Seer Evaluation Suite

Simple, fast evaluation for coding agents with **LLM-as-Judge** quality assessment.

## Quick Start

```bash
# Setup
./quickstart.sh

# Set API key
export OPENAI_API_KEY=your_key_here

# Run evaluation with LLM judge
python run_tests.py --model gpt-5 --num 5
```

## Usage

```bash
# Single model
python run_tests.py --model gpt-5-mini --num 10

# Compare multiple models
python run_tests.py --model gpt-5 --model gpt-5-mini --model gpt-5-nano --num 20

# Evaluate your LangGraph agent (auto-discovers assistant_id)
export LANGGRAPH_API_KEY=your_langsmith_api_key
python run_tests.py --langgraph-url https://your-deployment.us.langgraph.app --num 10

# Or specify assistant_id explicitly
python run_tests.py --langgraph-url https://your-deployment.us.langgraph.app --assistant-id agent --num 10
```

## What It Does

1. **Loads examples** from [OpenCriticGPT](https://huggingface.co/datasets/Vezora/Open-Critic-GPT)
2. **Runs agent** on each code review task
3. **Evaluates quality** using GPT-5 as a judge across multiple dimensions:
   - **Bug Identification**: Did it find the right issues?
   - **Explanation Quality**: How well did it explain the problems?
   - **Code Correction**: Are the fixes accurate?
4. **Reports results** with clear quality tiers and success rates

## Evaluation Metrics

### Technical Metrics
- Response success rate (did the agent respond?)
- Average latency per example
- Content quality (non-empty, meaningful responses)

### Quality Metrics (LLM Judge)
- **Overall Score** (0.0-1.0): Average across all dimensions
- **Bug Identification** (0.0-1.0): Accuracy in finding issues
- **Explanation Quality** (0.0-1.0): Clarity and correctness of explanations
- **Code Correction** (0.0-1.0): Quality of provided fixes

### Quality Tiers
- 🟢 **Excellent** (≥0.8): High-quality responses
- 🟡 **Good** (0.6-0.8): Solid responses with minor issues
- 🟠 **Fair** (0.4-0.6): Partial success
- 🔴 **Poor** (<0.4): Significant problems

### Success Rate
**High Quality Rate** = responses with overall score ≥ 0.7

## Results

Results are saved to `./results/` with:
- Technical metrics (latency, content rate)
- Quality scores per dimension
- Quality distribution (excellent/good/fair/poor)
- Per-example judge scores and reasoning

## LangGraph Cloud API

This tool uses the standard LangGraph Cloud API:

1. **Authentication**: `X-Api-Key` header with your LangSmith API key
2. **Discover assistants**: `POST /assistants/search` (auto-discovery)
3. **Create thread**: `POST /threads` (for conversation state)
4. **Run agent**: `POST /threads/{thread_id}/runs/wait` (blocking invoke)

For details, check your deployment's interactive docs at `https://your-deployment.us.langgraph.app/docs`

## Architecture

```
agents/        - OpenAI and LangGraph implementations
data/          - Dataset loader
evaluators/    - Evaluation logic
run_tests.py   - CLI entry point
```

Keep it simple. Focus on iteration speed.
