#!/bin/bash
# Quick start script for Seer evaluation suite

set -e

echo "🚀 Seer Evaluation Suite - Quick Start"
echo "======================================"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📚 Installing dependencies..."
pip install -q --upgrade pip
pip install -q -e .

echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "  1. export OPENAI_API_KEY=your_key_here"
echo "  2. python run_tests.py --model gpt-5-nano --num 10"
echo ""

