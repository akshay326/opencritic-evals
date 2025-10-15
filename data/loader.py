"""Dataset loader for OpenCriticGPT dataset."""

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd


@dataclass
class Example:
    """A single evaluation example."""
    
    id: str
    prompt: str
    expected: str


def load_dataset(num_examples: int = 10) -> List[Example]:
    """Load dataset from HuggingFace.
    
    Args:
        num_examples: Number of examples to load
        
    Returns:
        List of Example objects
    """
    path = "hf://datasets/Vezora/Open-Critic-GPT/Open-Critic-GPT.jsonl"
    df = pd.read_json(path, lines=True).head(num_examples)
    
    examples = []
    for idx, row in df.iterrows():
        examples.append(Example(
            id=str(idx),
            prompt=row.get("Human", ""),
            expected=row.get("Assistant", "")
        ))
    
    return examples

