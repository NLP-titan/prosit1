#!/usr/bin/env python3
"""
Text Generation with Different Sampling Strategies for Twi N-gram Models.

Compares generation across:
- N-gram orders: 2, 3, 4
- Smoothing: Modified Kneser-Ney (KenLM)
- Sampling: Greedy, Multinomial, Top-k, Top-p (nucleus)

Usage:
    python generate_samples.py --prompt "me pɛ"
    python generate_samples.py --prompt "ɛyɛ" --num_samples 5
"""

import argparse
import json
import os
import re
import random
import numpy as np
from collections import Counter
from typing import List, Dict

# Set seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Special tokens
NUM_TOKEN = "<NUM>"

# =============================================================================
# Sampling Functions
# =============================================================================

def sample_greedy(probs: np.ndarray) -> int:
    """Greedy sampling: pick the most probable token."""
    return int(np.argmax(probs))


def sample_multinomial(probs: np.ndarray, temperature: float = 1.0) -> int:
    """Multinomial sampling from the full distribution."""
    if temperature != 1.0:
        log_probs = np.log(probs + 1e-10)
        log_probs = log_probs / temperature
        probs = np.exp(log_probs)
        probs = probs / probs.sum()

    return int(np.random.choice(len(probs), p=probs))


def sample_top_k(probs: np.ndarray, k: int = 10, temperature: float = 1.0) -> int:
    """Top-k sampling: sample from the k most probable tokens."""
    top_k_indices = np.argsort(probs)[-k:]
    top_k_probs = probs[top_k_indices]

    if temperature != 1.0:
        log_probs = np.log(top_k_probs + 1e-10)
        log_probs = log_probs / temperature
        top_k_probs = np.exp(log_probs)

    top_k_probs = top_k_probs / top_k_probs.sum()

    idx = np.random.choice(len(top_k_indices), p=top_k_probs)
    return int(top_k_indices[idx])


def sample_top_p(probs: np.ndarray, p: float = 0.9, temperature: float = 1.0) -> int:
    """Top-p (nucleus) sampling: sample from smallest set with cumulative prob >= p."""
    sorted_indices = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_indices]

    cumsum = np.cumsum(sorted_probs)
    cutoff_idx = np.searchsorted(cumsum, p) + 1

    top_p_indices = sorted_indices[:cutoff_idx]
    top_p_probs = sorted_probs[:cutoff_idx]

    if temperature != 1.0:
        log_probs = np.log(top_p_probs + 1e-10)
        log_probs = log_probs / temperature
        top_p_probs = np.exp(log_probs)

    top_p_probs = top_p_probs / top_p_probs.sum()

    idx = np.random.choice(len(top_p_indices), p=top_p_probs)
    return int(top_p_indices[idx])


# =============================================================================
# N-gram Generator for Twi
# =============================================================================

class TwiNgramGenerator:
    """Text generator using KenLM n-gram model for Twi."""

    def __init__(self, model_path: str, train_file: str, min_freq: int = 2):
        import kenlm
        self.model = kenlm.Model(model_path)
        self.order = self.model.order

        # Build vocabulary from training data
        self.vocab = self._build_vocab(train_file, min_freq)
        self.token2idx = {t: i for i, t in enumerate(self.vocab)}
        self.idx2token = {i: t for i, t in enumerate(self.vocab)}

    def _normalize_text(self, text: str) -> str:
        """Lowercase and normalize numbers to match preprocessing."""
        text = text.lower()
        text = re.sub(r'\d+(?:\.\d+)?', NUM_TOKEN, text)
        return text

    def _build_vocab(self, train_file: str, min_freq: int) -> List[str]:
        """Build vocabulary from training data."""
        word_counts = Counter()

        with open(train_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = self._normalize_text(line.strip())
                # Twi-aware tokenization (handles ɛ, ɔ)
                line = line.strip().lower()
                tokens = re.findall(r"[\w'ɛɔ]+|[.,!?;:\"\-]", line)
                word_counts.update(tokens)

        vocab = ['<unk>', '<s>', '</s>']
        vocab.extend([w for w, c in word_counts.most_common() if c >= min_freq])
        return vocab

    def get_next_token_probs(self, context: List[str]) -> np.ndarray:
        """Get probability distribution over vocabulary for next token."""
        probs = np.zeros(len(self.vocab))
        context_str = ' '.join(context[-(self.order-1):]) if context else ''

        for idx, token in enumerate(self.vocab):
            if token in ['<unk>', '<s>']:
                probs[idx] = 1e-10
                continue

            test_str = f"{context_str} {token}".strip()
            score = self.model.score(test_str, bos=False, eos=False)
            probs[idx] = 10 ** score

        probs = probs / probs.sum()
        return probs

    def generate(self, prompt: str, max_length: int = 50,
                 sampling: str = "greedy", **kwargs) -> str:
        """Generate text continuation."""
        # Twi-aware tokenization
        tokens = re.findall(r"[\w'ɛɔ]+|[.,!?;:\"\-]", prompt.lower())
        generated = tokens.copy()

        for _ in range(max_length):
            context = generated[-(self.order-1):] if generated else []
            probs = self.get_next_token_probs(context)

            if sampling == "greedy":
                next_idx = sample_greedy(probs)
            elif sampling == "multinomial":
                next_idx = sample_multinomial(probs, kwargs.get('temperature', 1.0))
            elif sampling == "top_k":
                next_idx = sample_top_k(probs, kwargs.get('k', 10), kwargs.get('temperature', 1.0))
            elif sampling == "top_p":
                next_idx = sample_top_p(probs, kwargs.get('p', 0.9), kwargs.get('temperature', 1.0))
            else:
                raise ValueError(f"Unknown sampling: {sampling}")

            next_token = self.idx2token[next_idx]

            if next_token == '</s>':
                break

            generated.append(next_token)

        return ' '.join(generated)


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Generate Twi text with n-gram models")
    parser.add_argument("--prompt", type=str, default="me pɛ",
                        help="Prompt to start generation (Twi)")
    parser.add_argument("--max_length", type=int, default=30,
                        help="Maximum tokens to generate")
    parser.add_argument("--num_samples", type=int, default=3,
                        help="Number of samples per strategy (for non-greedy)")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=10,
                        help="K for top-k sampling")
    parser.add_argument("--top_p", type=float, default=0.9,
                        help="P for top-p (nucleus) sampling")
    parser.add_argument("--ngram_orders", type=int, nargs='+', default=[4],
                        help="N-gram orders to test")
    args = parser.parse_args()

    print("=" * 70)
    print("N-gram Text Generation (Twi)")
    print("=" * 70)
    print(f"Prompt: \"{args.prompt}\"")
    print(f"Max length: {args.max_length}")
    print(f"Temperature: {args.temperature}")
    print(f"Top-k: {args.top_k}, Top-p: {args.top_p}")
    print()

    sampling_strategies = [
        ("greedy", {}),
        ("multinomial", {"temperature": args.temperature}),
        ("top_k", {"k": args.top_k, "temperature": args.temperature}),
        ("top_p", {"p": args.top_p, "temperature": args.temperature}),
    ]

    train_file = "data/twi_train.txt"
    results = {}

    for n in args.ngram_orders:
        model_path = f"models/twi_bpe_{n}gram.arpa"

        if not os.path.exists(model_path):
            print(f"\nSkipping {n}-gram: model not found at {model_path}")
            print("  (Run ngram_experiments.py first)")
            continue

        print("\n" + "-" * 70)
        print(f"{n}-GRAM MODEL (KenLM, Modified KN)")
        print("-" * 70)

        try:
            generator = TwiNgramGenerator(model_path, train_file)
            results[f"{n}gram"] = {}

            for strategy, kwargs in sampling_strategies:
                print(f"\n[{strategy.upper()}]")
                results[f"{n}gram"][strategy] = []

                n_samples = 1 if strategy == "greedy" else args.num_samples
                for i in range(n_samples):
                    text = generator.generate(
                        args.prompt,
                        max_length=args.max_length,
                        sampling=strategy,
                        **kwargs
                    )
                    results[f"{n}gram"][strategy].append(text)
                    print(f"  {i+1}. {text}")

        except Exception as e:
            print(f"  Error: {e}")

    # Save results
    output = {
        "dataset": "Twi",
        "prompt": args.prompt,
        "max_length": args.max_length,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "results": results
    }

    with open("generation_samples.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\n" + "=" * 70)
    print("Results saved to generation_samples.json")


if __name__ == "__main__":
    main()
