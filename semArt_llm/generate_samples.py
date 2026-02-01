#!/usr/bin/env python3
"""
Text Generation with Different Sampling Strategies.

Compares generation quality across:
- Models: N-gram (KenLM), Transformer (from scratch)
- Sampling: Greedy, Multinomial, Top-k, Top-p (nucleus)

Usage:
    python generate_samples.py --prompt "the painting shows"
    python generate_samples.py --prompt "the painting shows" --num_samples 5
"""

import argparse
import json
import math
import random
import re
import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import Counter

# Set seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# =============================================================================
# Sampling Functions
# =============================================================================

def sample_greedy(probs: np.ndarray) -> int:
    """Greedy sampling: pick the most probable token."""
    return int(np.argmax(probs))


def sample_multinomial(probs: np.ndarray, temperature: float = 1.0) -> int:
    """Multinomial sampling from the full distribution."""
    if temperature != 1.0:
        # Apply temperature
        log_probs = np.log(probs + 1e-10)
        log_probs = log_probs / temperature
        probs = np.exp(log_probs)
        probs = probs / probs.sum()

    return int(np.random.choice(len(probs), p=probs))


def sample_top_k(probs: np.ndarray, k: int = 10, temperature: float = 1.0) -> int:
    """Top-k sampling: sample from the k most probable tokens."""
    # Get top-k indices
    top_k_indices = np.argsort(probs)[-k:]
    top_k_probs = probs[top_k_indices]

    # Apply temperature
    if temperature != 1.0:
        log_probs = np.log(top_k_probs + 1e-10)
        log_probs = log_probs / temperature
        top_k_probs = np.exp(log_probs)

    # Renormalize
    top_k_probs = top_k_probs / top_k_probs.sum()

    # Sample
    idx = np.random.choice(len(top_k_indices), p=top_k_probs)
    return int(top_k_indices[idx])


def sample_top_p(probs: np.ndarray, p: float = 0.9, temperature: float = 1.0) -> int:
    """Top-p (nucleus) sampling: sample from smallest set with cumulative prob >= p."""
    # Sort by probability descending
    sorted_indices = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_indices]

    # Find cutoff
    cumsum = np.cumsum(sorted_probs)
    cutoff_idx = np.searchsorted(cumsum, p) + 1

    # Keep tokens up to cutoff
    top_p_indices = sorted_indices[:cutoff_idx]
    top_p_probs = sorted_probs[:cutoff_idx]

    # Apply temperature
    if temperature != 1.0:
        log_probs = np.log(top_p_probs + 1e-10)
        log_probs = log_probs / temperature
        top_p_probs = np.exp(log_probs)

    # Renormalize
    top_p_probs = top_p_probs / top_p_probs.sum()

    # Sample
    idx = np.random.choice(len(top_p_indices), p=top_p_probs)
    return int(top_p_indices[idx])


# =============================================================================
# N-gram Generator
# =============================================================================

class NgramGenerator:
    """Text generator using KenLM n-gram model."""

    def __init__(self, model_path: str, vocab_path: str = None):
        import kenlm
        self.model = kenlm.Model(model_path)
        self.order = self.model.order

        # Build vocabulary from the model
        # KenLM doesn't expose vocab directly, so we need to load it separately
        self.vocab = self._load_vocab(vocab_path) if vocab_path else self._build_default_vocab()
        self.token2idx = {t: i for i, t in enumerate(self.vocab)}
        self.idx2token = {i: t for i, t in enumerate(self.vocab)}

    def _load_vocab(self, vocab_path: str) -> List[str]:
        """Load vocabulary from file."""
        with open(vocab_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]

    def _build_default_vocab(self) -> List[str]:
        """Build vocabulary from training data."""
        vocab_file = "../semArt_ngram/semart_form_train_split.txt"
        word_counts = Counter()

        with open(vocab_file, 'r', encoding='utf-8') as f:
            for line in f:
                tokens = re.findall(r"[\w']+|[.,!?;:\"\-]", line.strip().lower())
                word_counts.update(tokens)

        # Keep words with freq >= 2
        vocab = ['<unk>', '<s>', '</s>']
        vocab.extend([w for w, c in word_counts.most_common() if c >= 2])
        return vocab

    def get_next_token_probs(self, context: List[str]) -> np.ndarray:
        """Get probability distribution over vocabulary for next token."""
        probs = np.zeros(len(self.vocab))
        context_str = ' '.join(context[-(self.order-1):]) if context else ''

        for idx, token in enumerate(self.vocab):
            if token in ['<unk>', '<s>']:
                probs[idx] = 1e-10
                continue

            # Get score from KenLM (log10 probability)
            test_str = f"{context_str} {token}".strip()
            score = self.model.score(test_str, bos=False, eos=False)

            # Convert log10 to probability
            probs[idx] = 10 ** score

        # Normalize
        probs = probs / probs.sum()
        return probs

    def generate(self, prompt: str, max_length: int = 50,
                 sampling: str = "greedy", **kwargs) -> str:
        """Generate text continuation."""
        # Tokenize prompt
        tokens = re.findall(r"[\w']+|[.,!?;:\"\-]", prompt.lower())
        generated = tokens.copy()

        for _ in range(max_length):
            # Get context
            context = generated[-(self.order-1):] if generated else []

            # Get next token probabilities
            probs = self.get_next_token_probs(context)

            # Sample next token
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

            # Stop if EOS
            if next_token == '</s>':
                break

            generated.append(next_token)

        return ' '.join(generated)


# =============================================================================
# Transformer Generator
# =============================================================================

class TransformerGenerator:
    """Text generator using trained Transformer LM."""

    def __init__(self, model_path: str, tokenization: str = "word"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenization = tokenization

        # Import model class
        from train_transformer_scratch import (
            TransformerLM, WordVocabulary, BPEVocabulary,
            EMBED_DIM, NUM_HEADS, NUM_LAYERS, FFN_DIM, DROPOUT, MAX_SEQ_LEN,
            BOS_TOKEN, EOS_TOKEN, load_and_tokenize_word
        )

        self.BOS_TOKEN = BOS_TOKEN
        self.EOS_TOKEN = EOS_TOKEN

        # Load vocabulary
        train_file = "../semArt_ngram/semart_form_train_split.txt"

        if tokenization == "word":
            train_sents = load_and_tokenize_word(train_file)
            self.vocab = WordVocabulary(min_freq=2)
            self.vocab.build(train_sents)
        else:
            self.vocab = BPEVocabulary(vocab_size=5000)
            self.vocab.build(train_file)

        # Load model
        self.model = TransformerLM(
            vocab_size=len(self.vocab),
            embed_dim=EMBED_DIM,
            num_heads=NUM_HEADS,
            num_layers=NUM_LAYERS,
            ffn_dim=FFN_DIM,
            dropout=DROPOUT,
            max_seq_len=MAX_SEQ_LEN,
            pad_idx=self.vocab.pad_idx
        ).to(self.device)

        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def tokenize(self, text: str) -> List[int]:
        """Tokenize text to indices."""
        if self.tokenization == "word":
            tokens = re.findall(r"[\w']+|[.,!?;:\"\-]", text.lower())
            tokens = [self.BOS_TOKEN] + tokens
            return self.vocab.encode(tokens)
        else:
            ids = [self.vocab.bos_idx] + self.vocab.encode(text)
            return ids

    def decode(self, indices: List[int]) -> str:
        """Decode indices to text."""
        if self.tokenization == "word":
            tokens = self.vocab.decode(indices)
            # Remove special tokens
            tokens = [t for t in tokens if t not in [self.BOS_TOKEN, self.EOS_TOKEN, '<PAD>', '<UNK>']]
            return ' '.join(tokens)
        else:
            return self.vocab.decode(indices)

    def get_next_token_probs(self, input_ids: List[int]) -> np.ndarray:
        """Get probability distribution over vocabulary for next token."""
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits = self.model(input_tensor)
            # Get last position logits
            next_logits = logits[0, -1, :]
            probs = torch.softmax(next_logits, dim=-1).cpu().numpy()

        return probs

    def generate(self, prompt: str, max_length: int = 50,
                 sampling: str = "greedy", **kwargs) -> str:
        """Generate text continuation."""
        input_ids = self.tokenize(prompt)

        for _ in range(max_length):
            # Get next token probabilities
            probs = self.get_next_token_probs(input_ids)

            # Sample next token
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

            # Stop if EOS
            if next_idx == self.vocab.eos_idx:
                break

            input_ids.append(next_idx)

        return self.decode(input_ids)


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Generate text with different sampling strategies")
    parser.add_argument("--prompt", type=str, default="the painting shows",
                        help="Prompt to start generation")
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
    parser.add_argument("--models", type=str, nargs='+',
                        default=["ngram", "transformer_word", "transformer_bpe"],
                        help="Models to use")
    args = parser.parse_args()

    print("=" * 70)
    print("Text Generation Comparison")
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

    results = {}

    # N-gram model
    if "ngram" in args.models:
        print("-" * 70)
        print("N-GRAM MODEL (KenLM, 4-gram, Modified KN)")
        print("-" * 70)

        try:
            ngram_model_path = "../semArt_ngram/models/word_4gram.arpa"
            ngram_gen = NgramGenerator(ngram_model_path)
            results["ngram"] = {}

            for strategy, kwargs in sampling_strategies:
                print(f"\n[{strategy.upper()}]")
                results["ngram"][strategy] = []

                n_samples = 1 if strategy == "greedy" else args.num_samples
                for i in range(n_samples):
                    text = ngram_gen.generate(
                        args.prompt,
                        max_length=args.max_length,
                        sampling=strategy,
                        **kwargs
                    )
                    results["ngram"][strategy].append(text)
                    print(f"  {i+1}. {text}")

        except Exception as e:
            print(f"  Error loading n-gram model: {e}")
            print("  (Make sure to run ngram_experiments.py first)")

    # Transformer (word)
    if "transformer_word" in args.models:
        print("\n" + "-" * 70)
        print("TRANSFORMER (from scratch, word tokenization)")
        print("-" * 70)

        try:
            transformer_word = TransformerGenerator(
                "transformer_lm_word_best.pt",
                tokenization="word"
            )
            results["transformer_word"] = {}

            for strategy, kwargs in sampling_strategies:
                print(f"\n[{strategy.upper()}]")
                results["transformer_word"][strategy] = []

                n_samples = 1 if strategy == "greedy" else args.num_samples
                for i in range(n_samples):
                    text = transformer_word.generate(
                        args.prompt,
                        max_length=args.max_length,
                        sampling=strategy,
                        **kwargs
                    )
                    results["transformer_word"][strategy].append(text)
                    print(f"  {i+1}. {text}")

        except Exception as e:
            print(f"  Error loading Transformer (word) model: {e}")
            print("  (Make sure to run train_transformer_scratch.py first)")

    # Transformer (BPE)
    if "transformer_bpe" in args.models:
        print("\n" + "-" * 70)
        print("TRANSFORMER (from scratch, BPE tokenization)")
        print("-" * 70)

        try:
            transformer_bpe = TransformerGenerator(
                "transformer_lm_bpe_best.pt",
                tokenization="bpe"
            )
            results["transformer_bpe"] = {}

            for strategy, kwargs in sampling_strategies:
                print(f"\n[{strategy.upper()}]")
                results["transformer_bpe"][strategy] = []

                n_samples = 1 if strategy == "greedy" else args.num_samples
                for i in range(n_samples):
                    text = transformer_bpe.generate(
                        args.prompt,
                        max_length=args.max_length,
                        sampling=strategy,
                        **kwargs
                    )
                    results["transformer_bpe"][strategy].append(text)
                    print(f"  {i+1}. {text}")

        except Exception as e:
            print(f"  Error loading Transformer (BPE) model: {e}")
            print("  (Make sure to run train_transformer_scratch.py --tokenization bpe first)")

    # Save results
    output = {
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
