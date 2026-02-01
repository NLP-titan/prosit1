#!/usr/bin/env python3
"""
Generate sentences for human evaluation of SemArt n-gram models.

Compares different sampling strategies:
- Greedy, Multinomial, Top-k, Top-p

Takes prompts from test set, generates continuations, and outputs
to a CSV file for human evaluators to score on a Likert scale.

Usage:
    python generate_samples_for_human.py
    python generate_samples_for_human.py --num_prompts 20 --prompt_words 3
"""

import argparse
import csv
import json
import os
import re
import random
import numpy as np
from collections import Counter
from typing import List, Dict, Tuple
from datetime import datetime

# Special tokens
NUM_TOKEN = "<NUM>"

# Set seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)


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
    """Top-p (nucleus) sampling."""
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
# N-gram Generator for SemArt
# =============================================================================

class SemArtNgramGenerator:
    """Text generator using KenLM n-gram model for SemArt (English art descriptions)."""

    def __init__(self, model_path: str, train_file: str, min_freq: int = 2):
        import kenlm
        self.model = kenlm.Model(model_path)
        self.order = self.model.order
        self.model_path = model_path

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
                tokens = re.findall(r"<NUM>|[\w']+|[.,!?;:\"\-]", line)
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

    def generate(self, prompt: str, max_length: int = 20,
                 sampling: str = "greedy", temperature: float = 1.0,
                 top_k: int = 10, top_p: float = 0.9) -> str:
        """Generate text continuation using specified sampling strategy."""
        normalized_prompt = self._normalize_text(prompt)
        tokens = re.findall(r"<NUM>|[\w']+|[.,!?;:\"\-]", normalized_prompt)
        generated = tokens.copy()

        for _ in range(max_length):
            context = generated[-(self.order-1):] if generated else []
            probs = self.get_next_token_probs(context)

            if sampling == "greedy":
                next_idx = sample_greedy(probs)
            elif sampling == "multinomial":
                next_idx = sample_multinomial(probs, temperature=temperature)
            elif sampling == "top_k":
                next_idx = sample_top_k(probs, k=top_k, temperature=temperature)
            elif sampling == "top_p":
                next_idx = sample_top_p(probs, p=top_p, temperature=temperature)
            else:
                raise ValueError(f"Unknown sampling: {sampling}")

            next_token = self.idx2token[next_idx]

            if next_token == '</s>':
                break

            generated.append(next_token)

        return ' '.join(generated)


def load_test_prompts(test_file: str, num_prompts: int, prompt_words: int) -> List[Tuple[str, str]]:
    """Load prompts from test set.

    Returns list of (prompt, full_sentence) tuples.
    """
    prompts = []

    with open(test_file, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    # Shuffle and select
    random.shuffle(lines)

    for line in lines:
        tokens = re.findall(r"[\w']+|[.,!?;:\"\-]", line.lower())

        # Need at least prompt_words + 2 tokens to have a meaningful prompt and continuation
        if len(tokens) >= prompt_words + 2:
            prompt = ' '.join(tokens[:prompt_words])
            prompts.append((prompt, line))

            if len(prompts) >= num_prompts:
                break

    return prompts


def main():
    parser = argparse.ArgumentParser(description="Generate SemArt sentences for human evaluation")
    parser.add_argument("--num_prompts", type=int, default=20,
                        help="Number of prompts to use")
    parser.add_argument("--prompt_words", type=int, default=4,
                        help="Number of words to use as prompt from each test sentence")
    parser.add_argument("--max_length", type=int, default=100,
                        help="Maximum tokens to generate after prompt")
    parser.add_argument("--top_k", type=int, default=10,
                        help="K value for top-k sampling")
    parser.add_argument("--top_p", type=float, default=0.9,
                        help="P value for top-p sampling")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Sampling temperature (for non-greedy methods)")
    parser.add_argument("--ngram_order", type=int, default=4,
                        help="N-gram order to use")
    parser.add_argument("--model_type", type=str, default="word", choices=["word", "bpe"],
                        help="Model type: word or bpe")
    parser.add_argument("--output", type=str, default="human_eval_sentences.csv",
                        help="Output CSV file")
    args = parser.parse_args()

    print("=" * 70)
    print("Generating SemArt Sentences for Human Evaluation")
    print("=" * 70)
    print(f"Number of prompts: {args.num_prompts}")
    print(f"Prompt words: {args.prompt_words}")
    print(f"Max generation length: {args.max_length}")
    print(f"N-gram order: {args.ngram_order}")
    print(f"Temperature: {args.temperature}, Top-k: {args.top_k}, Top-p: {args.top_p}")
    print()

    # Define sampling strategies to compare
    sampling_strategies = [
        ("greedy", {}),
        ("multinomial", {"temperature": args.temperature}),
        ("top_k", {"top_k": args.top_k, "temperature": args.temperature}),
        ("top_p", {"top_p": args.top_p, "temperature": args.temperature}),
    ]

    # Load prompts from test set
    test_file = "data/semart_form_test.txt"
    train_file = "data/semart_form_train_split.txt"

    print("Loading prompts from test set...")
    prompts = load_test_prompts(test_file, args.num_prompts, args.prompt_words)
    print(f"  Loaded {len(prompts)} prompts")

    # Load model
    model_path = f"models/{args.model_type}_{args.ngram_order}gram.arpa"
    if not os.path.exists(model_path):
        print(f"\nModel not found at {model_path}")
        print("Run ngram_experiments.py first.")
        return

    print(f"Loading {args.ngram_order}-gram model...")
    generator = SemArtNgramGenerator(model_path, train_file)

    # Generate sentences
    print("\nGenerating sentences...")
    print(f"  {len(prompts)} prompts x {len(sampling_strategies)} sampling methods = {len(prompts) * len(sampling_strategies)} total samples")

    all_samples = []

    for prompt_id, (prompt, original) in enumerate(prompts, 1):
        print(f"  Prompt {prompt_id}/{len(prompts)}: \"{prompt}...\"")

        for sampling_name, sampling_kwargs in sampling_strategies:
            generated = generator.generate(
                prompt,
                max_length=args.max_length,
                sampling=sampling_name,
                **sampling_kwargs
            )
            all_samples.append({
                'prompt_id': prompt_id,
                'prompt': prompt,
                'original': original,
                'sampling': sampling_name,
                'generated': generated
            })

    # Shuffle samples so evaluators don't see sampling method patterns
    random.shuffle(all_samples)

    # Assign evaluation IDs
    for i, sample in enumerate(all_samples, 1):
        sample['eval_id'] = i

    # Write to CSV for evaluators
    print(f"\nWriting {len(all_samples)} samples to {args.output}...")

    with open(args.output, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        # Header
        writer.writerow([
            'Eval_ID',
            'Generated_Sentence',
            'Fluency (1-5)',
            'Coherence (1-5)',
            'Overall (1-5)',
            'Notes'
        ])

        # Data rows (only show generated text, not sampling method)
        for sample in all_samples:
            writer.writerow([
                sample['eval_id'],
                sample['generated'],
                '',  # Fluency score (to be filled)
                '',  # Coherence score (to be filled)
                '',  # Overall score (to be filled)
                ''   # Notes (optional)
            ])

    # Write answer key (separate file)
    answer_key_file = args.output.replace('.csv', '_answer_key.json')
    print(f"Writing answer key to {answer_key_file}...")

    answer_key = {
        'metadata': {
            'generated_at': datetime.now().isoformat(),
            'dataset': 'SemArt',
            'num_prompts': args.num_prompts,
            'prompt_words': args.prompt_words,
            'max_length': args.max_length,
            'ngram_order': args.ngram_order,
            'model_type': args.model_type,
            'temperature': args.temperature,
            'top_k': args.top_k,
            'top_p': args.top_p,
            'sampling_strategies': ['greedy', 'multinomial', 'top_k', 'top_p']
        },
        'samples': all_samples
    }

    with open(answer_key_file, 'w', encoding='utf-8') as f:
        json.dump(answer_key, f, indent=2, ensure_ascii=False)

    # Write evaluation instructions
    instructions_file = args.output.replace('.csv', '_instructions.txt')
    print(f"Writing instructions to {instructions_file}...")

    with open(instructions_file, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("HUMAN EVALUATION INSTRUCTIONS - SEMART TEXT GENERATION\n")
        f.write("=" * 60 + "\n\n")

        f.write("Thank you for participating in this evaluation!\n\n")

        f.write("TASK:\n")
        f.write("Please read each generated art description sentence and rate it on three criteria.\n\n")

        f.write("RATING SCALE (1-5):\n")
        f.write("  1 = Very Poor\n")
        f.write("  2 = Poor\n")
        f.write("  3 = Acceptable\n")
        f.write("  4 = Good\n")
        f.write("  5 = Excellent\n\n")

        f.write("CRITERIA:\n\n")

        f.write("1. FLUENCY (1-5)\n")
        f.write("   Is the sentence grammatically correct?\n")
        f.write("   Does it read naturally?\n\n")

        f.write("2. COHERENCE (1-5)\n")
        f.write("   Does the sentence make sense?\n")
        f.write("   Is there a logical flow of ideas?\n\n")

        f.write("3. OVERALL (1-5)\n")
        f.write("   Your overall impression of the sentence quality.\n\n")

        f.write("NOTES:\n")
        f.write("- Please rate each sentence independently\n")
        f.write("- Use the Notes column for any comments\n")
        f.write("- If unsure, give your best judgment\n\n")

        f.write(f"Total sentences to evaluate: {len(all_samples)}\n")
        f.write("\nThank you!\n")

    print("\n" + "=" * 70)
    print("DONE!")
    print("=" * 70)
    print(f"\nFiles created:")
    print(f"  1. {args.output} - Give this to evaluators")
    print(f"  2. {instructions_file} - Instructions for evaluators")
    print(f"  3. {answer_key_file} - Answer key (keep this for analysis)")
    print(f"\nTotal samples: {len(all_samples)}")
    print(f"Samples per sampling method: {len(prompts)}")


if __name__ == "__main__":
    main()
 