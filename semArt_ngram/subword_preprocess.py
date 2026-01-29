#!/usr/bin/env python3
"""
Subword (BPE) tokenization for n-gram experiments.

Uses HuggingFace tokenizers library for BPE.
"""

import re
from typing import List, Tuple, Dict, Set
from pathlib import Path

# Special tokens
UNK_TOKEN = "<UNK>"
NUM_TOKEN = "<NUM>"
SOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"

try:
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import Whitespace
    TOKENIZERS_AVAILABLE = True
except ImportError:
    TOKENIZERS_AVAILABLE = False
    print("Warning: tokenizers library not installed. Run: pip install tokenizers")


def normalize_text(text: str) -> str:
    """Lowercase and normalize numbers."""
    text = text.lower()
    text = re.sub(r'\d+(?:\.\d+)?', NUM_TOKEN, text)
    return text


def train_bpe_tokenizer(
    train_file: str,
    vocab_size: int = 5000,
    save_path: str = "bpe_tokenizer.json"
) -> Tokenizer:
    """Train BPE tokenizer on training data."""
    if not TOKENIZERS_AVAILABLE:
        raise ImportError("tokenizers library required for BPE")

    # Initialize tokenizer
    tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))
    tokenizer.pre_tokenizer = Whitespace()

    # Configure trainer with special tokens
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[UNK_TOKEN, NUM_TOKEN, SOS_TOKEN, EOS_TOKEN],
        show_progress=True
    )

    # Preprocess file for training (normalize first)
    temp_file = "temp_bpe_train.txt"
    with open(train_file, 'r', encoding='utf-8') as f_in:
        with open(temp_file, 'w', encoding='utf-8') as f_out:
            for line in f_in:
                f_out.write(normalize_text(line.strip()) + '\n')

    # Train
    tokenizer.train([temp_file], trainer)

    # Save
    tokenizer.save(save_path)

    # Cleanup
    Path(temp_file).unlink()

    return tokenizer


def load_bpe_tokenizer(path: str = "bpe_tokenizer.json") -> Tokenizer:
    """Load a trained BPE tokenizer."""
    if not TOKENIZERS_AVAILABLE:
        raise ImportError("tokenizers library required for BPE")
    return Tokenizer.from_file(path)


def tokenize_bpe(text: str, tokenizer: Tokenizer) -> List[str]:
    """Tokenize text using BPE tokenizer."""
    normalized = normalize_text(text)
    encoding = tokenizer.encode(normalized)
    return encoding.tokens


def add_sentence_boundaries(tokens: List[str], n: int = 3) -> List[str]:
    """Add start/end sentence tokens."""
    return [SOS_TOKEN] * (n - 1) + tokens + [EOS_TOKEN]


def preprocess_corpus_bpe(
    filepath: str,
    tokenizer: Tokenizer,
    n: int = 3
) -> Tuple[List[List[str]], Dict]:
    """
    Preprocess corpus using BPE tokenization.

    Args:
        filepath: Path to text file
        tokenizer: Trained BPE tokenizer
        n: N-gram order

    Returns:
        sentences: List of tokenized sentences with boundaries
        stats: Dictionary with statistics
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    # Tokenize with BPE
    tokenized = [tokenize_bpe(line, tokenizer) for line in lines]

    # Add sentence boundaries
    sentences = [add_sentence_boundaries(sent, n) for sent in tokenized]

    # Compute statistics
    all_tokens = [t for sent in sentences for t in sent
                  if t not in [SOS_TOKEN, EOS_TOKEN]]
    unk_count = sum(1 for t in all_tokens if t == UNK_TOKEN)

    stats = {
        'num_sentences': len(sentences),
        'num_tokens': len(all_tokens),
        'vocab_size': tokenizer.get_vocab_size(),
        'unk_count': unk_count,
        'unk_rate': unk_count / len(all_tokens) if all_tokens else 0,
        'tokenizer_type': 'BPE',
        'ngram_order': n
    }

    return sentences, stats


if __name__ == "__main__":
    if not TOKENIZERS_AVAILABLE:
        print("Please install tokenizers: pip install tokenizers")
        exit(1)

    print("Training BPE tokenizer...")
    tokenizer = train_bpe_tokenizer(
        'data/semart_form_train_split.txt',
        vocab_size=5000,
        save_path='bpe_tokenizer.json'
    )

    print("\n=== BPE Tokenizer Statistics ===")
    print(f"Vocab size: {tokenizer.get_vocab_size()}")

    # Test preprocessing
    sentences, stats = preprocess_corpus_bpe(
        'data/semart_form_train_split.txt',
        tokenizer,
        n=3
    )

    print("\n=== Preprocessing Statistics (Train, BPE) ===")
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    print(f"\nSample BPE tokenized sentence:")
    print(sentences[0][:20], "...")
