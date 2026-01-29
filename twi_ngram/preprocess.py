#!/usr/bin/env python3
"""
Preprocessing module for Twi n-gram language model experiments.

Configurations:
- Lowercase: True
- Number normalization: <NUM>
- UNK threshold: 2 (words appearing < 2 times → <UNK>)
- Sentence boundaries: <s>, </s>
"""

import re
from collections import Counter
from typing import List, Tuple, Dict, Set

# Special tokens
UNK_TOKEN = "<UNK>"
NUM_TOKEN = "<NUM>"
SOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"


def normalize_text(text: str) -> str:
    """Lowercase and normalize numbers."""
    text = text.lower()
    text = re.sub(r'\d+(?:\.\d+)?', NUM_TOKEN, text)
    return text


def tokenize_word(text: str) -> List[str]:
    """Simple word tokenization - split on whitespace and punctuation."""
    # Keep Twi special characters (ɛ, ɔ, etc.)
    tokens = re.findall(r"<NUM>|[\w'ɛɔƐƆ]+|[.,!?;:\"'()\-]", text, re.UNICODE)
    return tokens


def build_vocabulary(sentences: List[List[str]], min_freq: int = 2) -> Set[str]:
    """Build vocabulary from tokenized sentences with frequency threshold."""
    counter = Counter()
    for sent in sentences:
        counter.update(sent)

    vocab = {word for word, count in counter.items() if count >= min_freq}
    vocab.add(UNK_TOKEN)
    vocab.add(NUM_TOKEN)
    vocab.add(SOS_TOKEN)
    vocab.add(EOS_TOKEN)
    return vocab


def apply_unk(tokens: List[str], vocab: Set[str]) -> List[str]:
    """Replace out-of-vocabulary tokens with UNK."""
    return [t if t in vocab else UNK_TOKEN for t in tokens]


def add_sentence_boundaries(tokens: List[str], n: int = 3) -> List[str]:
    """Add start/end sentence tokens."""
    return [SOS_TOKEN] * (n - 1) + tokens + [EOS_TOKEN]


def preprocess_corpus(
    filepath: str,
    vocab: Set[str] = None,
    min_freq: int = 2,
    n: int = 3,
    build_vocab_mode: bool = False
) -> Tuple[List[List[str]], Set[str], Dict]:
    """
    Full preprocessing pipeline for Twi data.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    # Tokenize
    tokenized = [tokenize_word(normalize_text(line)) for line in lines]

    # Build or use vocabulary
    if build_vocab_mode or vocab is None:
        vocab = build_vocabulary(tokenized, min_freq)

    # Apply UNK
    tokenized_unk = [apply_unk(sent, vocab) for sent in tokenized]

    # Add sentence boundaries
    sentences = [add_sentence_boundaries(sent, n) for sent in tokenized_unk]

    # Compute statistics
    all_tokens = [t for sent in tokenized_unk for t in sent]
    unk_count = sum(1 for t in all_tokens if t == UNK_TOKEN)

    stats = {
        'num_sentences': len(sentences),
        'num_tokens': len(all_tokens),
        'vocab_size': len(vocab),
        'unk_count': unk_count,
        'unk_rate': unk_count / len(all_tokens) if all_tokens else 0,
        'min_freq': min_freq,
        'ngram_order': n
    }

    return sentences, vocab, stats


if __name__ == "__main__":
    train_sents, vocab, stats = preprocess_corpus(
        'data/twi_train.txt',
        min_freq=2,
        n=3,
        build_vocab_mode=True
    )

    print("=== Twi Preprocessing Statistics (Train) ===")
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    print(f"\nSample preprocessed sentence:")
    print(train_sents[0][:15], "...")
