#!/usr/bin/env python3
"""
Preprocessing module for n-gram language model experiments.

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
SOS_TOKEN = "<s>"  # Start of sentence
EOS_TOKEN = "</s>"  # End of sentence


def normalize_text(text: str) -> str:
    """Lowercase and normalize numbers."""
    text = text.lower()
    text = re.sub(r'\d+(?:\.\d+)?', NUM_TOKEN, text)
    return text


def tokenize_word(text: str) -> List[str]:
    """Simple word tokenization using regex."""
    # Split on whitespace and punctuation, keeping punctuation as tokens
    tokens = re.findall(r"<NUM>|[\w']+|[.,!?;:\"'()\-]", text)
    return tokens


def build_vocabulary(sentences: List[List[str]], min_freq: int = 2) -> Set[str]:
    """Build vocabulary from tokenized sentences with frequency threshold."""
    counter = Counter()
    for sent in sentences:
        counter.update(sent)

    vocab = {word for word, count in counter.items() if count >= min_freq}
    vocab.add(UNK_TOKEN)  # Always include UNK
    vocab.add(NUM_TOKEN)  # Always include NUM
    vocab.add(SOS_TOKEN)  # Always include SOS
    vocab.add(EOS_TOKEN)  # Always include EOS
    return vocab


def apply_unk(tokens: List[str], vocab: Set[str]) -> List[str]:
    """Replace out-of-vocabulary tokens with UNK."""
    return [t if t in vocab else UNK_TOKEN for t in tokens]


def add_sentence_boundaries(tokens: List[str], n: int = 3) -> List[str]:
    """Add start/end sentence tokens. Add (n-1) start tokens for n-gram context."""
    return [SOS_TOKEN] * (n - 1) + tokens + [EOS_TOKEN]


def preprocess_corpus(
    filepath: str,
    vocab: Set[str] = None,
    min_freq: int = 2,
    n: int = 3,
    build_vocab_mode: bool = False
) -> Tuple[List[List[str]], Set[str], Dict]:
    """
    Full preprocessing pipeline.

    Args:
        filepath: Path to text file (one sentence per line)
        vocab: Pre-built vocabulary (for dev/test). If None, builds from data.
        min_freq: Minimum frequency for vocabulary (only used if vocab is None)
        n: N-gram order (determines number of <s> tokens)
        build_vocab_mode: If True, builds vocabulary from this corpus

    Returns:
        sentences: List of tokenized sentences with boundaries
        vocab: Vocabulary set
        stats: Dictionary with preprocessing statistics
    """
    # Read and normalize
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


def get_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    """Extract n-grams from a token list."""
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


if __name__ == "__main__":
    # Test preprocessing
    train_sents, vocab, stats = preprocess_corpus(
        'data/semart_form_train_split.txt',
        min_freq=2,
        n=3,
        build_vocab_mode=True
    )

    print("=== Preprocessing Statistics (Train) ===")
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    print(f"\nSample preprocessed sentence:")
    print(train_sents[0][:15], "...")
