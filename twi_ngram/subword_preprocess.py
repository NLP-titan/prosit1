#!/usr/bin/env python3
"""
Subword (BPE) tokenization for Twi n-gram experiments.
"""

import re
from typing import List, Tuple, Dict
from pathlib import Path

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
    print("Warning: tokenizers library not installed.")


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

    tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[UNK_TOKEN, NUM_TOKEN, SOS_TOKEN, EOS_TOKEN],
        show_progress=True
    )

    # Preprocess file for training
    temp_file = "temp_bpe_train.txt"
    with open(train_file, 'r', encoding='utf-8') as f_in:
        with open(temp_file, 'w', encoding='utf-8') as f_out:
            for line in f_in:
                f_out.write(normalize_text(line.strip()) + '\n')

    tokenizer.train([temp_file], trainer)
    tokenizer.save(save_path)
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
    """Preprocess corpus using BPE tokenization."""
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    tokenized = [tokenize_bpe(line, tokenizer) for line in lines]
    sentences = [add_sentence_boundaries(sent, n) for sent in tokenized]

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

    print("Training BPE tokenizer on Twi data...")
    tokenizer = train_bpe_tokenizer(
        'data/twi_train.txt',
        vocab_size=5000,
        save_path='bpe_tokenizer.json'
    )

    print(f"\nVocab size: {tokenizer.get_vocab_size()}")

    sentences, stats = preprocess_corpus_bpe('twi_train.txt', tokenizer, n=3)

    print("\n=== BPE Preprocessing Statistics (Train) ===")
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    print(f"\nSample BPE tokenized sentence:")
    print(sentences[0][:20], "...")
