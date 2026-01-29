#!/usr/bin/env python3
"""
Train a small Transformer LM from scratch on SemArt data.

For fair comparison with n-gram models (both trained only on SemArt).

Architecture: Small decoder-only Transformer (GPT-style)
- 4 layers, 256 dim, 4 heads
- ~2-3M parameters

Usage:
    python train_transformer_scratch.py --tokenization word
    python train_transformer_scratch.py --tokenization bpe --bpe_vocab_size 5000
"""

import argparse
import json
import math
import re
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datetime import datetime
from collections import Counter
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt

# Configuration
SEED = 42
torch.manual_seed(SEED)

# Model hyperparameters
EMBED_DIM = 256
NUM_HEADS = 4
NUM_LAYERS = 4
FFN_DIM = 512
DROPOUT = 0.1
MAX_SEQ_LEN = 128

# Training hyperparameters
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS = 30

# Special tokens
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]


# =============================================================================
# Vocabulary Classes
# =============================================================================

class WordVocabulary:
    """Word-level vocabulary with frequency cutoff."""

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.token2idx = {}
        self.idx2token = {}
        self.token_freq = Counter()

    def build(self, sentences: List[List[str]]):
        """Build vocabulary from tokenized sentences."""
        for sent in sentences:
            self.token_freq.update(sent)

        # Add special tokens first
        for token in SPECIAL_TOKENS:
            idx = len(self.token2idx)
            self.token2idx[token] = idx
            self.idx2token[idx] = token

        # Add tokens meeting frequency threshold
        for token, freq in self.token_freq.most_common():
            if freq >= self.min_freq and token not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[token] = idx
                self.idx2token[idx] = token

    def encode(self, tokens: List[str]) -> List[int]:
        """Convert tokens to indices."""
        unk_idx = self.token2idx[UNK_TOKEN]
        return [self.token2idx.get(t, unk_idx) for t in tokens]

    def decode(self, indices: List[int]) -> List[str]:
        """Convert indices to tokens."""
        return [self.idx2token.get(i, UNK_TOKEN) for i in indices]

    def __len__(self):
        return len(self.token2idx)

    @property
    def pad_idx(self):
        return self.token2idx[PAD_TOKEN]

    @property
    def bos_idx(self):
        return self.token2idx[BOS_TOKEN]

    @property
    def eos_idx(self):
        return self.token2idx[EOS_TOKEN]


class BPEVocabulary:
    """BPE vocabulary using HuggingFace tokenizers."""

    def __init__(self, vocab_size: int = 5000):
        self.vocab_size = vocab_size
        self.tokenizer = None
        self._pad_idx = None
        self._bos_idx = None
        self._eos_idx = None

    def build(self, train_file: str):
        """Train BPE tokenizer on training data."""
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.trainers import BpeTrainer
        from tokenizers.pre_tokenizers import Whitespace

        # Create tokenizer
        self.tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))
        self.tokenizer.pre_tokenizer = Whitespace()

        # Train
        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=[PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN],
            show_progress=True
        )

        # Preprocess and save temp file
        temp_file = "temp_bpe_train.txt"
        with open(train_file, 'r', encoding='utf-8') as f_in:
            with open(temp_file, 'w', encoding='utf-8') as f_out:
                for line in f_in:
                    f_out.write(line.strip().lower() + '\n')

        self.tokenizer.train([temp_file], trainer)

        # Cleanup
        import os
        os.remove(temp_file)

        # Cache special token indices
        self._pad_idx = self.tokenizer.token_to_id(PAD_TOKEN)
        self._bos_idx = self.tokenizer.token_to_id(BOS_TOKEN)
        self._eos_idx = self.tokenizer.token_to_id(EOS_TOKEN)

    def encode(self, text: str) -> List[int]:
        """Encode text to token indices."""
        encoding = self.tokenizer.encode(text.lower())
        return encoding.ids

    def encode_tokens(self, tokens: List[str]) -> List[int]:
        """Encode list of tokens (for compatibility)."""
        # For BPE, we join tokens back to text and re-encode
        text = ' '.join(tokens)
        return self.encode(text)

    def decode(self, indices: List[int]) -> str:
        """Decode indices to text."""
        return self.tokenizer.decode(indices)

    def __len__(self):
        return self.tokenizer.get_vocab_size()

    @property
    def pad_idx(self):
        return self._pad_idx

    @property
    def bos_idx(self):
        return self._bos_idx

    @property
    def eos_idx(self):
        return self._eos_idx


# =============================================================================
# Dataset
# =============================================================================

class TextDataset(Dataset):
    """Dataset for language modeling."""

    def __init__(self, data: List[List[int]], max_len: int = MAX_SEQ_LEN):
        self.max_len = max_len
        self.data = []

        for indices in data:
            if len(indices) > max_len:
                indices = indices[:max_len]
            self.data.append(indices)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx], dtype=torch.long)


def collate_fn(batch, pad_idx):
    """Pad sequences to same length."""
    max_len = max(len(seq) for seq in batch)
    padded = torch.full((len(batch), max_len), pad_idx, dtype=torch.long)
    for i, seq in enumerate(batch):
        padded[i, :len(seq)] = seq
    return padded


# =============================================================================
# Model
# =============================================================================

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerLM(nn.Module):
    """Decoder-only Transformer Language Model."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = EMBED_DIM,
        num_heads: int = NUM_HEADS,
        num_layers: int = NUM_LAYERS,
        ffn_dim: int = FFN_DIM,
        dropout: float = DROPOUT,
        max_seq_len: int = MAX_SEQ_LEN,
        pad_idx: int = 0
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.pad_idx = pad_idx

        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.pos_encoding = PositionalEncoding(embed_dim, max_seq_len, dropout)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers)

        self.output_proj = nn.Linear(embed_dim, vocab_size)
        self.output_proj.weight = self.token_embedding.weight

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _generate_square_subsequent_mask(self, sz: int, device):
        mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask

    def forward(self, x, attention_mask=None):
        seq_len = x.size(1)
        device = x.device

        causal_mask = self._generate_square_subsequent_mask(seq_len, device)

        if attention_mask is None:
            padding_mask = (x == self.pad_idx)
        else:
            padding_mask = ~attention_mask.bool()

        x = self.token_embedding(x) * math.sqrt(self.embed_dim)
        x = self.pos_encoding(x)

        memory = torch.zeros(x.size(0), 1, self.embed_dim, device=device)

        x = self.transformer(
            x,
            memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=padding_mask
        )

        logits = self.output_proj(x)
        return logits


# =============================================================================
# Training Functions
# =============================================================================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_and_tokenize_word(filepath: str) -> List[List[str]]:
    """Load file and tokenize with word-level tokenization."""
    sentences = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip().lower()
            if line:
                tokens = re.findall(r"[\w']+|[.,!?;:\"\-]", line)
                if tokens:
                    sentences.append(tokens)
    return sentences


def load_lines(filepath: str) -> List[str]:
    """Load file as list of lines."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


def train_epoch(model, dataloader, optimizer, scheduler, device, pad_idx):
    model.train()
    total_loss = 0
    total_tokens = 0

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, reduction='sum')

    for batch in dataloader:
        batch = batch.to(device)

        input_ids = batch[:, :-1]
        target_ids = batch[:, 1:]

        optimizer.zero_grad()

        logits = model(input_ids)

        loss = criterion(
            logits.contiguous().view(-1, logits.size(-1)),
            target_ids.contiguous().view(-1)
        )

        num_tokens = (target_ids != pad_idx).sum().item()
        total_tokens += num_tokens
        total_loss += loss.item()

        loss = loss / num_tokens
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        scheduler.step()

    return total_loss / total_tokens if total_tokens > 0 else float('inf')


def evaluate(model, dataloader, device, pad_idx):
    model.eval()
    total_loss = 0
    total_tokens = 0

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, reduction='sum')

    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)

            input_ids = batch[:, :-1]
            target_ids = batch[:, 1:]

            logits = model(input_ids)

            loss = criterion(
                logits.contiguous().view(-1, logits.size(-1)),
                target_ids.contiguous().view(-1)
            )

            num_tokens = (target_ids != pad_idx).sum().item()
            total_tokens += num_tokens
            total_loss += loss.item()

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    perplexity = math.exp(avg_loss)

    return avg_loss, perplexity


# =============================================================================
# Main
# =============================================================================

def plot_training_curves(train_losses: List[float], dev_losses: List[float],
                         dev_ppls: List[float], tokenization: str, best_epoch: int):
    """Plot and save training curves."""
    epochs = list(range(1, len(train_losses) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Plot 1: Train and Dev Loss
    axes[0].plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, dev_losses, 'r-', label='Dev Loss', linewidth=2)
    axes[0].axvline(x=best_epoch, color='g', linestyle='--', alpha=0.7, label=f'Best (epoch {best_epoch})')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'Training & Dev Loss ({tokenization})')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Dev Perplexity
    axes[1].plot(epochs, dev_ppls, 'r-', label='Dev Perplexity', linewidth=2)
    axes[1].axvline(x=best_epoch, color='g', linestyle='--', alpha=0.7, label=f'Best (epoch {best_epoch})')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Perplexity')
    axes[1].set_title(f'Dev Perplexity ({tokenization})')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save plot
    plot_path = f"training_curves_{tokenization}.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\nTraining curves saved to {plot_path}")


def run_experiment(tokenization: str, bpe_vocab_size: int, device) -> Dict:
    """Run a single experiment with specified tokenization."""

    # File paths
    train_file = "../semArt_ngram/semart_form_train_split.txt"
    dev_file = "../semArt_ngram/semart_form_dev.txt"
    test_file = "../semArt_ngram/semart_form_test.txt"

    print(f"\nTokenization: {tokenization}")

    if tokenization == "word":
        # Word-level tokenization
        print("Loading and tokenizing data (word-level)...")
        train_sents = load_and_tokenize_word(train_file)
        dev_sents = load_and_tokenize_word(dev_file)
        test_sents = load_and_tokenize_word(test_file)

        print(f"  Train: {len(train_sents)} sentences")
        print(f"  Dev: {len(dev_sents)} sentences")
        print(f"  Test: {len(test_sents)} sentences")

        print("\nBuilding word vocabulary (min_freq=2)...")
        vocab = WordVocabulary(min_freq=2)
        vocab.build(train_sents)
        print(f"  Vocab size: {len(vocab)}")

        # Encode with BOS/EOS
        def encode_sentences(sents, vocab):
            encoded = []
            for sent in sents:
                tokens = [BOS_TOKEN] + sent + [EOS_TOKEN]
                encoded.append(vocab.encode(tokens))
            return encoded

        train_encoded = encode_sentences(train_sents, vocab)
        dev_encoded = encode_sentences(dev_sents, vocab)
        test_encoded = encode_sentences(test_sents, vocab)

    else:
        # BPE tokenization
        print(f"Training BPE tokenizer (vocab_size={bpe_vocab_size})...")
        vocab = BPEVocabulary(vocab_size=bpe_vocab_size)
        vocab.build(train_file)
        print(f"  Vocab size: {len(vocab)}")

        print("\nEncoding data with BPE...")
        train_lines = load_lines(train_file)
        dev_lines = load_lines(dev_file)
        test_lines = load_lines(test_file)

        print(f"  Train: {len(train_lines)} sentences")
        print(f"  Dev: {len(dev_lines)} sentences")
        print(f"  Test: {len(test_lines)} sentences")

        # Encode with BOS/EOS
        def encode_lines_bpe(lines, vocab):
            encoded = []
            for line in lines:
                ids = [vocab.bos_idx] + vocab.encode(line) + [vocab.eos_idx]
                encoded.append(ids)
            return encoded

        train_encoded = encode_lines_bpe(train_lines, vocab)
        dev_encoded = encode_lines_bpe(dev_lines, vocab)
        test_encoded = encode_lines_bpe(test_lines, vocab)

    # Create datasets
    print("\nCreating datasets...")
    train_dataset = TextDataset(train_encoded)
    dev_dataset = TextDataset(dev_encoded)
    test_dataset = TextDataset(test_encoded)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, vocab.pad_idx)
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=BATCH_SIZE,
        collate_fn=lambda b: collate_fn(b, vocab.pad_idx)
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        collate_fn=lambda b: collate_fn(b, vocab.pad_idx)
    )

    # Create model
    print("\nCreating model...")
    model = TransformerLM(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ffn_dim=FFN_DIM,
        dropout=DROPOUT,
        max_seq_len=MAX_SEQ_LEN,
        pad_idx=vocab.pad_idx
    ).to(device)

    num_params = count_parameters(model)
    print(f"  Parameters: {num_params:,} ({num_params/1e6:.2f}M)")

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        total_steps=total_steps,
        pct_start=0.1
    )

    # Training loop
    print("\n" + "-" * 60)
    print("Training...")
    print("-" * 60)

    best_dev_ppl = float('inf')
    best_epoch = 0
    model_save_path = f"transformer_lm_{tokenization}_best.pt"

    # Track losses for plotting
    train_losses = []
    dev_losses = []
    dev_ppls = []

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, vocab.pad_idx)
        dev_loss, dev_ppl = evaluate(model, dev_loader, device, vocab.pad_idx)

        train_losses.append(train_loss)
        dev_losses.append(dev_loss)
        dev_ppls.append(dev_ppl)

        print(f"Epoch {epoch:2d} | Train Loss: {train_loss:.4f} | Dev Loss: {dev_loss:.4f} | Dev PPL: {dev_ppl:.2f}")

        if dev_ppl < best_dev_ppl:
            best_dev_ppl = dev_ppl
            best_epoch = epoch
            torch.save(model.state_dict(), model_save_path)

    # Plot training curves
    plot_training_curves(train_losses, dev_losses, dev_ppls, tokenization, best_epoch)

    # Load best model and evaluate on test
    print("\n" + "-" * 60)
    print("Final Evaluation (Test Set)...")
    print("-" * 60)

    model.load_state_dict(torch.load(model_save_path))
    test_loss, test_ppl = evaluate(model, test_loader, device, vocab.pad_idx)

    print(f"Test perplexity: {test_ppl:.2f}")

    # Build results
    results = {
        "timestamp": datetime.now().isoformat(),
        "model": "Transformer LM (from scratch)",
        "tokenization": tokenization,
        "parameters": num_params,
        "architecture": {
            "num_layers": NUM_LAYERS,
            "embed_dim": EMBED_DIM,
            "num_heads": NUM_HEADS,
            "ffn_dim": FFN_DIM,
            "dropout": DROPOUT,
            "max_seq_len": MAX_SEQ_LEN
        },
        "training": {
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "epochs": NUM_EPOCHS,
            "best_epoch": best_epoch,
            "train_losses": train_losses,
            "dev_losses": dev_losses,
            "dev_perplexities": dev_ppls
        },
        "vocab_size": len(vocab),
        "evaluation_set": "test",
        "dev_perplexity": best_dev_ppl,
        "test_perplexity": test_ppl
    }

    if tokenization == "bpe":
        results["bpe_vocab_size"] = bpe_vocab_size

    return results


def main():
    parser = argparse.ArgumentParser(description="Train Transformer LM from scratch")
    parser.add_argument("--tokenization", type=str, default="both", choices=["word", "bpe", "both"],
                        help="Tokenization type: word, bpe, or both")
    parser.add_argument("--bpe_vocab_size", type=int, default=5000,
                        help="BPE vocabulary size (only used if tokenization=bpe or both)")
    args = parser.parse_args()

    print("=" * 60)
    print("Training Transformer LM from Scratch on SemArt")
    print("=" * 60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    all_results = []

    # Determine which experiments to run
    if args.tokenization == "both":
        tokenizations = ["word", "bpe"]
    else:
        tokenizations = [args.tokenization]

    # Run experiments
    for tok in tokenizations:
        print("\n" + "=" * 60)
        print(f"EXPERIMENT: {tok.upper()} TOKENIZATION")
        print("=" * 60)

        result = run_experiment(tok, args.bpe_vocab_size, device)
        all_results.append(result)

        # Save individual result
        results_file = f"transformer_scratch_{tok}_results.json"
        with open(results_file, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nResults saved to {results_file}")

    # Print summary
    print("\n" + "=" * 60)
    print("FINAL RESULTS SUMMARY")
    print("=" * 60)
    print(f"\n{'Tokenization':<15} {'Vocab':<10} {'Params':<12} {'Dev PPL':<12} {'Test PPL':<12}")
    print("-" * 60)

    for r in all_results:
        print(f"{r['tokenization']:<15} {r['vocab_size']:<10} {r['parameters']:<12,} {r['dev_perplexity']:<12.2f} {r['test_perplexity']:<12.2f}")

    # Save combined results
    combined_results = {
        "timestamp": datetime.now().isoformat(),
        "experiment_config": {
            "architecture": {
                "num_layers": NUM_LAYERS,
                "embed_dim": EMBED_DIM,
                "num_heads": NUM_HEADS,
                "ffn_dim": FFN_DIM,
                "dropout": DROPOUT,
                "max_seq_len": MAX_SEQ_LEN
            },
            "training": {
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "epochs": NUM_EPOCHS
            }
        },
        "results": all_results
    }

    with open("transformer_scratch_all_results.json", "w") as f:
        json.dump(combined_results, f, indent=2)

    print(f"\nCombined results saved to transformer_scratch_all_results.json")
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    return all_results


if __name__ == "__main__":
    main()
