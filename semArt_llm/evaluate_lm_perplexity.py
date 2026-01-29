#!/usr/bin/env python3
"""
Evaluate perplexity of finetuned Qwen model on test set.

For fair comparison with n-gram models.

Usage:
    python evaluate_lm_perplexity.py [--model_path PATH] [--test_file FILE]
"""

import argparse
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from torch.utils.data import DataLoader
from datasets import Dataset
from tqdm import tqdm

MODEL_NAME = "Qwen/Qwen3-0.6B-Base"
DEFAULT_MODEL_PATH = "./qwen_lora_semart/final"
DEFAULT_TEST_FILE = "../semArt_ngram/semart_form_test.txt"
MAX_LENGTH = 512
BATCH_SIZE = 8


def load_text_data(filepath: str) -> list:
    """Load text file as list of lines."""
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    return lines


def compute_perplexity(model, tokenizer, texts, device, batch_size=8):
    """Compute perplexity over a list of texts."""
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    # Process in batches
    for i in tqdm(range(0, len(texts), batch_size), desc="Computing perplexity"):
        batch_texts = texts[i:i + batch_size]

        # Tokenize batch
        encodings = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
        )

        input_ids = encodings["input_ids"].to(device)
        attention_mask = encodings["attention_mask"].to(device)

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
            )

            # Count actual tokens (non-padding)
            # Labels are shifted inside the model, so we count input tokens minus 1
            for j in range(input_ids.size(0)):
                seq_len = attention_mask[j].sum().item() - 1  # -1 for shift
                if seq_len > 0:
                    total_tokens += seq_len

            # Loss is averaged over tokens, need to weight by batch token count
            batch_tokens = (attention_mask[:, 1:].sum()).item()
            total_loss += outputs.loss.item() * batch_tokens

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    perplexity = math.exp(avg_loss)

    return perplexity, total_tokens


def main():
    parser = argparse.ArgumentParser(description="Evaluate LM perplexity")
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH, help="Path to finetuned model")
    parser.add_argument("--test_file", default=DEFAULT_TEST_FILE, help="Test file path")
    parser.add_argument("--baseline", action="store_true", help="Evaluate baseline (no LoRA)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    print("Loading model...")
    if args.baseline:
        print("  (Baseline mode - no LoRA)")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
            device_map="auto" if torch.cuda.is_available() else None,
        )
    else:
        print(f"  Loading finetuned model from {args.model_path}")
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        model = PeftModel.from_pretrained(base_model, args.model_path)

    model.eval()

    # Load test data
    print(f"Loading test data from {args.test_file}...")
    test_texts = load_text_data(args.test_file)
    print(f"  {len(test_texts)} sentences")

    # Compute perplexity
    print("\nComputing perplexity...")
    perplexity, total_tokens = compute_perplexity(
        model, tokenizer, test_texts, device, BATCH_SIZE
    )

    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    print(f"Model: {'Baseline' if args.baseline else args.model_path}")
    print(f"Test file: {args.test_file}")
    print(f"Total tokens: {total_tokens}")
    print(f"Perplexity: {perplexity:.2f}")

    return perplexity


if __name__ == "__main__":
    main()
