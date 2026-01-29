#!/usr/bin/env python3
"""
Download and prepare Twi dataset for n-gram experiments.

Dataset: ghananlpcommunity/twi_sentences_320k (gated)
Splits: 80k train, 10k dev, 10k test
Seed: 42 for reproducibility
"""

import os
import random
from datasets import load_dataset

# Configuration
SEED = 42
TRAIN_SIZE = 80000
DEV_SIZE = 10000
TEST_SIZE = 10000

def main():
    print("Downloading Twi dataset from HuggingFace...")
    print("Note: This is a gated dataset. Make sure you have:")
    print("  1. Accepted the dataset terms on HuggingFace")
    print("  2. Set HF_TOKEN environment variable or logged in via huggingface-cli")
    print()

    # Load dataset (will use HF_TOKEN from environment or cached login)
    token = os.environ.get("HF_TOKEN", None)

    try:
        dataset = load_dataset(
            "ghananlpcommunity/twi_sentences_320k",
            token=token,
            trust_remote_code=True
        )
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("\nTo fix this:")
        print("  1. Go to https://huggingface.co/datasets/ghananlpcommunity/twi_sentences_320k")
        print("  2. Accept the dataset terms")
        print("  3. Set your token: export HF_TOKEN=your_token_here")
        return

    print(f"Dataset loaded: {dataset}")

    # Get all sentences
    # Check the structure of the dataset
    if "train" in dataset:
        all_data = list(dataset["train"])
    else:
        # If it's not split, use the entire dataset
        all_data = list(dataset)

    print(f"Total samples available: {len(all_data)}")

    # Check the column names
    if all_data:
        print(f"Columns: {all_data[0].keys() if hasattr(all_data[0], 'keys') else 'unknown'}")

    # Shuffle with seed
    random.seed(SEED)
    random.shuffle(all_data)

    # Extract text - adjust column name based on dataset structure
    def get_text(item):
        if isinstance(item, dict):
            # Try common column names
            for col in ['text', 'sentence', 'content', 'twi']:
                if col in item:
                    return item[col]
            # Return first string value
            for v in item.values():
                if isinstance(v, str):
                    return v
        return str(item)

    # Split data
    total_needed = TRAIN_SIZE + DEV_SIZE + TEST_SIZE
    if len(all_data) < total_needed:
        print(f"Warning: Only {len(all_data)} samples available, need {total_needed}")
        # Adjust proportionally
        ratio = len(all_data) / total_needed
        train_size = int(TRAIN_SIZE * ratio)
        dev_size = int(DEV_SIZE * ratio)
        test_size = len(all_data) - train_size - dev_size
    else:
        train_size = TRAIN_SIZE
        dev_size = DEV_SIZE
        test_size = TEST_SIZE

    train_data = all_data[:train_size]
    dev_data = all_data[train_size:train_size + dev_size]
    test_data = all_data[train_size + dev_size:train_size + dev_size + test_size]

    print(f"\nSplit sizes:")
    print(f"  Train: {len(train_data)}")
    print(f"  Dev: {len(dev_data)}")
    print(f"  Test: {len(test_data)}")

    # Save to files
    def save_split(data, filename):
        with open(filename, 'w', encoding='utf-8') as f:
            for item in data:
                text = get_text(item).strip()
                if text:
                    f.write(text + '\n')
        print(f"Saved {filename}")

    save_split(train_data, 'data/twi_train.txt')
    save_split(dev_data, 'data/twi_dev.txt')
    save_split(test_data, 'data/twi_test.txt')

    print("\nData preparation complete!")
    print("Files created: twi_train.txt, twi_dev.txt, twi_test.txt")


if __name__ == "__main__":
    main()
