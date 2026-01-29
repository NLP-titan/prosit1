#!/usr/bin/env python3
"""Extract train and test set and split training data into train and dev sets (90/10 split)."""

import random

random.seed(42)  # For reproducibility

import glob
import json

def extract_forms(pattern, output_file):
    with open(output_file, 'w', encoding='utf-8') as f_out:
        for file_path in sorted(glob.glob(pattern)):
            with open(file_path, 'r', encoding='utf-8') as f_in:
                data = json.load(f_in)
                for form in data.get('form', []):
                    f_out.write(f"{form}\n")

extract_forms('semart_annotations/*_train.json', 'data/semart_form_train.txt')
extract_forms('semart_annotations/*_test.json', 'data/semart_form_test.txt')

# Read training data
with open('semart_form_train.txt', 'r', encoding='utf-8') as f:
    lines = [line.strip() for line in f if line.strip()]

# Shuffle
random.shuffle(lines)

# Split 90/10
split_idx = int(len(lines) * 0.9)
train_lines = lines[:split_idx]
dev_lines = lines[split_idx:]

# Write new train set
with open('data/semart_form_train_split.txt', 'w', encoding='utf-8') as f:
    for line in train_lines:
        f.write(line + '\n')

# Write dev set
with open('data/semart_form_dev.txt', 'w', encoding='utf-8') as f:
    for line in dev_lines:
        f.write(line + '\n')

print(f"Original train: {len(lines)} lines")
print(f"New train: {len(train_lines)} lines")
print(f"Dev set: {len(dev_lines)} lines")
