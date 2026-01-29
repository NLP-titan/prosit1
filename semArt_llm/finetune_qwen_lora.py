#!/usr/bin/env python3
"""
LoRA Finetuning of Qwen3-0.6B-Base for Language Modeling on SemArt data.

Uses continued pretraining (CLM) for fair comparison with n-gram models.
Evaluates perplexity on dev set during training.

Usage:
    python finetune_qwen_lora.py
"""

import os
import math
import torch
import matplotlib.pyplot as plt
from datetime import datetime
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType

# Configuration
MODEL_NAME = "Qwen/Qwen3-0.6B-Base"
OUTPUT_DIR = "./qwen_lora_semart"
SEED = 42

# LoRA Configuration
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# Training Configuration
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
BATCH_SIZE = 4
GRADIENT_ACCUMULATION = 4
MAX_LENGTH = 512


def load_text_data(filepath: str) -> list:
    """Load text file as list of lines."""
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    return lines


def create_dataset(texts: list, tokenizer) -> Dataset:
    """Create HuggingFace Dataset from text lines."""

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )

    dataset = Dataset.from_dict({"text": texts})
    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing"
    )
    return tokenized


def compute_perplexity(model, eval_dataloader, device):
    """Compute perplexity on evaluation data."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in eval_dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)

            # Get loss and token count
            shift_logits = outputs.logits[..., :-1, :].contiguous()
            shift_labels = batch["labels"][..., 1:].contiguous()

            # Count non-padding tokens
            mask = shift_labels != -100
            num_tokens = mask.sum().item()

            # Cross entropy loss already averaged over tokens
            loss = outputs.loss.item() * num_tokens
            total_loss += loss
            total_tokens += num_tokens

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    perplexity = math.exp(avg_loss)
    return perplexity


def plot_training_history(trainer):
    """Plot training and validation loss from trainer history."""
    log_history = trainer.state.log_history
    
    # Extract losses
    train_steps = []
    train_losses = []
    eval_steps = []
    eval_losses = []
    
    for entry in log_history:
        if "loss" in entry:
            train_steps.append(entry["step"])
            train_losses.append(entry["loss"])
        if "eval_loss" in entry:
            eval_steps.append(entry["step"])
            eval_losses.append(entry["eval_loss"])
            
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(train_steps, train_losses, label="Training Loss", alpha=0.7)
    if eval_losses:
        plt.plot(eval_steps, eval_losses, label="Validation Loss", marker='o')
        
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title(f"Training History - {MODEL_NAME}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save plot
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plot_path = os.path.join(OUTPUT_DIR, "loss_plot.png")
    plt.savefig(plot_path)
    print(f"\nLoss plot saved to: {plot_path}")
    # plt.show() # Uncomment if running in notebook


def main():
    print("=" * 60)
    print("LoRA Finetuning: Qwen3-0.6B-Base on SemArt")
    print("=" * 60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    # Configure LoRA
    print("Configuring LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load data
    print("\nLoading data...")
    train_texts = load_text_data("../semArt_ngram/semart_form_train_split.txt")
    dev_texts = load_text_data("../semArt_ngram/semart_form_dev.txt")
    test_texts = load_text_data("../semArt_ngram/semart_form_test.txt")

    print(f"  Train: {len(train_texts)} sentences")
    print(f"  Dev: {len(dev_texts)} sentences")

    # Create datasets
    print("\nPreparing datasets...")
    train_dataset = create_dataset(train_texts, tokenizer)
    dev_dataset = create_dataset(dev_texts, tokenizer)
    test_dataset = create_dataset(test_texts, tokenizer)

    # Data collator for CLM
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        seed=SEED,
        report_to="none",
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        data_collator=data_collator,
    )

    # Evaluate baseline (zero-shot)
    print("\n" + "-" * 60)
    print("Evaluating zero-shot baseline...")
    baseline_results = trainer.evaluate(test_dataset)
    baseline_ppl = math.exp(baseline_results["eval_loss"])
    print(f"Zero-shot perplexity: {baseline_ppl:.2f}")

    # Train
    print("\n" + "-" * 60)
    print("Starting training...")
    print("-" * 60)
    trainer.train()

    # Plot loss
    plot_training_history(trainer)

    # Final evaluation
    print("\n" + "-" * 60)
    print("Final evaluation...")
    final_results = trainer.evaluate(test_dataset)
    final_ppl = math.exp(final_results["eval_loss"])
    print(f"Finetuned perplexity: {final_ppl:.2f}")

    # Save model
    print("\nSaving model...")
    trainer.save_model(os.path.join(OUTPUT_DIR, "final"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final"))

    # Summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"LoRA rank: {LORA_R}, alpha: {LORA_ALPHA}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"\nZero-shot perplexity: {baseline_ppl:.2f}")
    print(f"Finetuned perplexity: {final_ppl:.2f}")
    print(f"Improvement: {((baseline_ppl - final_ppl) / baseline_ppl * 100):.1f}%")

    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    return {
        "model": MODEL_NAME,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "learning_rate": LEARNING_RATE,
        "epochs": NUM_EPOCHS,
        "zero_shot_perplexity": baseline_ppl,
        "finetuned_perplexity": final_ppl,
    }


if __name__ == "__main__":
    main()
