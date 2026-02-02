# Language Model Comparison: N-gram vs Neural Approaches

A comparative study of language modeling approaches on two datasets:
- **SemArt**: English art history descriptions
- **Twi**: Low-resource African language (Akan)

## Project Structure

```
prosit1/
├── semArt_ngram/           # N-gram experiments on SemArt
│   ├── data/               # Train/dev/test splits
│   ├── models/             # Trained ARPA models
│   ├── ngram_experiments.py
│   ├── generate_samples.py
│   └── generate_samples_for_human.py
│
├── twi_ngram/              # N-gram experiments on Twi
│   ├── data/
│   ├── models/
│   ├── prepare_twi_data.py # Downloads from HuggingFace
│   └── ...
│
├── semArt_llm/             # Neural/LLM experiments
│   ├── finetune_qwen_lora.py
│   ├── train_transformer_scratch.py
│   └── evaluate_lm_perplexity.py
│
└── docs/                   # Documentation
```

## Installation

```bash
pip install -r requirements.txt
```

**KenLM** is required for Modified Kneser-Ney smoothing (best-performing models). See `docs/kenlm_installation.md` for installation instructions.

## Datasets

| Dataset | Language | Train | Dev | Test |
|---------|----------|-------|-----|------|
| SemArt  | English  | 8,563 | 952 | 277  |
| Twi     | Twi      | 80,000 | 10,000 | 10,000 |

**Twi data** requires a HuggingFace token (gated dataset):
```bash
export HF_TOKEN=your_token
python twi_ngram/prepare_twi_data.py
```

## Running Experiments

### N-gram Models

```bash
cd semArt_ngram  # or twi_ngram

# Run all experiments (word + BPE tokenization, 2/3/4-gram)
python ngram_experiments.py

# Generate text samples
python generate_samples.py --prompt "the painting shows" --num_samples 5

# Generate samples for human evaluation
python generate_samples_for_human.py --num_prompts 20
```

### Neural Models

```bash
cd semArt_llm

# Finetune Qwen3-0.6B with LoRA
python finetune_qwen_lora.py

# Train small transformer from scratch
python train_transformer_scratch.py --tokenization bpe

# Evaluate perplexity
python evaluate_lm_perplexity.py
```

## Experimental Configurations

### Tokenization
- **Word-level**: Regex tokenization with `<UNK>` for rare words (freq < 2)
- **BPE**: Subword tokenization (vocab size: 5000)

### N-gram Models
| Order | Smoothing | Toolkit |
|-------|-----------|---------|
| 2,3,4 | Laplace | NLTK |
| 2,3,4 | Witten-Bell | NLTK |
| 2,3,4 | Modified Kneser-Ney | KenLM |

### Neural Models
- **Transformer from scratch**: 4 layers, 256 dim, 4 heads (~2-3M params)
- **Qwen3-0.6B + LoRA**: rank=16, alpha=32

### Text Generation Strategies
- Greedy
- Multinomial (with temperature)
- Top-k (k=10)
- Top-p / Nucleus (p=0.9)

## Evaluation

### Automatic
- **Perplexity** on held-out test set

### Human Evaluation
Generated sentences are rated on a 1-5 Likert scale:
1. **Fluency**: Grammatical correctness
2. **Coherence**: Logical flow of ideas
3. **Overall**: General quality impression

## Results

Results are saved to:
- `experiment_results.json` - Perplexity benchmarks
- `generation_samples.json` - Generated text samples
- `human_eval_sentences.csv` - Human evaluation format

## Dependencies

- nltk, tokenizers
- torch, transformers, peft, accelerate
- datasets, trl
- kenlm (external)
