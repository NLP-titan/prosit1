#!/usr/bin/env python3
"""
N-gram Language Model Experiments

Experiment configurations:
- Tokenization: word-level, BPE subword
- N-gram orders: 2, 3, 4
- Smoothing: Laplace (NLTK), Witten-Bell (NLTK), Modified Kneser-Ney (KenLM)
- UNK threshold: 2
- Evaluation: Perplexity on test set (dev set used for tuning)

Usage:
    python ngram_experiments.py
"""

import json
import math
import os
import subprocess
from datetime import datetime
from typing import List, Dict, Tuple, Any

# NLTK imports
from nltk.lm import Laplace, WittenBellInterpolated
from nltk.lm.preprocessing import padded_everygram_pipeline
from nltk.util import ngrams

# KenLM
import kenlm

# Local imports
from preprocess import preprocess_corpus, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN

# KenLM binary path
KENLM_BIN = "/tmp/kenlm/build/bin/lmplz"


def prepare_nltk_data(sentences: List[List[str]], n: int) -> Tuple:
    """Prepare data for NLTK language models."""
    unpadded = []
    for sent in sentences:
        cleaned = [t for t in sent if t not in [SOS_TOKEN, EOS_TOKEN]]
        if cleaned:
            unpadded.append(cleaned)

    all_tokens = set()
    for sent in unpadded:
        all_tokens.update(sent)
    vocab_size = len(all_tokens)

    train_data, vocab = padded_everygram_pipeline(n, unpadded)
    return train_data, vocab, vocab_size, unpadded


def compute_perplexity_nltk(model, test_sentences: List[List[str]], n: int) -> Tuple[float, float]:
    """Compute perplexity using NLTK model. Returns (perplexity, coverage)."""
    total_log_prob = 0.0
    total_tokens = 0
    zero_prob_count = 0

    for sent in test_sentences:
        if len(sent) < 1:
            continue

        padded = ['<s>'] * (n - 1) + sent + ['</s>']
        sent_ngrams = list(ngrams(padded, n))

        for ngram in sent_ngrams:
            context = ngram[:-1]
            word = ngram[-1]
            try:
                log_score = model.logscore(word, context)
                if math.isfinite(log_score):
                    total_log_prob += log_score
                    total_tokens += 1
                else:
                    zero_prob_count += 1
            except:
                zero_prob_count += 1

    if total_tokens == 0:
        return float('inf'), 0.0

    coverage = total_tokens / (total_tokens + zero_prob_count)
    avg_log_prob = total_log_prob / total_tokens
    perplexity = math.pow(2, -avg_log_prob)
    return perplexity, coverage


def prepare_kenlm_corpus(sentences: List[List[str]], filepath: str):
    """Prepare corpus file for KenLM training (one sentence per line)."""
    with open(filepath, 'w', encoding='utf-8') as f:
        for sent in sentences:
            cleaned = [t for t in sent if t not in [SOS_TOKEN, EOS_TOKEN]]
            if cleaned:
                f.write(' '.join(cleaned) + '\n')


def train_kenlm_model(corpus_path: str, model_path: str, n: int):
    """Train KenLM model using lmplz."""
    cmd = f"{KENLM_BIN} -o {n} < {corpus_path} > {model_path}"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"KenLM training error: {result.stderr}")
        raise RuntimeError("KenLM training failed")


def compute_perplexity_kenlm(model: kenlm.Model, test_sentences: List[List[str]]) -> float:
    """Compute perplexity using KenLM model."""
    total_log_prob = 0.0
    total_words = 0

    for sent in test_sentences:
        cleaned = [t for t in sent if t not in [SOS_TOKEN, EOS_TOKEN]]
        if not cleaned:
            continue

        sentence = ' '.join(cleaned)
        # KenLM returns log10 probability
        log10_prob = model.score(sentence, bos=True, eos=True)
        # Convert to log2
        log2_prob = log10_prob * math.log2(10)

        # Count words (KenLM includes EOS in count)
        word_count = len(cleaned) + 1  # +1 for </s>
        total_log_prob += log2_prob
        total_words += word_count

    if total_words == 0:
        return float('inf')

    # Perplexity = 2^(-avg log2 prob)
    avg_log_prob = total_log_prob / total_words
    return math.pow(2, -avg_log_prob)


def train_and_evaluate_nltk(
    train_sentences: List[List[str]],
    test_sentences: List[List[str]],
    n: int,
    smoothing: str
) -> Dict[str, Any]:
    """Train NLTK model and evaluate on test set."""
    train_data, vocab, vocab_size, train_unpadded = prepare_nltk_data(train_sentences, n)
    _, _, _, test_unpadded = prepare_nltk_data(test_sentences, n)

    if smoothing == 'laplace':
        model = Laplace(n)
    elif smoothing == 'witten_bell':
        model = WittenBellInterpolated(n)
    else:
        raise ValueError(f"Unknown smoothing: {smoothing}")

    model.fit(train_data, vocab)
    perplexity, coverage = compute_perplexity_nltk(model, test_unpadded, n)

    return {
        'ngram_order': n,
        'smoothing': smoothing,
        'perplexity': perplexity,
        'coverage': coverage,
        'vocab_size': vocab_size
    }


def train_and_evaluate_kenlm(
    train_sentences: List[List[str]],
    test_sentences: List[List[str]],
    n: int,
    model_name: str = "kenlm_model"
) -> Dict[str, Any]:
    """Train KenLM model and evaluate on test set."""
    # Prepare files
    corpus_path = f"{model_name}_train.txt"
    model_path = f"models/{model_name}_{n}gram.arpa"

    # Get vocab size
    _, _, vocab_size, _ = prepare_nltk_data(train_sentences, n)

    # Prepare corpus and train
    prepare_kenlm_corpus(train_sentences, corpus_path)
    train_kenlm_model(corpus_path, model_path, n)

    # Load and evaluate on test set
    model = kenlm.Model(model_path)
    perplexity = compute_perplexity_kenlm(model, test_sentences)

    # Cleanup
    os.remove(corpus_path)

    return {
        'ngram_order': n,
        'smoothing': 'modified_kn',
        'perplexity': perplexity,
        'coverage': 1.0,  # KenLM handles all n-grams
        'vocab_size': vocab_size,
        'model_file': model_path
    }


def run_word_experiments() -> List[Dict]:
    """Run all experiments with word tokenization."""
    print("=" * 60)
    print("WORD TOKENIZATION EXPERIMENTS")
    print("=" * 60)

    results = []

    print("\nPreprocessing data...", flush=True)
    train_sents, vocab, train_stats = preprocess_corpus(
        'semart_form_train_split.txt', min_freq=2, n=3, build_vocab_mode=True
    )
    test_sents, _, test_stats = preprocess_corpus(
        'semart_form_test.txt', vocab=vocab, n=3
    )
    print(f"  Train: {train_stats['num_sentences']} sentences, vocab: {train_stats['vocab_size']}")
    print(f"  Test: {test_stats['num_sentences']} sentences, UNK rate: {test_stats['unk_rate']:.2%}")

    ngram_orders = [2, 3, 4]
    nltk_smoothing = ['laplace', 'witten_bell']

    print("\n" + "-" * 60)
    print("Running experiments...")
    print("-" * 60)

    for n in ngram_orders:
        train_sents_n, vocab_n, _ = preprocess_corpus(
            'semart_form_train_split.txt', min_freq=2, n=n, build_vocab_mode=True
        )
        test_sents_n, _, _ = preprocess_corpus(
            'semart_form_test.txt', vocab=vocab_n, n=n
        )

        # NLTK models (Laplace, Witten-Bell)
        for smoothing in nltk_smoothing:
            print(f"\n  n={n}, smoothing={smoothing}", flush=True)
            result = train_and_evaluate_nltk(train_sents_n, test_sents_n, n, smoothing)
            result['tokenization'] = 'word'
            results.append(result)
            print(f"    Perplexity (test): {result['perplexity']:.2f}")

        # KenLM model (Modified KN)
        print(f"\n  n={n}, smoothing=modified_kn (KenLM)", flush=True)
        result = train_and_evaluate_kenlm(
            train_sents_n, test_sents_n, n, model_name="word"
        )
        result['tokenization'] = 'word'
        results.append(result)
        print(f"    Perplexity (test): {result['perplexity']:.2f}")

    return results


def run_bpe_experiments(vocab_size: int = 5000) -> List[Dict]:
    """Run all experiments with BPE tokenization."""
    print("\n" + "=" * 60)
    print("BPE TOKENIZATION EXPERIMENTS")
    print("=" * 60)

    try:
        from subword_preprocess import (
            train_bpe_tokenizer,
            preprocess_corpus_bpe,
            TOKENIZERS_AVAILABLE
        )
        if not TOKENIZERS_AVAILABLE:
            print("Skipping: tokenizers library not installed")
            return []
    except ImportError:
        print("Skipping: subword_preprocess module not found")
        return []

    results = []

    print(f"\nTraining BPE tokenizer (vocab_size={vocab_size})...", flush=True)
    tokenizer = train_bpe_tokenizer(
        'semart_form_train_split.txt',
        vocab_size=vocab_size,
        save_path='bpe_tokenizer.json'
    )

    ngram_orders = [2, 3, 4]
    nltk_smoothing = ['laplace', 'witten_bell']

    print("\n" + "-" * 60)
    print("Running experiments...")
    print("-" * 60)

    for n in ngram_orders:
        train_sents, train_stats = preprocess_corpus_bpe(
            'semart_form_train_split.txt', tokenizer, n=n
        )
        test_sents, test_stats = preprocess_corpus_bpe(
            'semart_form_test.txt', tokenizer, n=n
        )

        # NLTK models
        for smoothing in nltk_smoothing:
            print(f"\n  n={n}, smoothing={smoothing}", flush=True)
            result = train_and_evaluate_nltk(train_sents, test_sents, n, smoothing)
            result['tokenization'] = 'bpe'
            result['bpe_vocab_size'] = vocab_size
            results.append(result)
            print(f"    Perplexity (test): {result['perplexity']:.2f}")

        # KenLM model
        print(f"\n  n={n}, smoothing=modified_kn (KenLM)", flush=True)
        result = train_and_evaluate_kenlm(
            train_sents, test_sents, n, model_name="bpe"
        )
        result['tokenization'] = 'bpe'
        result['bpe_vocab_size'] = vocab_size
        results.append(result)
        print(f"    Perplexity (test): {result['perplexity']:.2f}")

    return results


def print_summary(results: List[Dict]):
    """Print summary table of results."""
    print("\n" + "=" * 75)
    print("EXPERIMENT RESULTS SUMMARY")
    print("=" * 75)

    sorted_results = sorted(results, key=lambda x: x['perplexity'])

    print(f"\n{'Rank':<5} {'Token':<6} {'N':<3} {'Smoothing':<15} {'Perplexity':<12} {'Vocab':<8}")
    print("-" * 60)

    for i, r in enumerate(sorted_results, 1):
        ppl_str = f"{r['perplexity']:.2f}" if r['perplexity'] < float('inf') else "inf"
        print(f"{i:<5} {r['tokenization']:<6} {r['ngram_order']:<3} {r['smoothing']:<15} {ppl_str:<12} {r['vocab_size']:<8}")

    best = sorted_results[0]
    print("\n" + "-" * 60)
    print(f"BEST MODEL: {best['tokenization']} {best['ngram_order']}-gram with {best['smoothing']}")
    print(f"Perplexity: {best['perplexity']:.2f}")


def save_results(results: List[Dict], filepath: str = "experiment_results.json"):
    """Save results to JSON file."""
    output = {
        'timestamp': datetime.now().isoformat(),
        'experiment_config': {
            'preprocessing': {
                'lowercase': True,
                'number_normalization': '<NUM>',
                'unk_threshold': 2,
                'sentence_boundaries': ['<s>', '</s>']
            },
            'evaluation_set': 'test',
            'ngram_orders': [2, 3, 4],
            'smoothing_methods': ['laplace', 'witten_bell', 'modified_kn'],
            'tokenization_types': ['word', 'bpe'],
            'tools': {
                'laplace': 'NLTK',
                'witten_bell': 'NLTK',
                'modified_kn': 'KenLM'
            }
        },
        'results': results
    }

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\nResults saved to {filepath}")


def main():
    """Run all experiments."""
    print("N-gram Language Model Experiments")
    print("=" * 60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    all_results = []

    word_results = run_word_experiments()
    all_results.extend(word_results)

    bpe_results = run_bpe_experiments(vocab_size=5000)
    all_results.extend(bpe_results)

    print_summary(all_results)
    save_results(all_results)

    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
