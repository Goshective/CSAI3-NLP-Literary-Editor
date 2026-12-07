"""Run a tiny continued-pretraining smoke test on a local FineWeb-2 sample."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL = "ai-forever/rugpt3small_based_on_gpt2"
DEFAULT_PROMPT = "Я открыл окно и увидел, что"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/fineweb2_ru/train.parquet"))
    parser.add_argument("--validation-file", type=Path, default=Path("data/processed/fineweb2_ru/validation.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/runs/rugpt3small_smoke"))
    parser.add_argument("--train-docs", type=int, default=128)
    parser.add_argument("--validation-docs", type=int, default=32)
    parser.add_argument("--seq-length", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def read_texts(path: Path, limit: int) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset split not found: {path}")
    frame = pd.read_parquet(path, columns=["text"])
    return [text for text in frame["text"].head(limit).tolist() if isinstance(text, str) and text.strip()]


def make_blocks(texts: list[str], tokenizer, seq_length: int) -> torch.Tensor:
    token_ids: list[int] = []
    eos_id = tokenizer.eos_token_id
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            token_ids.extend(ids)
            if eos_id is not None:
                token_ids.append(eos_id)

    usable_tokens = len(token_ids) // seq_length * seq_length
    if usable_tokens == 0:
        raise ValueError(
            f"The selected documents contain fewer than {seq_length} tokens. "
            "Increase the document limit or lower --seq-length."
        )
    return torch.tensor(token_ids[:usable_tokens], dtype=torch.long).view(-1, seq_length)


def evaluate(model, blocks: torch.Tensor, batch_size: int, max_batches: int, device: torch.device) -> float:
    model.eval()
    weighted_loss = 0.0
    observed_sequences = 0
    limit = min(len(blocks), batch_size * max_batches)
    with torch.inference_mode():
        for start in range(0, limit, batch_size):
            batch = blocks[start : start + batch_size].to(device)
            loss = model(input_ids=batch, labels=batch).loss
            weighted_loss += loss.item() * len(batch)
            observed_sequences += len(batch)
    model.train()
    return weighted_loss / observed_sequences


def generate_sample(model, tokenizer, prompt: str, device: torch.device) -> str:
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=48,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0], skip_special_tokens=True)


def main() -> None:
    args = parse_args()
    if args.seq_length < 2 or args.steps < 1 or args.batch_size < 1:
        raise ValueError("seq-length must be >= 2, and steps/batch-size must be positive.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.cpu_threads))

    device = choose_device()
    print(f"Device: {device}")
    print(f"Loading {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id).to(device)
    model.config.use_cache = False

    train_texts = read_texts(args.train_file, args.train_docs)
    validation_texts = read_texts(args.validation_file, args.validation_docs)
    train_blocks = make_blocks(train_texts, tokenizer, args.seq_length)
    validation_blocks = make_blocks(validation_texts, tokenizer, args.seq_length)
    print(
        f"Prepared {len(train_texts)} train docs ({len(train_blocks)} blocks) and "
        f"{len(validation_texts)} validation docs ({len(validation_blocks)} blocks)."
    )

    initial_validation_loss = evaluate(
        model, validation_blocks, args.batch_size, args.eval_batches, device
    )
    before_text = generate_sample(model, tokenizer, DEFAULT_PROMPT, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    model.train()
    for step in range(1, args.steps + 1):
        sample_indices = torch.randint(len(train_blocks), (args.batch_size,))
        batch = train_blocks[sample_indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=batch, labels=batch).loss
        loss.backward()
        optimizer.step()
        print(f"step {step:>3}/{args.steps}: train_loss={loss.item():.4f}")

    final_validation_loss = evaluate(
        model, validation_blocks, args.batch_size, args.eval_batches, device
    )
    after_text = generate_sample(model, tokenizer, DEFAULT_PROMPT, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output_dir / "checkpoint"
    model.config.use_cache = True
    model.save_pretrained(checkpoint_dir, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint_dir)

    results = {
        "model_id": args.model_id,
        "device": str(device),
        "train_file": str(args.train_file),
        "validation_file": str(args.validation_file),
        "train_documents_used": len(train_texts),
        "validation_documents_used": len(validation_texts),
        "train_blocks": len(train_blocks),
        "validation_blocks": len(validation_blocks),
        "sequence_length": args.seq_length,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "training_tokens_seen": args.steps * args.batch_size * args.seq_length,
        "learning_rate": args.learning_rate,
        "initial_validation_loss": initial_validation_loss,
        "final_validation_loss": final_validation_loss,
        "perplexity_before": float(torch.exp(torch.tensor(initial_validation_loss))),
        "perplexity_after": float(torch.exp(torch.tensor(final_validation_loss))),
        "prompt": DEFAULT_PROMPT,
        "generation_before": before_text,
        "generation_after": after_text,
        "checkpoint_dir": str(checkpoint_dir),
    }
    results_path = args.output_dir / "results.json"
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Validation loss: {initial_validation_loss:.4f} -> {final_validation_loss:.4f}")
    print(f"\nBefore training:\n{before_text}\n")
    print(f"After training:\n{after_text}\n")
    print(f"Saved checkpoint: {checkpoint_dir}")
    print(f"Saved metrics: {results_path}")


if __name__ == "__main__":
    main()
