"""One deterministic full pass of scratch causal-LM pretraining on staged text."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import transformers
from transformers import GPT2Config, GPT2LMHeadModel

SPECIAL_TOKENS = ["<|unk|>", "<|endoftext|>"]
PROMPT = "В тот вечер писатель вернулся домой и"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Resume from latest complete checkpoint in run-dir.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab-size", type=int, default=16_384)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--embedding-size", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False


def read_split(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing staged split: {path}")
    frame = pd.read_parquet(path, columns=["text"])
    frame = frame.loc[frame["text"].map(lambda value: isinstance(value, str) and bool(value.strip()))]
    if frame.empty:
        raise ValueError(f"No usable text documents in {path}")
    return frame.reset_index(drop=True)


def get_tokenizer(train_frame: pd.DataFrame, run_dir: Path, vocab_size: int, resume: bool) -> Tokenizer:
    tokenizer_path = run_dir / "tokenizer" / "tokenizer.json"
    if tokenizer_path.exists():
        return Tokenizer.from_file(str(tokenizer_path))
    if resume:
        raise FileNotFoundError("Cannot resume: run tokenizer artifact is missing.")

    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    texts = (text for text in train_frame["text"].astype(str) if text.strip())
    tokenizer.train_from_iterator(texts, trainer=trainer, length=len(train_frame))
    tokenizer.save(str(tokenizer_path))
    return tokenizer


def make_blocks(frame: pd.DataFrame, tokenizer: Tokenizer, context_length: int, cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        blocks = np.load(cache_path, mmap_mode="r")
        if blocks.ndim != 2 or blocks.shape[1] != context_length:
            raise ValueError(f"Invalid cached block shape at {cache_path}: {blocks.shape}")
        return blocks

    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise ValueError("Tokenizer is missing <|endoftext|>.")
    token_ids: list[int] = []
    for text in frame["text"].astype(str):
        ids = tokenizer.encode(text).ids
        if ids:
            token_ids.extend(ids)
            token_ids.append(eos_id)
    usable = len(token_ids) // context_length * context_length
    if usable < context_length:
        raise ValueError(f"Not enough tokens to make a block for {cache_path.stem}.")
    blocks = np.asarray(token_ids[:usable], dtype=np.uint32).reshape(-1, context_length)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, blocks, allow_pickle=False)
    os.replace(temporary, cache_path)
    return np.load(cache_path, mmap_mode="r")


def evaluate(model: GPT2LMHeadModel, blocks: np.ndarray, batch_size: int, device: torch.device) -> float:
    model.eval()
    loss_sum = 0.0
    sequences = 0
    with torch.inference_mode():
        for start in range(0, len(blocks), batch_size):
            batch_np = np.asarray(blocks[start : start + batch_size], dtype=np.int64)
            batch = torch.as_tensor(batch_np, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(input_ids=batch, labels=batch).loss
            loss_sum += float(loss.item()) * len(batch)
            sequences += len(batch)
    model.train()
    return loss_sum / sequences


def generate(model: GPT2LMHeadModel, tokenizer: Tokenizer, eos_id: int, device: torch.device) -> str:
    model.eval()
    input_ids = torch.tensor([tokenizer.encode(PROMPT).ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model.generate(
                input_ids=input_ids,
                max_new_tokens=60,
                do_sample=False,
                eos_token_id=eos_id,
                pad_token_id=eos_id,
            )
    model.train()
    return tokenizer.decode(output[0].tolist())


def latest_checkpoint(run_dir: Path) -> Path:
    pointer = run_dir / "latest-checkpoint.txt"
    if not pointer.is_file():
        raise FileNotFoundError(f"No resumable checkpoint pointer: {pointer}")
    checkpoint = run_dir / pointer.read_text(encoding="utf-8").strip()
    if not (checkpoint / "trainer_state.pt").is_file():
        raise FileNotFoundError(f"Latest checkpoint is incomplete: {checkpoint}")
    return checkpoint


def save_checkpoint(
    run_dir: Path,
    step: int,
    model: GPT2LMHeadModel,
    tokenizer: Tokenizer,
    optimizer: torch.optim.Optimizer,
    order: torch.Tensor,
    next_offset: int,
    tokens_seen: int,
    seed: int,
) -> Path:
    name = f"checkpoint-step-{step:06d}"
    destination = run_dir / name
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {destination}")
    temporary = run_dir / f".{name}.{uuid.uuid4().hex}.tmp"
    if temporary.exists():
        raise FileExistsError(f"Temporary checkpoint already exists: {temporary}")
    temporary.mkdir()
    model.save_pretrained(temporary / "model", safe_serialization=True)
    tokenizer.save(str(temporary / "tokenizer.json"))
    torch.save(
        {
            "step": step,
            "next_offset": next_offset,
            "tokens_seen": tokens_seen,
            "seed": seed,
            "order": order,
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        },
        temporary / "trainer_state.pt",
    )
    os.replace(temporary, destination)
    pointer_tmp = run_dir / ".latest-checkpoint.tmp"
    pointer_tmp.write_text(name + "\n", encoding="utf-8")
    os.replace(pointer_tmp, run_dir / "latest-checkpoint.txt")
    return destination


def main() -> None:
    args = parse_args()
    if args.device != "cuda":
        raise ValueError("This configured experiment requires CUDA and A100 BF16.")
    if args.context_length < 2 or args.batch_size < 1 or args.checkpoint_every < 1:
        raise ValueError("Context length, batch size, and checkpoint interval must be positive.")
    if args.embedding_size % args.heads:
        raise ValueError("embedding-size must be divisible by heads.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to run the A100 job on CPU.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This A100 run requires BF16 support, which this device did not report.")

    args.run_dir = args.run_dir.resolve()
    if args.resume:
        if not args.run_dir.is_dir():
            raise FileNotFoundError(f"Cannot resume missing run directory: {args.run_dir}")
    elif args.run_dir.exists():
        raise FileExistsError(f"Run directory already exists; choose a fresh path or use --resume: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))))
    device = torch.device("cuda")
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(device)
    data_dir = args.data_dir.resolve()
    train_frame = read_split(data_dir / "train.parquet")
    validation_frame = read_split(data_dir / "validation.parquet")
    test_frame = read_split(data_dir / "test.parquet")

    tokenizer = get_tokenizer(train_frame, args.run_dir, args.vocab_size, args.resume)
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise ValueError("Tokenizer has no end-of-document token.")
    token_dir = args.run_dir / "tokenized"
    train_blocks = make_blocks(train_frame, tokenizer, args.context_length, token_dir / "train.npy")
    validation_blocks = make_blocks(validation_frame, tokenizer, args.context_length, token_dir / "validation.npy")
    test_blocks = make_blocks(test_frame, tokenizer, args.context_length, token_dir / "test.npy")

    config_payload = {
        "initialization": "random_scratch",
        "seed": args.seed,
        "dataset_dir": str(data_dir),
        "train_documents": len(train_frame),
        "validation_documents": len(validation_frame),
        "test_documents": len(test_frame),
        "tokenizer_vocab_size": tokenizer.get_vocab_size(),
        "context_length": args.context_length,
        "layers": args.layers,
        "heads": args.heads,
        "embedding_size": args.embedding_size,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "precision": "bfloat16 autocast",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "training_order": "seeded random permutation; one complete pass over train blocks",
        "checkpoint_every_steps": args.checkpoint_every,
        "validation_policy": "all validation blocks before training and at each checkpoint",
        "test_policy": "all test blocks after training only",
    }
    config_path = args.run_dir / "run_config.json"
    if args.resume:
        if not config_path.exists():
            raise FileNotFoundError(f"Cannot resume without {config_path}")
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        if saved_config != config_payload:
            raise ValueError("Resume config differs from the original run; refusing to continue.")
    else:
        write_json(config_path, config_payload)
    print("Run config:", json.dumps(config_payload, ensure_ascii=False), flush=True)
    print("GPU:", torch.cuda.get_device_name(0), "| BF16: supported", flush=True)
    print("Blocks:", {"train": len(train_blocks), "validation": len(validation_blocks), "test": len(test_blocks)}, flush=True)

    if args.resume:
        checkpoint = latest_checkpoint(args.run_dir)
        state = torch.load(checkpoint / "trainer_state.pt", map_location="cpu", weights_only=False)
        model = GPT2LMHeadModel.from_pretrained(checkpoint / "model").to(device)
        order = state["order"].to(dtype=torch.long, device="cpu")
        step = int(state["step"])
        offset = int(state["next_offset"])
        tokens_seen = int(state["tokens_seen"])
        baseline_path = args.run_dir / "baseline.json"
        if not baseline_path.is_file():
            raise FileNotFoundError(f"Cannot resume without {baseline_path}")
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        initial_val_loss = float(baseline["initial_validation_loss"])
        initial_generation = baseline["generation_before"]
    else:
        config = GPT2Config(
            vocab_size=tokenizer.get_vocab_size(),
            n_positions=args.context_length,
            n_ctx=args.context_length,
            n_embd=args.embedding_size,
            n_layer=args.layers,
            n_head=args.heads,
            bos_token_id=eos_id,
            eos_token_id=eos_id,
            pad_token_id=eos_id,
            resid_pdrop=0.1,
            embd_pdrop=0.1,
            attn_pdrop=0.1,
            use_cache=False,
        )
        config._attn_implementation = "eager"
        model = GPT2LMHeadModel(config).to(device)
        order_generator = torch.Generator(device="cpu").manual_seed(args.seed)
        order = torch.randperm(len(train_blocks), generator=order_generator)
        step = 0
        offset = 0
        tokens_seen = 0
        initial_val_loss = evaluate(model, validation_blocks, args.eval_batch_size, device)
        initial_generation = generate(model, tokenizer, eos_id, device)
        write_json(args.run_dir / "baseline.json", {
            "initial_validation_loss": initial_val_loss,
            "generation_before": initial_generation,
        })
        print(f"Initial validation loss: {initial_val_loss:.5f}", flush=True)
        print("Initial fixed-prompt generation:", initial_generation, flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.1)
    if args.resume:
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        print(f"Resuming at step {step}, block offset {offset}/{len(train_blocks)}", flush=True)

    model.train()
    window_loss = 0.0
    window_sequences = 0
    started_at = time.time()
    while offset < len(order):
        end = min(offset + args.batch_size, len(order))
        batch_positions = order[offset:end].numpy()
        batch_np = np.asarray(train_blocks[batch_positions], dtype=np.int64)
        batch = torch.as_tensor(batch_np, device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(input_ids=batch, labels=batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        offset = end
        tokens_seen += int(batch.shape[0] * args.context_length)
        window_loss += float(loss.item()) * len(batch)
        window_sequences += len(batch)

        if step % args.checkpoint_every == 0 or offset == len(order):
            validation_loss = evaluate(model, validation_blocks, args.eval_batch_size, device)
            record = {
                "step": step,
                "blocks_seen": offset,
                "total_train_blocks": len(order),
                "train_loss_window": window_loss / max(window_sequences, 1),
                "validation_loss": validation_loss,
                "tokens_seen": tokens_seen,
                "elapsed_seconds": round(time.time() - started_at, 2),
            }
            with (args.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
                handle.flush()
            checkpoint = save_checkpoint(
                args.run_dir, step, model, tokenizer, optimizer, order, offset, tokens_seen, args.seed
            )
            print("checkpoint:", checkpoint, json.dumps(record), flush=True)
            window_loss = 0.0
            window_sequences = 0

    final_validation_loss = evaluate(model, validation_blocks, args.eval_batch_size, device)
    test_loss = evaluate(model, test_blocks, args.eval_batch_size, device)
    final_generation = generate(model, tokenizer, eos_id, device)
    final_model_dir = args.run_dir / "final_model"
    if final_model_dir.exists():
        raise FileExistsError(f"Refusing to overwrite final model: {final_model_dir}")
    model.config.use_cache = True
    model.save_pretrained(final_model_dir, safe_serialization=True)
    tokenizer.save(str(final_model_dir / "tokenizer.json"))

    parameters = sum(parameter.numel() for parameter in model.parameters())
    results = {
        **config_payload,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "parameter_count": parameters,
        "train_blocks": len(train_blocks),
        "validation_blocks": len(validation_blocks),
        "test_blocks": len(test_blocks),
        "train_tokens_processed": tokens_seen,
        "steps": step,
        "initial_validation_loss": initial_val_loss,
        "final_validation_loss": final_validation_loss,
        "test_loss": test_loss,
        "final_validation_perplexity": math.exp(final_validation_loss),
        "test_perplexity": math.exp(test_loss),
        "prompt": PROMPT,
        "generation_before": initial_generation,
        "generation_after": final_generation,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(args.run_dir / "results.json", results)
    print("FINAL RESULTS", json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
