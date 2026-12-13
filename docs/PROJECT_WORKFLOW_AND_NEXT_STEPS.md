# Literary Editor: project workflow and next steps

Updated: 13 December 2026

This document is the project handoff for a fresh chat. It records the project goal, current experiments, cluster workflow, and the next implementation plan. The attached project brief remains the source for the intended training pipeline; this file records the current working decisions and operational knowledge.

## Project goal

Build a Russian literary editor that improves the literary quality of a draft while preserving its meaning, plot, characters, narrative perspective, and other details. The target is a shared literary style learned from the selected authors, followed by adaptation to the user's preferences. The goal is not individual-author style switching unless explicitly requested.

The project is an experimental training pipeline:

1. Pretrain from scratch, or select a suitable Russian-capable pretrained base.
2. Midtrain with continued language-model training on selected literary works.
3. Supervised format-following training (SFT) for draft-to-literary-edit behavior.
4. Optionally compare reasoning-augmented SFT.
5. Compare automatic style preferences, personal preferences, and their combination with DPO.
6. Optionally study information-preserving, genuinely multi-step RLVR.

Do not treat every stage as automatically beneficial. Keep a prompting baseline and compare stage checkpoints on held-out drafts. Exact authors, corpus, model, teacher, and training settings remain user decisions unless explicitly settled below.

## Current status

### Data and cluster

- Cluster host alias: aphroditi; account: cy26ds1.
- Project root: /onyx/data/p406/literary-editor. Keep all cluster project work under this directory.
- Repo source: public GitHub repository at https://github.com/Goshective/CSAI3-NLP-Literary-Editor.
- Staged FineWeb-2 sample: data/staged/fineweb2_ru_5000doc_20261206, with 4,500 train, 250 validation, and 250 test documents. The Parquet files and manifest were staged without deleting originals and their checksums were verified.
- The project uses the shared p406 allocation. A100 preflight succeeded on an NVIDIA A100-SXM4-40GB; CUDA/PyTorch and BF16 were available.
- HF cache, staged data, environments, run logs, and model checkpoints belong under ignored data/ paths. Do not copy model weights, datasets, HF credentials, SSH keys, or tokens into Git.

### Pretraining experiments

Runs use the same staged FineWeb-2 documents but different tokenizers, so losses/perplexities across the scratch and ruGPT3 runs are not directly comparable.

| Experiment | Training | Best validation | Test | Observation |
|---|---:|---:|---:|---|
| Random-init scratch baseline | 1 pass; 5.60M tokens | 5.833 | 5.853 | Learned Russian-like continuations, but strongly repeated phrases. |
| Scratch continuation | 4 more passes; 22.42M additional tokens | 5.109 at added epoch 4 | 5.108 | Loss improved, but generated prose remained incoherent and repetitive under greedy decoding. |
| ruGPT3-medium continuation | 3 passes; 15.06M tokens | 3.045 at epoch 1 | 3.075 on the best checkpoint | Validation worsened after epoch 1 while training loss continued to fall, indicating overfitting on this small sample. |
| Scratch continuation round two | 5 more passes; 28.02M additional tokens | 4.926 at added epoch 5 | 4.921 | Validation continued to improve, but generation still had repetition and poor coherence. |

Generation was compared on two fixed Russian prompts. Repetition-aware sampling used temperature 0.8, top-p 0.9, repetition penalty 1.15, and no repeated three-grams. It removed repeated three-grams in these examples, but did not make scratch output coherent. ruGPT3-medium produced more coherent examples under controlled sampling; greedy decoding still repeated. These decoding settings are an evaluation/control, not a substitute for better training data or validation.

Current run artifacts:

- Scratch base run: data/runs/pretrain_scratch_fineweb2_5k_seed42_002.
- First longer scratch run: data/runs/pretrain_scratch_fineweb2_5k_seed42_5epoch_001.
- Second longer scratch run: data/runs/pretrain_scratch_fineweb2_5k_seed42_10epoch_001.
- Russian-pretrained run: data/runs/pretrain_rugpt3medium_fineweb2_5k_seed42_001.
- ruGPT3 best-checkpoint test and generation: best_evaluation.json inside that run directory.

The latest scratch Slurm job 508810 completed successfully with exit code 0. Its best checkpoint was the fifth additional epoch; the final held-out test loss was 4.921 (perplexity about 137.2). This still is not sufficient evidence to select the scratch model as the editor's base. Treat scratch training as the educational pipeline experiment. The ruGPT3-medium experiment is the stronger current base candidate, but confirm its usage terms before redistributing its weights. Qwen3-1.7B-Base is another candidate to evaluate later; no final base-model decision has been made.

### Source files

The source and Slurm scripts are now copied into this local repo:

- scripts/pretrain_scratch.py — initial random-init baseline.
- scripts/longer_pretrain.py — longer scratch continuation and Russian-pretrained continuation; selects the best validation checkpoint and evaluates its test split.
- scripts/evaluate_rugpt3_best.py — held-out evaluation of the best ruGPT3 checkpoint.
- jobs/ — A100 Slurm submission scripts for those runs.
- requirements-aphroditi.txt — cluster Python dependencies.

The active development workflow is local-first: edit and commit source on the laptop, push from the laptop's GitHub authentication, then fast-forward the cluster checkout. Keep data and checkpoints on Aphroditi. Do not store a personal GitHub private key or token under the shared project directory. Public clone/pull can use HTTPS without credentials; push still requires write authorization.

## Aphroditi operating instructions

### Connect and work

1. Connect with ssh aphroditi. The login node is for editing, Git, data inspection, and job submission; do not run long CPU/GPU training on it.
2. Use only /onyx/data/p406/literary-editor for project files, environments, data, caches, logs, and outputs.
3. The shared project data is available through data_p406, but this project has its own directory under it. Do not inspect unrelated project data unless the user specifically asks.
4. Stage new datasets into unique subdirectories. Keep original copies. Verify SHA256 checksums after transfer. Never use delete or overwrite synchronization for data.
5. Put all run output under data/runs/<unique-run-name>. Data and output paths are Git-ignored.

### A100 jobs

Use the existing batch-script pattern in jobs/: request account p406, partition a100, one GPU, CPUs and memory explicitly, and a bounded wall time. The tested module is PyTorch/2.9.1-foss-2024a-CUDA-13.1.0; activate the project .venv after loading it. Write Slurm stdout/stderr to data/runs. Submit with sbatch, inspect with squeue --me, and check completed jobs with sacct. Cancel idle jobs with scancel so allocation time is returned.

Do not keep a persistent GPU allocation idle for editing. Use VS Code on the login node and batch jobs for training. A short interactive allocation is for bounded diagnostics only.

### Python environment and secrets

- The project environment is .venv under the cluster repo. The login node may not have a system python command on PATH; use the venv interpreter for project commands.
- GPU jobs need the PyTorch module loaded before activating .venv.
- The staged public HF model downloaded without a personal token. Avoid placing HF_TOKEN in the project or a shared path. If a gated artifact is ever required, use a non-persistent, least-privilege credential method and do not print it or commit it.
- Keep any SSH key on the laptop. For GitHub pushes, use the laptop's credential setup.

### Local-to-cluster Git routine

1. Edit and review source in the local repository.
2. Run syntax checks and the requested local verification. Do not add datasets, caches, checkpoints, logs, tokens, or SSH files.
3. Commit only intended source/docs/notebooks. Inspect git status and the staged diff first.
4. Push from the laptop to the public GitHub repo.
5. On Aphroditi, fetch and fast-forward the intended branch after preserving any uncommitted code in the local commit. Keep the cluster working tree clean before starting a new job.
6. Confirm the cluster commit hash matches the pushed commit.

The cluster checkout had previously been on codex/pretrain-scratch-a100 with the first trainer files staged and later experiment files untracked. Those source files have now been copied locally; after the local commit is pushed, reconcile the cluster checkout to the pushed branch and verify it is clean. Do not reset or clean data/ paths.

## Next implementation plan: Midtrain / continued pretraining

The next substantive model stage is continued pretraining on selected literary works. Build the dataset and evaluation protocol before submitting a long GPU job.

### Step 1: settle the midtrain corpus inputs

- Ask the user to confirm the target authors and, where possible, the specific works or editions.
- Record provenance, source URL, author, title, edition, language, and license/usage basis for every work.
- Use public-domain or appropriately licensed material. Do not assume that a work is reusable simply because a copy is online.
- Keep a corpus manifest with source checksums and a note describing any OCR or text cleanup.
- If author/edition choices are not ready, implement the ingestion and manifest schema first; do not silently select authors.

### Step 2: prepare a clean literary dataset

- Preserve downloaded originals under a unique data/raw/literature/<corpus-id>/ directory.
- Normalize to UTF-8 and remove site boilerplate, page headers, footers, and obvious OCR artifacts while preserving paragraph and chapter boundaries.
- Deduplicate exact and near-duplicate passages. Keep a record of removal counts and rules.
- Split by complete work before creating chunks. Keep all chunks, rewrites, and derived examples from a work in the same split.
- Create train, validation, and test splits at the work level. If there are enough works, include both held-out works by represented authors and a separately reported author-held-out check.
- Save split manifests and checksums; never use validation/test passages for training or teacher-generated examples.
- Produce a data report: document/work counts, characters/tokens, language/OCR checks, duplicates, split composition, and licensing metadata.

### Step 3: select the continuation base and tokenizer

- Compare the current scratch model and ruGPT3-medium on the same held-out literary prompts and general-Russian prompts, using the same decode settings.
- Prefer the Russian-pretrained checkpoint for a useful continued-pretraining candidate if it remains stronger in held-out evaluation; keep scratch results as the educational baseline.
- Confirm model license/usage terms before distributing weights. Keep base-model source and revision in run_config.json.
- Do not silently substitute Qwen or another model. If evaluating Qwen3-1.7B-Base, create a separately named experiment and verify memory on A100 before full-parameter training; parameter-efficient tuning is an option if full training does not fit.
- Record tokenizer identity and context length. Do not compare raw perplexity across tokenizers as if it were the same scale.

### Step 4: run a bounded midtrain pilot

- Add a dedicated script and Slurm job rather than embedding long training in a notebook.
- Start with a small, reproducible pilot on the literary train split; use a fixed seed, BF16 on A100, a validation-based scheduler/checkpoint policy, and resumable checkpoints.
- Log train and validation loss by step/epoch, learning rate, tokens seen, wall time, GPU memory, model revision, data manifest, and effective context/batch.
- Keep a general-Russian validation set as a guard against catastrophic loss of general language capability.
- Evaluate the literary validation set at regular checkpoints; evaluate the literary test and general test only after selecting the checkpoint.
- Use the same fixed generation prompts and both greedy and controlled sampling for comparison. Add human review for style and meaning; automatic loss alone cannot measure literary quality.
- Stop or roll back if validation worsens, generations degrade, or the model memorizes passages. Save the best validation checkpoint and a separate final checkpoint if useful.

### Step 5: gate the result before SFT

Compare the base and midtrained checkpoints on:

- held-out literary and general-Russian loss/perplexity (reported separately);
- fixed-prompt literary continuation quality and unwanted repetition;
- preservation of facts and narrative perspective in short edits;
- qualitative memorization checks against training works;
- blind human preference where possible.

Continue to SFT only if the midtrained checkpoint is useful or the educational objective requires the stage. Preserve the base checkpoint as the control.

## Following stages after Midtrain

### Format-following SFT

- Construct Russian examples with an instruction, a simplified/draft passage, and the original literary passage as the target.
- The teacher-generated draft must preserve the source passage's events, names, facts, and perspective while reducing its literary quality. Validate a sample manually.
- Split source works before generating synthetic variants; all variants inherit the source work's split.
- Keep a schema such as example_id, source_work_id, split, instruction, draft_input, target_edit, provenance, and review_status.
- Compare prompting baseline with full SFT or LoRA/QLoRA from the chosen continued-pretraining checkpoint.

### Optional reasoning SFT

- First show that ordinary SFT works. Then compare a separate analysis-and-revision-plan condition.
- Analysis and plans must be grounded in the draft and actionable; the model must not rely on hidden reference text at inference.
- Measure whether the intermediate reasoning improves edits, not just whether it produces plausible analysis.

### DPO and personal preferences

- Generate multiple candidate edits for the same draft. Keep meaning preservation and general quality comparable when testing style preferences.
- Compare automatic shared-style preferences, personal rankings, and their combination from a common SFT checkpoint.
- Start with a manageable batch of roughly 200 manually ranked drafts, as a pilot target from the brief, not a fixed requirement. Allow ties and skip poor examples.
- Keep ranked variants and preference pairs within the source draft's split. Evaluate with blind pairwise comparisons and information-preservation checks.

### Optional multistep RLVR

- Only proceed if verifiers are reliable and SFT/DPO evaluation identifies a concrete preservation problem.
- Prototype entity/date/number checks with Russian normalization and human audits before training.
- A real multistep experiment must return verification feedback to the model and allow a revision action; a single answer containing analysis is not a multistep environment.
- Guard against reward hacking by copying the draft. Report verifier errors and literary-quality tradeoffs.

## Decisions that remain open

- Which authors and works form the literary corpus, and their licenses.
- Final base model and whether ruGPT3-medium's usage terms are acceptable.
- Whether to include reasoning-augmented SFT, DPO variants, RLVR, or long-context work.
- Teacher model and budget for synthetic-data generation.
- Final training scale and cluster GPU partition.

## Handoff rule

For a cleared chat, read this file and the original literary_editor_project.md first. Resume with Midtrain corpus planning and implementation; check the current Git commit, Slurm queue, and latest run artifacts before repeating work. Preserve the local-first Git workflow and keep all cluster training/data work under the project directory.
