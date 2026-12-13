# Notebook roadmap

These notebooks prepare the Literary Editor experiments stage by stage. Open Jupyter from the repository root so relative paths resolve consistently. Large datasets, tokenizer artifacts, checkpoints, and run outputs belong under ignored `data/` or `artifacts/` directories; do not commit credentials.

| Order | Notebook | Purpose |
|---:|---|---|
| 01 | `01_pretraining_data.ipynb` | Stream, inspect, clean, and split the FineWeb-2 Russian sample. Existing notebook; executed on the 5,000-document sample. |
| 02 | `02_pretraining_tokenizer.ipynb` | Train and inspect a Russian byte-level BPE tokenizer using train documents only. |
| 03 | `03_pretraining_sequences.ipynb` | Tokenize and pack causal-LM blocks without mixing data splits. |
| 04 | `04_pretraining_scratch_model.ipynb` | Initialize a small randomly weighted causal LM and inspect its forward-pass loss. |
| 05 | `05_pretraining_smoke_run.ipynb` | Optional tiny scratch-model and ruGPT3-small pipeline smoke runs. |
| 06 | `06_pretraining_evaluation.ipynb` | Compare pretraining checkpoints, held-out loss/perplexity, and fixed-prompt generations. |
| 07 | `07_midtraining_data.ipynb` | Audit literary source provenance and split by complete work. |
| 08 | `08_format_following_sft.ipynb` | Build and review instruction–draft–target editing examples. |
| 09 | `09_reasoning_sft.ipynb` | Optional analysis-and-revision-plan distillation experiment. |
| 10 | `10_preference_optimization_dpo.ipynb` | Turn rankings into chosen/rejected pairs while controlling leakage. |
| 11 | `11_rlvr_multistep.ipynb` | Prototype verifiers and a real feedback/revision rollout contract. |
| 12 | `12_end_to_end_evaluation.ipynb` | Compare stage checkpoints and prompting baselines on held-out drafts. |

## Run policy

The new notebooks are prepared but unexecuted. Training flags default to `False`. First run the data/tokenizer preparation cells on the small sample, inspect their outputs, then enable only smoke-scale updates. Full training is a separate, explicitly sized job; cluster training should run from scripts and Slurm jobs rather than keeping a notebook kernel alive.

The current ruGPT3-small checkpoint is a continued-pretraining baseline. The scratch-model notebooks remain a separate educational experiment; do not treat the baseline checkpoint as a scratch-trained model. Exact author lists, corpus licenses, teacher model, final hyperparameters, and cluster job sizes remain undecided.
