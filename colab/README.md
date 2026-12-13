# Google Colab pretraining

The notebook `literary_editor_pretraining.ipynb` is a portable copy for the first-stage scratch pretraining experiment. It does not depend on a local repository checkout or cluster access. It streams FineWeb-2 `rus_Cyrl`, builds a 5,000-document sample, trains a BPE tokenizer from the training split, initializes a small random GPT-2-style model, runs a short training experiment, and analyzes held-out loss/perplexity and fixed-prompt generations.

## Run it

1. Open [Google Colab](https://colab.research.google.com/) and upload `literary_editor_pretraining.ipynb` from this folder.
2. Select **Runtime → Change runtime type → T4 GPU** (or another GPU offered to your account), then save.
3. Run cells from the top in order. Approve Google Drive access when prompted. If Drive mounts, the notebook saves data, tokenizer, checkpoints, and metrics under `MyDrive/literary_editor_colab/pretrain_run_001/`. If mounting fails, it continues on temporary Colab storage and downloads a ZIP bundle with the final checkpoint, metrics, and loss plot at the end; save that ZIP before disconnecting.
4. Allow the FineWeb-2 streaming cell to finish. It fetches up to 5,000 documents; later runs reuse the saved Parquet splits in Drive.
5. Keep the starter settings for the first run (`MAX_STEPS=300`, `BATCH_SIZE=4`). If CUDA runs out of memory, change `BATCH_SIZE` to 2 or 1 and rerun from the model initialization cell.
6. Review the final loss plot and printed JSON. Compare initial and final validation loss/perplexity, then inspect the test metrics and the fixed-prompt generations. The test split is evaluated once at the end.
7. To preserve/share results, save the automatically downloaded results ZIP (it includes `results.json`, `metrics.json`, `loss_curve.png`, and the final checkpoint). With Drive mounted, those files are also in the Drive run folder. Do not upload dataset files or checkpoints to GitHub.

The first run trains a small model from random weights on general web text. It checks the training pipeline and provides an initial learning signal; it does not measure literary editing quality. The existing repo-stage notebooks are ignored by Git as requested; this Colab copy is outside that ignore rule.
