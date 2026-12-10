# Project instructions

- Keep model loading and training within the configured 6 GB VRAM ceiling. QLoRA training and the base model smoke check must load in 4-bit.
- Never use `data/eval/` as an input to QA generation or training. The evaluation runner may read the frozen set read-only; do not create, edit, or delete its contents.
- Never commit source documents, generated model weights, adapter files, or evaluation rows. These paths are ignored by Git.
- Store runtime and training parameters in `configs/pipeline.yaml`; avoid module-specific hard-coded values when a setting belongs in configuration.
- Add or update `tests/test_<module>.py` for each module change. Keep all train/test splitting document-level and prevent held-out sources from entering generated QA or fine-tuning data.
- Ask for human review of generated QA and RAFT spot checks before using candidate files for training.
