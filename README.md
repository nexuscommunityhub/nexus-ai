# NEXUS AI — Coding Foundation Model

Experimental from-scratch language-model research focused on code. This first milestone validates
the training pipeline; it is not intended to match Claude or other large commercial models.

## Base 0.1
- Define a small decoder-only Transformer.
- Initialize weights from scratch.
- Add tokenizer/data pipeline in later steps.
- Train and evaluate in a cloud notebook.
- Save and restore checkpoints.

A phone is only the control device. Training requires a suitable cloud runtime; free GPU access,
memory, and session duration are not guaranteed.

Use code and documentation whose licenses permit the intended use. Remove secrets and personal
data, deduplicate data, and keep a separate evaluation set. Never execute generated code with
unrestricted access to personal files, credentials, or production systems.

## Quick start
```bash
python -m pip install -r requirements.txt
python -m pytest
```

This scaffold is a research prototype, not a production coding assistant.
