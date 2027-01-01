# J.A.N.E. Neural Core 1.0

A starter project for fine-tuning a Qwen instruction model with LoRA/QLoRA and integrating the resulting adapter behind a private inference endpoint.

## What is included
- `app/app.py`: latest J.A.N.E. Streamlit application supplied for this package.
- `configs/training.yaml`: model and LoRA training configuration.
- `data/raw/example.jsonl`: illustrative schema examples only; review and replace before training.
- `scripts/validate_dataset.py`: validates the JSONL conversation format.
- `scripts/prepare_dataset.py`: creates train/validation splits from approved examples.
- `scripts/train_lora.py`: QLoRA fine-tuning entry point.
- `scripts/evaluate.py`: basic generation smoke test for base model or adapter.
- `scripts/merge_adapter.py`: optional adapter merge utility.
- `app_integration/jane_neural_client.py`: OpenAI-compatible endpoint client.
- `app_integration/integration_notes.md`: safe integration sequence.
- `tests/test_dataset.py`: dataset validation tests.

## Important
The adapter has **not** been trained by this package. Training requires a suitable GPU and approved data. The example records are illustrative and must not be treated as an approved training dataset. Do not train on private chats, credentials, personal identifiers, confidential code, or copyrighted material unless you have the rights and authorization.

The starter default is `Qwen/Qwen2.5-1.5B-Instruct`. Verify the model's current license, terms, hardware requirements, and suitability before use. Open weights do not mean hosted inference or GPU time is free.

## Setup (GPU environment recommended)
1. Create and activate a Python 3.10 or 3.11 environment.
2. Install dependencies: `pip install -r requirements.txt`.
3. Review `configs/training.yaml` and confirm the model/license/hardware.
4. Replace `data/raw/example.jsonl` with curated, reviewed JSONL examples.
5. Run `python scripts/validate_dataset.py`.
6. Run `python scripts/prepare_dataset.py`.
7. Run `python scripts/train_lora.py`.
8. Run `python scripts/evaluate.py --adapter ./artifacts/jane-lora`.
9. If results are better and safe, optionally merge using `python scripts/merge_adapter.py`.
10. Deploy privately behind an OpenAI-compatible inference API, then integrate using `app_integration/jane_neural_client.py`.

Start with a private endpoint and a disabled feature flag. Do not replace the existing Gemini/media/search/tool paths with the adapter.
