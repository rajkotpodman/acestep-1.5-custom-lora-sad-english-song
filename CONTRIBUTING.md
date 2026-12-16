# Contributing

1. Fork the repository and create a branch (`git checkout -b feat/improvement`).
2. Never commit large `.pt` tensors, raw audio datasets, or base model checkpoints.
3. Validate syntax before opening a Pull Request:
```bash
python -m py_compile scripts/infer.py run_final_song.py run_sad_test.py
python -m json.tool custom_dataset.json > /dev/null
python -m json.tool lora_weights/final/adapter_config.json > /dev/null
```
