# ACE-Step 1.5 Custom LoRA — Sad English Ballad Style

[![CI Validation](https://github.com/rajkotpodman/acestep-1.5-custom-lora-sad-english-song/actions/workflows/ci.yml/badge.svg)]([https://github.com/rajkotpodman/acestep-1.5-custom-lora-sad-english-song/actions/workflows/ci.yml](https://github.com/rajkotpodman/acestep-1.5-custom-lora-sad-english-song/actions/workflows/ci.yml))
[![Release](https://img.shields.io/github/v/release/rajkotpodman/acestep-1.5-custom-lora-sad-english-song)](https://github.com/rajkotpodman/acestep-1.5-custom-lora-sad-english-song/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base%20Model-ACE--Step%201.5%20Turbo-blue)](https://github.com/ACE-Step/ACE-Step-1.5)

Fine-tuned **LoRA adapter** for **ACE-Step 1.5** (`acestep-v15-turbo`), trained on a Kaggle **Tesla T4 (15 GB VRAM)** GPU in `float32` precision using the corrected `train.py fixed` pipeline.

## Quickstart

### 1. Clone Repository
```bash
git clone [https://github.com/rajkotpodman/acestep-1.5-custom-lora-sad-english-song.git](https://github.com/rajkotpodman/acestep-1.5-custom-lora-sad-english-song.git)
cd acestep-1.5-custom-lora-sad-english-song
```

### 2. Run CLI Inference
Keep `--dtype float32` on Tesla T4 / pre-Ampere GPUs to avoid `float16` NaN overflow:
```bash
python scripts/infer.py --project-root /path/to/ACE-Step-1.5 --lora-path ./lora_weights/final --scale 1.0 --duration 45 --dtype float32 --output-dir ./outputs
```

### 3. Use in ACE-Step 1.5 Gradio UI
1. Initialize `acestep-v15-turbo` with **Quantization = None (Disabled)**.
2. Paste the full path to `lora_weights/final` in **LoRA Path** and click **Load LoRA**.
3. Enable **Use LoRA**, set **LoRA Scale** between `0.8` and `1.2`, and include `"custom style song, very sad emotional English ballad"` in your caption.

## Documentation
- [Model Card](MODEL_CARD.md)
- [Changelog](CHANGELOG.md)
- [Contributing Guide](CONTRIBUTING.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)
- [Security Policy](SECURITY.md)
- [License](LICENSE)
