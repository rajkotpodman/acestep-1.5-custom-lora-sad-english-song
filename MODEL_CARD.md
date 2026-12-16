# Model Card — ACE-Step 1.5 Sad English Song LoRA

- **Developer:** rajkotpodman
- **Base Model:** [ACE-Step 1.5 (`acestep-v15-turbo`)](https://github.com/ACE-Step/ACE-Step-1.5)
- **Adapter Type:** PEFT LoRA (`rank=16`, `alpha=32`, `dropout=0.1`, target modules: `q_proj, k_proj, v_proj, o_proj`)
- **Dataset:** 4 x 30-second sad English ballad clips (`120s` total)
- **Training Setup:** `train.py fixed`, `fp32`, `adafactor` (`lr=1e-4`), `batch_size=1`, `grad_accum=4`, `40 epochs`
- **Metrics:** Initial Loss `1.4490` -> Best Loss `1.0176` (Epoch 30) -> Final Loss `1.1104` (Epoch 40)
- **Usage Note:** Load only on unquantized `acestep-v15-turbo` weights.
