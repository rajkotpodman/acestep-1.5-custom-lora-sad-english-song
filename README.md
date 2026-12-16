# ACE-Step 1.5 Custom LoRA — Sad English Song Style

Custom LoRA adapter fine-tuned on **ACE-Step 1.5** (`acestep-v15-turbo`) using `train.py fixed` mode on a Tesla T4 GPU (`fp32`, Rank 16, Alpha 32, 40 epochs).

## Repository Contents
- `lora_weights/final/`: Fine-tuned LoRA weights (`adapter_model.safetensors`, `adapter_config.json`)
- `custom_dataset.json`: Training dataset metadata
- `run_final_song.py`: 45-second song generation script (`float32` T4-safe)
- `samples/sample_45s_sad_english_song.flac`: Generated 45-second sad English ballad sample
