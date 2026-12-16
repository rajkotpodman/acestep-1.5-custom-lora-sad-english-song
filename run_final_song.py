
import os, sys, time, torch
os.environ["ACESTEP_DTYPE"] = "float32"
sys.path.insert(0, "/kaggle/working/ACE-Step-1.5")

from acestep.handler import AceStepHandler
from acestep.llm_inference import LLMHandler
from acestep.inference import GenerationParams, GenerationConfig, generate_music

PROJECT_ROOT = "/kaggle/working/ACE-Step-1.5"
LORA_PATH = "/kaggle/working/ACE-Step-1.5/lora_output/final"
OUT_DIR = "/kaggle/working/final_songs_out"
os.makedirs(OUT_DIR, exist_ok=True)

dit_handler = AceStepHandler()
dit_handler.initialize_service(
    project_root=PROJECT_ROOT,
    config_path="acestep-v15-turbo",
    device="cuda",
    offload_to_cpu=True,
)

dit_handler.load_lora(LORA_PATH)
dit_handler.set_lora_scale(1.0)

dit_handler.dtype = torch.float32
for name in ["model", "vae", "text_encoder"]:
    mod = getattr(dit_handler, name, None)
    if mod is not None and hasattr(mod, "to"):
        mod.to(torch.float32)

llm_handler = LLMHandler()
llm_handler.initialize(
    checkpoint_dir=os.path.join(PROJECT_ROOT, "checkpoints"),
    lm_model_path="acestep-5Hz-lm-1.7B",
    backend="pt",
    device="cuda",
    offload_to_cpu=True,
)

params = GenerationParams(
    caption="custom style song, very sad emotional English ballad, slow tempo, melancholic vocals, piano and soft strings",
    lyrics="[Verse 1]\nWalking through the shadows of yesterday\nEvery single word you forgot to say\n[Chorus]\nNow I am standing in the pouring rain\nHolding onto memories and quiet pain\n[Verse 2]\nTime moves on but my heart stays behind\nSearching for a peace I can never find",
    duration=45,
)
config = GenerationConfig(batch_size=1)

t0 = time.time()
generate_music(dit_handler, llm_handler, params, config, save_dir=OUT_DIR)
print(f"Done in {time.time() - t0:.1f}s")
