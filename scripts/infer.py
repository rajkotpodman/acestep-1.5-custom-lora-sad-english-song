import argparse, os, sys, time, torch

def main():
    p = argparse.ArgumentParser(description="ACE-Step 1.5 Custom LoRA Inference")
    p.add_argument("--project-root", default="/kaggle/working/ACE-Step-1.5")
    p.add_argument("--lora-path", default="./lora_weights/final")
    p.add_argument("--output-dir", default="./outputs")
    p.add_argument("--caption", default="custom style song, very sad emotional English ballad, slow tempo, melancholic vocals, piano and soft strings")
    p.add_argument("--lyrics", default="[Verse]\nWalking through the shadows of yesterday\nEvery single word you forgot to say\n[Chorus]\nNow I am standing in the pouring rain\nHolding onto memories and quiet pain")
    p.add_argument("--duration", type=int, default=45)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--batch-size", type=int, default=1)
    args = p.parse_args()

    os.environ["ACESTEP_DTYPE"] = args.dtype
    sys.path.insert(0, os.path.abspath(args.project_root))
    from acestep.handler import AceStepHandler
    from acestep.llm_inference import LLMHandler
    from acestep.inference import GenerationParams, GenerationConfig, generate_music

    os.makedirs(args.output_dir, exist_ok=True)
    dit = AceStepHandler()
    dit.initialize_service(project_root=os.path.abspath(args.project_root), config_path="acestep-v15-turbo", device="cuda", offload_to_cpu=True)
    print("LoRA Load:", dit.load_lora(os.path.abspath(args.lora_path)))
    print("LoRA Scale:", dit.set_lora_scale(args.scale))

    if args.dtype == "float32":
        dit.dtype = torch.float32
        for name in ["model", "vae", "text_encoder"]:
            mod = getattr(dit, name, None)
            if mod is not None and hasattr(mod, "to"):
                mod.to(torch.float32)

    llm = LLMHandler()
    llm.initialize(checkpoint_dir=os.path.join(os.path.abspath(args.project_root), "checkpoints"), lm_model_path="acestep-5Hz-lm-1.7B", backend="pt", device="cuda", offload_to_cpu=True)

    params = GenerationParams(caption=args.caption, lyrics=args.lyrics, duration=args.duration)
    t0 = time.time()
    generate_music(dit, llm, params, GenerationConfig(batch_size=args.batch_size), save_dir=os.path.abspath(args.output_dir))
    print(f"Done in {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()
