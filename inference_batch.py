import os, time, glob, re
import torch
from diffusers import StableDiffusionInstructPix2PixPipeline, UNet2DConditionModel, EulerAncestralDiscreteScheduler
from PIL import Image


def run_generation(
    unet_path,
    base_model,
    input_dir,
    output_dir=None,
    steps=20,
    guidance_scale=2.0,
    image_guidance_scale=1.0,
    seed=1234,
):
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("torch.version.cuda:", torch.version.cuda)
    if torch.cuda.is_available():
        print("Device count:", torch.cuda.device_count())
        print("Current device index:", torch.cuda.current_device())
        print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
        print("Driver/CuDNN:", torch.version.cuda, torch.backends.cudnn.version())

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(input_dir), "generated_results")
    os.makedirs(output_dir, exist_ok=True)

    # Load UNet
    unet = UNet2DConditionModel.from_pretrained(unet_path, torch_dtype=torch.float16)

    # Load pipeline
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        base_model,
        safety_checker=None,
        unet=unet,
        torch_dtype=torch.float16,
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to("cuda")

    # Try enabling xFormers
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("xFormers: enabled")
    except Exception as e:
        print("xFormers: not enabled -", e)

    print("UNet device:", next(pipe.unet.parameters()).device)
    print("VAE device:", next(pipe.vae.parameters()).device)
    print("TextEncoder device:", next(pipe.text_encoder.parameters()).device)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        print(f"VRAM free/total: {free/1024**3:.2f} / {total/1024**3:.2f} GB")

    # Collect images
    img_paths = sorted(glob.glob(os.path.join(input_dir, "*.png")))
    if not img_paths:
        raise FileNotFoundError(f"No PNG files found in input folder: {input_dir}")

    # Warmup
    warm_img = Image.open(img_paths[0]).convert("RGB").resize((512, 512))
    with torch.inference_mode():
        _ = pipe("warmup", image=warm_img, num_inference_steps=2, guidance_scale=1.0).images

    # ---- Batch Processing ----
    gen = torch.Generator(device="cuda").manual_seed(seed)
    start_all = time.perf_counter()

    pattern = re.compile(r"RSI([-\d\.]+)_MACD([-\d\.]+)")

    for i, p in enumerate(img_paths, 1):
        fname = os.path.basename(p)
        out_path = os.path.join(output_dir, fname)

        # Extract RSI and MACD from filename
        match = pattern.search(fname)
        if not match:
            print(f"[Warning] Failed to extract RSI/MACD from {fname}, using default values")
            rsi_val, macd_val = "N/A", "N/A"
        else:
            rsi_val, macd_val = match.groups()

        prompt = f"Predict next candle. RSI is {rsi_val}, MACD is {macd_val}"

        image = Image.open(p).convert("RGB")

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            result = pipe(
                prompt=prompt,
                image=image,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                image_guidance_scale=image_guidance_scale,
                generator=gen,
            ).images[0]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        result.save(out_path)
        print(f"[{i}/{len(img_paths)}] {fname} -> saved | {prompt} | {dt:.2f}s")

    total_dt = time.perf_counter() - start_all
    print(
        f"Done: processed {len(img_paths)} images in {total_dt:.2f}s "
        f"(average {total_dt/len(img_paths):.2f}s per image)"
    )


# Example run
if __name__ == "__main__":
    run_generation(
        unet_path=r"C:\Users\user\Desktop\checkpoint-28000\unet",
        base_model="stable-diffusion-v1-5/stable-diffusion-v1-5",
        input_dir=r"C:\Users\user\Desktop\crypto_diffusion\charts_btc_eval_all\input",
        output_dir=r"C:\Users\user\Desktop\crypto_diffusion\generated_28000_all_04",
        steps=20,
        guidance_scale=2.0,
        image_guidance_scale=1.0,
        seed=1234,
    )
