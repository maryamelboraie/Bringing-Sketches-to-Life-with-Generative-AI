"""Sketch -> image with Stable Diffusion 1.5 + ControlNet (scribble)."""
import torch
from diffusers import (StableDiffusionControlNetPipeline, ControlNetModel,
                       UniPCMultistepScheduler)
from config import NEGATIVE

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CONTROLNET = "lllyasviel/control_v11p_sd15_scribble"


def load_pipe(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    cn = ControlNetModel.from_pretrained(CONTROLNET, torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE, controlnet=cn, torch_dtype=dtype, safety_checker=None)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    if device == "cuda" and torch.cuda.get_device_properties(0).total_memory / 1e9 < 10:
        pipe.enable_model_cpu_offload()   # small GPUs: slower but fits in ~5 GB
    else:
        pipe.to(device)
    return pipe


def generate(pipe, control_img, prompt, negative=NEGATIVE, control_scale=1.0,
             steps=30, guidance=7.5, seed=42):
    gen = torch.Generator("cpu").manual_seed(seed)
    return pipe(prompt, image=control_img, negative_prompt=negative,
                controlnet_conditioning_scale=control_scale,
                num_inference_steps=steps, guidance_scale=guidance,
                generator=gen).images[0]
