#!/usr/bin/env python3
"""Generate unconditional (empty-prompt) clean latents for FLUX.1-dev / SDXL / SD2-base / SD3.5-medium.

Latents are saved as float32 NCHW shards in ``<outdir>/<model>/latents_<start>_<stop>.pt``
(same convention as Linear_CFG/sd21/prepare_uncond_stats.py). Latents are stored in the
diffusion (scaled) latent space, exactly as the denoiser outputs them.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

MODELS = {
    "sd2-base": dict(repo="sd2-community/stable-diffusion-2-base", res=512, steps=50, dtype=torch.float16),
    "sdxl": dict(repo="stabilityai/stable-diffusion-xl-base-1.0", res=1024, steps=30, dtype=torch.float16),
    "flux": dict(repo="black-forest-labs/FLUX.1-dev", res=1024, steps=28, dtype=torch.bfloat16),
    "sd3.5": dict(repo="stabilityai/stable-diffusion-3.5-medium", res=1024, steps=40, dtype=torch.bfloat16),
}


def load_sd35_pipeline(repo: str, dtype):
    """The local HF cache of SD3.5-medium has no model_index.json, so assemble the pipeline from its components."""
    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel, StableDiffusion3Pipeline
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer, T5EncoderModel, T5TokenizerFast
    return StableDiffusion3Pipeline(
        transformer=SD3Transformer2DModel.from_pretrained(repo, subfolder="transformer", torch_dtype=dtype),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(repo, subfolder="scheduler"),
        vae=AutoencoderKL.from_pretrained(repo, subfolder="vae", torch_dtype=dtype),
        text_encoder=CLIPTextModelWithProjection.from_pretrained(repo, subfolder="text_encoder", torch_dtype=dtype),
        tokenizer=CLIPTokenizer.from_pretrained(repo, subfolder="tokenizer"),
        text_encoder_2=CLIPTextModelWithProjection.from_pretrained(repo, subfolder="text_encoder_2", torch_dtype=dtype),
        tokenizer_2=CLIPTokenizer.from_pretrained(repo, subfolder="tokenizer_2"),
        text_encoder_3=T5EncoderModel.from_pretrained(repo, subfolder="text_encoder_3", torch_dtype=dtype),
        tokenizer_3=T5TokenizerFast.from_pretrained(repo, subfolder="tokenizer_3"),
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument("--outdir", default="/path/to/outputs/latent_eigvec_tmp_20260917")
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--stop", type=int, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--res", type=int, default=None)
    p.add_argument("--flux_guidance", type=float, default=3.5)
    return p.parse_args()


def shard_path(d: Path, start: int, stop: int) -> Path:
    return d / f"latents_{start:08d}_{stop:08d}.pt"


@torch.no_grad()
def main():
    args = parse_args()
    spec = MODELS[args.model]
    steps = args.steps or spec["steps"]
    res = args.res or spec["res"]
    device = torch.device("cuda")
    dtype = spec["dtype"]
    outdir = Path(args.outdir) / args.model
    outdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.model == "flux":
        from diffusers import FluxPipeline
        pipe = FluxPipeline.from_pretrained(spec["repo"], torch_dtype=dtype)
        pipe.set_progress_bar_config(disable=True)
        # encode the empty prompt once, then drop the text encoders to free memory
        pipe.text_encoder.to(device); pipe.text_encoder_2.to(device)
        prompt_embeds, pooled, _ = pipe.encode_prompt(prompt="", prompt_2=None, device=device, num_images_per_prompt=1, max_sequence_length=512)
        pipe.text_encoder.to("cpu"); pipe.text_encoder_2.to("cpu")
        del pipe.text_encoder, pipe.text_encoder_2
        pipe.text_encoder = None; pipe.text_encoder_2 = None
        torch.cuda.empty_cache()
        pipe.transformer.to(device)
        pipe.vae.to(device)
        cond = dict(prompt_embeds=prompt_embeds, pooled_prompt_embeds=pooled)
        latent_meta = dict(channels=pipe.transformer.config.in_channels // 4, vae_scale_factor=pipe.vae_scale_factor)
    elif args.model == "sd3.5":
        pipe = load_sd35_pipeline(spec["repo"], dtype)
        pipe.set_progress_bar_config(disable=True)
        # encode the empty prompt once (CLIP-L, CLIP-G, T5-XXL), then drop the text encoders to free memory
        for te in (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3):
            te.to(device)
        prompt_embeds, _, pooled, _ = pipe.encode_prompt(prompt="", prompt_2=None, prompt_3=None, device=device,
                                                         num_images_per_prompt=1, do_classifier_free_guidance=False)
        for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            getattr(pipe, name).to("cpu")
            setattr(pipe, name, None)
        torch.cuda.empty_cache()
        pipe.transformer.to(device)
        pipe.vae.to(device)
        cond = dict(prompt_embeds=prompt_embeds, pooled_prompt_embeds=pooled)
        latent_meta = dict(channels=pipe.transformer.config.in_channels, vae_scale_factor=pipe.vae_scale_factor,
                           scheduler_shift=pipe.scheduler.config.shift)
    elif args.model == "sdxl":
        from diffusers import StableDiffusionXLPipeline
        pipe = StableDiffusionXLPipeline.from_pretrained(spec["repo"], torch_dtype=dtype, variant="fp16")
        pipe.set_progress_bar_config(disable=True)
        pipe.to(device)
        cond = dict(prompt="", guidance_scale=1.0)  # guidance_scale<=1 -> no CFG in diffusers
        latent_meta = {}
    else:
        from diffusers import StableDiffusionPipeline
        pipe = StableDiffusionPipeline.from_pretrained(spec["repo"], torch_dtype=dtype, safety_checker=None, requires_safety_checker=False)
        pipe.set_progress_bar_config(disable=True)
        pipe.to(device)
        cond = dict(prompt="", guidance_scale=1.0)
        latent_meta = {}
    print(f"[{args.model}] pipeline loaded in {time.time()-t0:.1f}s; steps={steps} res={res}", flush=True)

    config = dict(model=args.model, repo=spec["repo"], res=res, steps=steps, dtype=str(dtype), batch=args.batch,
                  prompt="", cfg="none (guidance_scale=1.0)" if args.model != "flux" else f"distilled guidance embedding {args.flux_guidance}",
                  sd35_text_conditioning="empty prompt through CLIP-L + CLIP-G + T5-XXL (max_sequence_length=256)" if args.model == "sd3.5" else None,
                  scheduler=type(pipe.scheduler).__name__, **latent_meta)
    (outdir / "generation_config.json").write_text(json.dumps(config, indent=2))

    for start in range(args.start, args.stop, args.batch):
        stop = min(start + args.batch, args.stop)
        path = shard_path(outdir, start, stop)
        if path.exists():
            continue
        tb = time.time()
        gens = [torch.Generator(device="cpu").manual_seed(s) for s in range(start, stop)]
        n = stop - start
        if args.model == "flux":
            out = pipe(prompt_embeds=cond["prompt_embeds"].expand(n, -1, -1), pooled_prompt_embeds=cond["pooled_prompt_embeds"].expand(n, -1),
                       height=res, width=res, num_inference_steps=steps, guidance_scale=args.flux_guidance,
                       generator=gens, output_type="latent", max_sequence_length=512).images
            lat = pipe._unpack_latents(out, res, res, pipe.vae_scale_factor)  # (n,16,res/8,res/8)
        elif args.model == "sd3.5":
            # guidance_scale<=1 -> do_classifier_free_guidance is False, so only the empty-prompt branch is evaluated
            lat = pipe(prompt_embeds=cond["prompt_embeds"].expand(n, -1, -1), pooled_prompt_embeds=cond["pooled_prompt_embeds"].expand(n, -1),
                       height=res, width=res, num_inference_steps=steps, guidance_scale=1.0,
                       generator=gens, output_type="latent").images  # (n,16,res/8,res/8), scaled latent space
        else:
            lat = pipe(prompt=[""] * n, height=res, width=res, num_inference_steps=steps, guidance_scale=1.0,
                       generator=gens, output_type="latent").images
        lat = lat.float().cpu()
        assert lat.ndim == 4 and torch.isfinite(lat).all(), lat.shape
        tmp = path.with_suffix(".tmp")
        torch.save(lat, tmp)
        tmp.rename(path)
        dt = time.time() - tb
        print(f"[{args.model}] {start:6d}-{stop:6d} shape={tuple(lat.shape)} {dt:.1f}s ({dt/n:.2f}s/img) "
              f"mem={torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)
    print(f"[{args.model}] done {args.start}-{args.stop} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
