"""Local-checkpoint metric detectors; no implicit model downloads at evaluation."""

import contextlib
import pickle
import torch


class Inception:
    def __init__(self, path, device):
        with open(path, "rb") as f:
            self.model = pickle.load(f).to(device).eval()

    @torch.inference_mode()
    def __call__(self, x):
        return self.model(x, return_features=True).float()


class DINO:
    def __init__(self, path, device):
        from dinov2.hub.backbones import dinov2_vitl14

        self.model = dinov2_vitl14(pretrained=False)
        self.model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )
        self.model = self.model.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, x):
        x = (
            torch.nn.functional.interpolate(
                x.float(), size=(224, 224), mode="bicubic", antialias=True
            )
            / 255.0
        )
        mean = x.new_tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
        return self.model((x - mean) / std).float()


def autocast(device):
    return (
        torch.autocast("cuda", dtype=torch.float16)
        if torch.device(device).type == "cuda"
        else contextlib.nullcontext()
    )


def load_hps(path, prompts, device):
    from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer

    # The full HPS checkpoint replaces all LAION model weights; avoid downloading
    # an unused initialization checkpoint. Keep the original HPS preprocessing.
    model, _, transform = create_model_and_transforms(
        "ViT-H-14",
        pretrained=None,
        precision="amp",
        device=device,
        jit=False,
        force_quick_gelu=False,
        force_custom_text=False,
        force_patch_dropout=False,
        force_image_size=None,
        pretrained_image=False,
        image_mean=None,
        image_std=None,
        light_augmentation=True,
        aug_cfg={},
        output_dict=True,
        with_score_predictor=False,
        with_region_predictor=False,
    )
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"], strict=True)
    model = model.to(device).eval().requires_grad_(False)
    tokenizer = get_tokenizer("ViT-H-14")
    chunks = []
    with torch.inference_mode(), autocast(device):
        for start in range(0, len(prompts), 128):
            tokens = tokenizer(prompts[start : start + 128]).to(device)
            chunks.append(model.encode_text(tokens, normalize=True))
    return model, transform, torch.cat(chunks).float()
