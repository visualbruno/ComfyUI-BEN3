"""ComfyUI nodes for BEN3 (Background Erase Network) by BackgroundErase / Prama LLC.

BEN3 is a multi-hypothesis segmentation model: a DINOv3 ViT-B/16 encoder feeds a DPT head
that predicts three candidate foreground masks plus a classifier that scores them. By default
the best-scored hypothesis is used, exactly like the reference ``ben3`` package.

Nodes
-----
* Load BEN3 Model               -> BEN3_MODEL
* BEN3 Remove Background         IMAGE (single image or a batch of video frames) -> IMAGE, MASK
* BEN3 Remove Video Background   VIDEO -> VIDEO (with alpha or composited, audio kept), IMAGE, MASK
* BEN3 Crop                      IMAGE (+ optional MASK) -> IMAGE, MASK cropped to the subject
"""

import logging
import os
import re
from fractions import Fraction

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.model_patcher
import comfy.utils
import folder_paths

from .ben3 import DPTSegmentation

log = logging.getLogger("ComfyUI-BEN3")

HF_REPO = "PramaLLC/BEN3"
DEFAULT_CHECKPOINT = "ben3.pth"
FOLDER_NAME = "BEN3"
MODELS_DIR = os.path.join(folder_paths.models_dir, FOLDER_NAME)
MODEL_EXTENSIONS = (".pth", ".pt", ".safetensors", ".bin")

os.makedirs(MODELS_DIR, exist_ok=True)
folder_paths.add_model_folder_path(FOLDER_NAME, MODELS_DIR)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

PRECISIONS = ["auto", "fp16", "bf16", "fp32"]
HYPOTHESES = ["auto (classifier)", "hypothesis 1", "hypothesis 2", "hypothesis 3", "average"]
IMAGE_BACKGROUNDS = ["alpha", "color", "image"]
VIDEO_BACKGROUNDS = ["alpha", "color", "video/image"]
CROP_MODES = ["crop", "crop square"]


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def _checkpoint_choices():
    found = []
    for name in folder_paths.get_filename_list(FOLDER_NAME):
        if name.lower().endswith(MODEL_EXTENSIONS):
            found.append(name)
    if DEFAULT_CHECKPOINT not in found:
        found.insert(0, DEFAULT_CHECKPOINT)
    return found


def _download_checkpoint(name):
    """Download ``name`` from the Hub into models/BEN3, with progress shown in the ComfyUI UI.

    The file is streamed to ``<name>.part`` and renamed only once complete, so an interrupted
    download never leaves a truncated checkpoint that would later be picked up as valid.
    """
    import urllib.request

    from huggingface_hub import hf_hub_url

    os.makedirs(MODELS_DIR, exist_ok=True)
    dest = os.path.join(MODELS_DIR, name)
    tmp = dest + ".part"
    url = hf_hub_url(repo_id=HF_REPO, filename=name)  # honours HF_ENDPOINT mirrors
    log.info("[BEN3] %s not found, downloading it from %s to %s", name, url, dest)

    try:
        request = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-BEN3"})
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as f:
            total = int(response.headers.get("Content-Length") or 0)
            pbar = comfy.utils.ProgressBar(total) if total else None
            done, next_log = 0, 0.1
            while True:
                mm.throw_exception_if_processing_interrupted()
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if pbar is not None:
                    pbar.update_absolute(done, total)
                    if done / total >= next_log:
                        log.info("[BEN3] downloading %s: %d%% (%.0f / %.0f MB)", name,
                                 100 * done // total, done / 2**20, total / 2**20)
                        next_log += 0.1
        if total and done != total:
            raise IOError(f"incomplete download ({done} of {total} bytes)")
        os.replace(tmp, dest)
    except OSError as e:  # network errors, timeouts, truncated stream
        if os.path.exists(tmp):
            os.remove(tmp)
        # Fall back to huggingface_hub (proxy config, retries, auth) if the direct stream failed.
        log.warning("[BEN3] direct download failed (%s); retrying with huggingface_hub", e)
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=HF_REPO, filename=name, local_dir=MODELS_DIR)
    except BaseException:  # interrupted from the UI, etc.
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

    log.info("[BEN3] saved %s", dest)
    return dest


def _resolve_checkpoint(name):
    path = folder_paths.get_full_path(FOLDER_NAME, name)
    if path is not None and os.path.isfile(path):
        return path
    if name != DEFAULT_CHECKPOINT:
        raise FileNotFoundError(
            f"[BEN3] {name} not found in {MODELS_DIR}. Only {DEFAULT_CHECKPOINT} can be "
            f"downloaded automatically (from https://huggingface.co/{HF_REPO})."
        )
    return _download_checkpoint(name)


def _remap_state_dict(sd, model_keys):
    """Rename encoder keys between transformers 4.x and 5.x DINOv3 layouts.

    The released checkpoint stores the ViT blocks as ``encoder.layer.N.*`` (transformers 4.x);
    transformers 5.x nests them as ``encoder.model.layer.N.*``. Map whichever way is needed.
    """
    if all(k in model_keys for k in sd):
        return sd
    remapped = {}
    for key, value in sd.items():
        if key not in model_keys:
            for old, new in (("encoder.layer.", "encoder.model.layer."),
                             ("encoder.model.layer.", "encoder.layer.")):
                if key.startswith(old) and new + key[len(old):] in model_keys:
                    key = new + key[len(old):]
                    break
        remapped[key] = value
    return remapped


class BEN3Model:
    """A loaded BEN3 network wrapped in a ModelPatcher so ComfyUI manages its VRAM."""

    def __init__(self, checkpoint_path, precision="auto", image_size=1024):
        self.image_size = int(image_size)
        self.load_device = mm.get_torch_device()
        self.offload_device = mm.unet_offload_device()
        self.dtype = self._pick_dtype(precision)

        sd = comfy.utils.load_torch_file(checkpoint_path, safe_load=True)
        if "state_dict" in sd and isinstance(sd["state_dict"], dict):
            sd = sd["state_dict"]
        sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}

        net = DPTSegmentation().eval()
        sd = _remap_state_dict(sd, set(net.state_dict().keys()))
        net.load_state_dict(sd, strict=True)
        net.to(dtype=self.dtype)
        net.requires_grad_(False)

        size = sum(p.numel() * p.element_size() for p in net.parameters())
        self.net = net
        self.patcher = comfy.model_patcher.ModelPatcher(
            net, load_device=self.load_device, offload_device=self.offload_device, size=size,
        )

    def _pick_dtype(self, precision):
        if precision == "fp32" or self.load_device.type == "cpu":
            return torch.float32
        if precision == "fp16":
            return torch.float16
        if precision == "bf16":
            return torch.bfloat16
        # auto: the reference implementation runs in fp16 on CUDA.
        if mm.should_use_fp16(self.load_device):
            return torch.float16
        if mm.should_use_bf16(self.load_device):
            return torch.bfloat16
        return torch.float32

    def _autocast(self):
        if self.dtype == torch.float32:
            return torch.autocast(device_type=self.load_device.type, enabled=False)
        return torch.autocast(device_type=self.load_device.type, dtype=self.dtype)

    def _preprocess(self, frames):
        """``[B, H, W, 3]`` float 0..1 (CPU) -> normalised ``[B, 3, S, S]`` on the load device.

        Matches the reference pipeline: 8-bit RGB, Lanczos resize to a square ``image_size``,
        ImageNet normalisation.
        """
        s = self.image_size
        arrays = (frames.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
        resized = np.stack(
            [cv2.resize(a, (s, s), interpolation=cv2.INTER_LANCZOS4) for a in arrays], axis=0
        )
        x = torch.from_numpy(resized).to(self.load_device).permute(0, 3, 1, 2).float().div_(255.0)
        mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
        return ((x - mean) / std).to(self.dtype)

    @torch.inference_mode()
    def predict(self, frames, hypothesis="auto (classifier)"):
        """Foreground masks ``[B, H, W]`` (float32, 0..1, on the load device) for RGB frames."""
        h, w = frames.shape[1], frames.shape[2]
        x = self._preprocess(frames)
        with self._autocast():
            logits, scores = self.net(x)
        masks = torch.sigmoid(logits.float())  # [B, 3, S, S]

        if hypothesis == "average":
            mask = masks.mean(dim=1)
        elif hypothesis.startswith("hypothesis"):
            mask = masks[:, int(hypothesis.split()[-1]) - 1]
        else:
            best = scores.float().argmax(dim=1)
            mask = masks[torch.arange(masks.shape[0], device=masks.device), best]

        mask = F.interpolate(mask.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False)
        return mask[:, 0].clamp_(0.0, 1.0)

    def masks_for(self, images, batch_size, hypothesis, label="BEN3"):
        """Run the model over an IMAGE batch in chunks; returns CPU masks ``[B, H, W]``."""
        mm.load_model_gpu(self.patcher)
        total = images.shape[0]
        out = torch.empty((total, images.shape[1], images.shape[2]), dtype=torch.float32)
        pbar = comfy.utils.ProgressBar(total)
        for start in range(0, total, batch_size):
            mm.throw_exception_if_processing_interrupted()
            chunk = images[start:start + batch_size, ..., :3]
            out[start:start + chunk.shape[0]] = self.predict(chunk, hypothesis).cpu()
            pbar.update(chunk.shape[0])
        if total > 1:
            log.info("[%s] processed %d frames", label, total)
        return out


# ---------------------------------------------------------------------------
# mask / compositing helpers
# ---------------------------------------------------------------------------

def _parse_color(text):
    """'#00FF00', '00ff00', '0,255,0' or a few names -> (r, g, b) floats in 0..1."""
    names = {"black": "000000", "white": "FFFFFF", "green": "00FF00", "blue": "0000FF",
             "red": "FF0000", "gray": "808080", "grey": "808080"}
    t = text.strip().lower()
    t = names.get(t, t)
    parts = [p for p in re.split(r"[\s,;]+", t) if p]
    if len(parts) == 3 and all(p.replace(".", "", 1).isdigit() for p in parts):
        values = [float(p) for p in parts]
        if max(values) > 1.0:
            values = [v / 255.0 for v in values]
        return tuple(min(max(v, 0.0), 1.0) for v in values)
    t = t.lstrip("#")
    if len(t) == 3:
        t = "".join(c * 2 for c in t)
    if re.fullmatch(r"[0-9a-f]{6}", t):
        return tuple(int(t[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    raise ValueError(f"[BEN3] Could not parse background color '{text}'. Use e.g. #00FF00 or 0,255,0")


def _refine_masks(masks, threshold, offset, blur, invert):
    """Optional post-processing on CPU masks ``[B, H, W]``."""
    if threshold > 0.0:
        masks = (masks >= threshold).float()
    if offset != 0:
        k = abs(int(offset)) * 2 + 1
        m = masks.unsqueeze(1)
        if offset > 0:
            m = F.max_pool2d(m, k, stride=1, padding=k // 2)
        else:
            m = -F.max_pool2d(-m, k, stride=1, padding=k // 2)
        masks = m[:, 0]
    if blur > 0:
        k = int(blur) * 2 + 1
        sigma = max(blur / 2.0, 0.1)
        coords = torch.arange(k, dtype=torch.float32) - k // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = (g / g.sum()).to(masks)
        m = masks.unsqueeze(1)
        m = F.pad(m, (k // 2, k // 2, 0, 0), mode="replicate")
        m = F.conv2d(m, g.view(1, 1, 1, k))
        m = F.pad(m, (0, 0, k // 2, k // 2), mode="replicate")
        m = F.conv2d(m, g.view(1, 1, k, 1))
        masks = m[:, 0]
    if invert:
        masks = 1.0 - masks
    return masks.clamp_(0.0, 1.0)


def _temporal_smooth(masks, strength):
    """Bidirectional exponential smoothing along the frame axis to reduce flicker."""
    if strength <= 0.0 or masks.shape[0] < 2:
        return masks
    a = float(strength)
    fwd = masks.clone()
    for i in range(1, fwd.shape[0]):
        fwd[i] = a * fwd[i - 1] + (1 - a) * masks[i]
    bwd = masks.clone()
    for i in range(bwd.shape[0] - 2, -1, -1):
        bwd[i] = a * bwd[i + 1] + (1 - a) * masks[i]
    return (fwd + bwd) * 0.5


def _fit_background(background, count, h, w):
    """Resize a background IMAGE batch to (h, w) and repeat/trim it to ``count`` frames."""
    bg = background[..., :3].float()
    if bg.shape[1] != h or bg.shape[2] != w:
        bg = F.interpolate(bg.permute(0, 3, 1, 2), size=(h, w), mode="bilinear",
                           align_corners=False).permute(0, 2, 3, 1)
    if bg.shape[0] < count:
        reps = -(-count // bg.shape[0])
        bg = bg.repeat(reps, 1, 1, 1)
    return bg[:count]


def _composite(images, masks, mode, color, background):
    """Return the foreground IMAGE: RGBA for 'alpha', otherwise RGB over a color or image."""
    rgb = images[..., :3].float()
    alpha = masks.unsqueeze(-1).to(rgb)
    if mode == "alpha":
        return torch.cat([rgb, alpha], dim=-1)
    if mode == "color" or background is None:
        if mode != "color":
            log.warning("[BEN3] background mode is '%s' but no background was connected; "
                        "using background_color instead.", mode)
        bg = torch.tensor(color, dtype=rgb.dtype).view(1, 1, 1, 3)
    else:
        bg = _fit_background(background, rgb.shape[0], rgb.shape[1], rgb.shape[2]).to(rgb)
    return rgb * alpha + bg * (1.0 - alpha)


def _mask_preview(masks):
    return masks.unsqueeze(-1).expand(-1, -1, -1, 3).contiguous()


MASK_REFINE_INPUTS = {
    "mask_threshold": ("FLOAT", {
        "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
        "tooltip": "0 keeps the soft (matte) mask. Above 0, the mask is binarised at this value.",
    }),
    "mask_offset": ("INT", {
        "default": 0, "min": -64, "max": 64, "step": 1,
        "tooltip": "Grow (positive) or shrink (negative) the mask by this many pixels.",
    }),
    "mask_blur": ("INT", {
        "default": 0, "min": 0, "max": 64, "step": 1,
        "tooltip": "Gaussian feather radius in pixels applied to the mask edge.",
    }),
    "invert_mask": ("BOOLEAN", {
        "default": False, "tooltip": "Keep the background and remove the subject instead.",
    }),
}


# ---------------------------------------------------------------------------
# nodes
# ---------------------------------------------------------------------------

class BEN3ModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": (_checkpoint_choices(), {
                    "default": DEFAULT_CHECKPOINT,
                    "tooltip": f"Checkpoint in models/{FOLDER_NAME}. '{DEFAULT_CHECKPOINT}' is "
                               f"downloaded from huggingface.co/{HF_REPO} on first use.",
                }),
                "precision": (PRECISIONS, {
                    "default": "auto",
                    "tooltip": "auto = fp16 on GPUs that support it (same as the reference code), "
                               "fp32 on CPU.",
                }),
                "image_size": ("INT", {
                    "default": 1024, "min": 256, "max": 2048, "step": 16,
                    "tooltip": "Square resolution the model runs at. BEN3 was trained at 1024; "
                               "higher can help fine detail on large images at a VRAM cost.",
                }),
            },
        }

    RETURN_TYPES = ("BEN3_MODEL",)
    RETURN_NAMES = ("ben3_model",)
    FUNCTION = "load"
    CATEGORY = "BEN3"
    DESCRIPTION = "Loads the BEN3 background removal model."

    def load(self, checkpoint, precision, image_size):
        path = _resolve_checkpoint(checkpoint)
        log.info("[BEN3] Loading %s", path)
        return (BEN3Model(path, precision=precision, image_size=image_size),)


class BEN3RemoveBackground:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ben3_model": ("BEN3_MODEL",),
                "image": ("IMAGE", {"tooltip": "One image or a batch (e.g. video frames)."}),
                "background": (IMAGE_BACKGROUNDS, {
                    "default": "alpha",
                    "tooltip": "alpha: RGBA output with a transparent background. color: composite "
                               "over background_color. image: composite over background_image.",
                }),
                "background_color": ("STRING", {
                    "default": "#00FF00", "tooltip": "Hex (#00FF00) or r,g,b (0,255,0).",
                }),
                "hypothesis": (HYPOTHESES, {
                    "default": HYPOTHESES[0],
                    "tooltip": "BEN3 predicts three candidate masks. 'auto' uses the one its "
                               "classifier scores best; you can force one or average all three.",
                }),
                "batch_size": ("INT", {
                    "default": 4, "min": 1, "max": 64,
                    "tooltip": "Frames sent to the GPU at once.",
                }),
                **MASK_REFINE_INPUTS,
            },
            "optional": {
                "background_image": ("IMAGE", {
                    "tooltip": "Used when background = image. Resized to fit; a single image is "
                               "reused for every frame.",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("image", "mask", "mask_image")
    FUNCTION = "remove"
    CATEGORY = "BEN3"
    DESCRIPTION = ("Removes the background from an image or a batch of frames with BEN3. "
                   "In alpha mode the output IMAGE is RGBA.")

    def remove(self, ben3_model, image, background, background_color, hypothesis, batch_size,
               mask_threshold, mask_offset, mask_blur, invert_mask, background_image=None):
        color = _parse_color(background_color)
        masks = ben3_model.masks_for(image, batch_size, hypothesis)
        masks = _refine_masks(masks, mask_threshold, mask_offset, mask_blur, invert_mask)
        out = _composite(image.cpu(), masks, background, color, background_image)
        return (out, masks, _mask_preview(masks))


class BEN3RemoveVideoBackground:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ben3_model": ("BEN3_MODEL",),
                "video": ("VIDEO", {"tooltip": "e.g. from the core Load Video node."}),
                "background": (VIDEO_BACKGROUNDS, {
                    "default": "alpha",
                    "tooltip": "alpha: the VIDEO carries a transparency channel (save it with "
                               "Save Video as mov / prores). color: composite over "
                               "background_color. video/image: composite over background_frames.",
                }),
                "background_color": ("STRING", {
                    "default": "#00FF00", "tooltip": "Hex (#00FF00) or r,g,b (0,255,0).",
                }),
                "hypothesis": (HYPOTHESES, {"default": HYPOTHESES[0]}),
                "batch_size": ("INT", {
                    "default": 8, "min": 1, "max": 64,
                    "tooltip": "Frames sent to the GPU at once.",
                }),
                "temporal_smoothing": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 0.95, "step": 0.05,
                    "tooltip": "Blends each mask with its neighbours (forward and backward) to "
                               "reduce edge flicker. 0 = off. Higher values may trail on fast motion.",
                }),
                **MASK_REFINE_INPUTS,
            },
            "optional": {
                "background_frames": ("IMAGE", {
                    "tooltip": "Replacement background: one image, or frames that are looped to "
                               "the video length.",
                }),
            },
        }

    RETURN_TYPES = ("VIDEO", "IMAGE", "MASK")
    RETURN_NAMES = ("video", "frames", "mask")
    FUNCTION = "remove"
    CATEGORY = "BEN3"
    DESCRIPTION = ("Removes the background from a VIDEO with BEN3, keeping its frame rate and audio. "
                   "'frames' is RGBA in alpha mode, otherwise the composited RGB frames.")

    def remove(self, ben3_model, video, background, background_color, hypothesis, batch_size,
               temporal_smoothing, mask_threshold, mask_offset, mask_blur, invert_mask,
               background_frames=None):
        from comfy_api.latest import InputImpl, Types

        color = _parse_color(background_color)
        components = video.get_components()
        images = components.images
        if images is None or images.shape[0] == 0:
            raise ValueError("[BEN3] The video has no frames.")

        masks = ben3_model.masks_for(images, batch_size, hypothesis, label="BEN3 video")
        masks = _temporal_smooth(masks, temporal_smoothing)
        masks = _refine_masks(masks, mask_threshold, mask_offset, mask_blur, invert_mask)

        rgb = images[..., :3].cpu().float()
        if background == "alpha":
            frames = torch.cat([rgb, masks.unsqueeze(-1)], dim=-1)
            out_components = Types.VideoComponents(
                images=rgb, alpha=masks.unsqueeze(-1), audio=components.audio,
                frame_rate=components.frame_rate, metadata=components.metadata,
            )
        else:
            mode = "color" if background == "color" else "image"
            frames = _composite(rgb, masks, mode, color, background_frames)
            out_components = Types.VideoComponents(
                images=frames, audio=components.audio,
                frame_rate=components.frame_rate, metadata=components.metadata,
            )

        if not isinstance(out_components.frame_rate, Fraction):
            out_components.frame_rate = Fraction(out_components.frame_rate)
        return (InputImpl.VideoFromComponents(out_components), frames, masks)


def _crop_box(t, y0, y1, x0, x1):
    """Crop ``[B, H, W, ...]`` to rows y0:y1 and columns x0:x1; parts outside the image are 0."""
    out = t.new_zeros((t.shape[0], y1 - y0, x1 - x0) + tuple(t.shape[3:]))
    sy0, sy1 = max(y0, 0), min(y1, t.shape[1])
    sx0, sx1 = max(x0, 0), min(x1, t.shape[2])
    out[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = t[:, sy0:sy1, sx0:sx1]
    return out


class BEN3Crop:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "RGBA image or frames, e.g. from BEN3 Remove Background in alpha mode.",
                }),
                "mode": (CROP_MODES, {
                    "default": "crop",
                    "tooltip": "crop: trim the fully transparent border. crop square: same, but the "
                               "result is a square with the subject centered.",
                }),
                "padding": ("INT", {
                    "default": 0, "min": 0, "max": 4096, "step": 1,
                    "tooltip": "Pixels added around the subject. Area beyond the original image "
                               "is transparent.",
                }),
                "threshold": ("FLOAT", {
                    "default": 0.02, "min": 0.0, "max": 1.0, "step": 0.001,
                    "tooltip": "Pixels with an alpha at or below this count as transparent, which "
                               "ignores the faint, invisible noise BEN3 can leave in the background. "
                               "0 keeps every pixel that is not exactly transparent.",
                }),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Used instead of the alpha channel, e.g. for RGB images from color "
                               "or image mode.",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "crop"
    CATEGORY = "BEN3"
    DESCRIPTION = ("Crops away the fully transparent area around the subject. A batch is cropped "
                   "to the box that contains the subject in every frame, so all frames keep the "
                   "same size.")

    def crop(self, image, mode, padding, threshold, mask=None):
        if mask is None:
            if image.shape[-1] < 4:
                raise ValueError("[BEN3] The image has no alpha channel. Use background = alpha "
                                 "or connect a mask.")
            mask = image[..., 3]
        elif mask.dim() == 2:
            mask = mask.unsqueeze(0)

        visible = (mask > threshold).any(dim=0)
        if not visible.any():
            log.warning("[BEN3] Crop: the image is fully transparent, returning it unchanged.")
            return (image, mask)

        ys = visible.any(dim=1).nonzero()
        xs = visible.any(dim=0).nonzero()
        y0, y1 = ys[0].item(), ys[-1].item() + 1
        x0, x1 = xs[0].item(), xs[-1].item() + 1
        if mode == "crop square":
            side = max(y1 - y0, x1 - x0)
            y0 -= (side - (y1 - y0)) // 2
            x0 -= (side - (x1 - x0)) // 2
            y1, x1 = y0 + side, x0 + side
        y0, x0, y1, x1 = y0 - padding, x0 - padding, y1 + padding, x1 + padding

        return (_crop_box(image, y0, y1, x0, x1), _crop_box(mask, y0, y1, x0, x1))


NODE_CLASS_MAPPINGS = {
    "BEN3ModelLoader": BEN3ModelLoader,
    "BEN3RemoveBackground": BEN3RemoveBackground,
    "BEN3RemoveVideoBackground": BEN3RemoveVideoBackground,
    "BEN3Crop": BEN3Crop,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BEN3ModelLoader": "Load BEN3 Model",
    "BEN3RemoveBackground": "BEN3 Remove Background",
    "BEN3RemoveVideoBackground": "BEN3 Remove Video Background",
    "BEN3Crop": "BEN3 Crop",
}
