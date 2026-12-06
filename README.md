# ComfyUI-BEN3

ComfyUI nodes for **[BEN3](https://github.com/PramaLLC/BEN3)** (Background Erase Network) by BackgroundErase / Prama LLC.
BEN3 is an image and video background removal model: a DINOv3 ViT-B/16 encoder feeds a multi-hypothesis
DPT head that predicts three candidate masks and a classifier that picks the best one.

- Image and batch background removal with a transparent (RGBA), solid-color or image background
- Video background removal on ComfyUI's native `VIDEO` type: frame rate and audio are kept, and the output can carry a real alpha channel
- Choose between the three BEN3 hypotheses, or average them
- Mask post-processing: threshold, grow/shrink, feather, invert, plus temporal smoothing for video
- The weights download automatically on first use, and ComfyUI manages VRAM for the model (it is offloaded when other models need the memory)

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/visualbruno/ComfyUI-BEN3
pip install -r ComfyUI-BEN3/requirements.txt
```

The `ben3` pip package is **not** required: the network is vendored in `ben3/arch.py`.
It needs `transformers>=4.56` (DINOv3 support). Both transformers 4.x and 5.x are supported.

### Model

You don't need to download anything by hand. If `ComfyUI/models/BEN3/ben3.pth` doesn't exist, **Load BEN3 Model**
downloads it (~465 MB) from [huggingface.co/PramaLLC/BEN3](https://huggingface.co/PramaLLC/BEN3) into that folder,
creating the folder if needed. Progress appears on the node's progress bar and in the console. The file is written as
`ben3.pth.part` and renamed only when complete, so a cancelled or failed download never leaves a broken checkpoint.
Later runs load the local file directly.

To install it manually, put `ben3.pth` (or any other BEN3 checkpoint) in `ComfyUI/models/BEN3/`.

## Nodes

### Load BEN3 Model

| Input | Description |
|---|---|
| `checkpoint` | A file in `models/BEN3`. `ben3.pth` is downloaded automatically. |
| `precision` | `auto` (fp16 on CUDA, like the reference code; fp32 on CPU), `fp16`, `bf16` or `fp32`. |
| `image_size` | Square resolution the model runs at. BEN3 was trained at 1024. |

### BEN3 Remove Background

Works on a single image or on any IMAGE batch (for example, frames from a video loader).

| Input | Description |
|---|---|
| `background` | `alpha` returns an **RGBA** image. `color` composites over `background_color`. `image` composites over `background_image`. |
| `background_color` | `#00FF00`, `00ff00`, `0,255,0` or a name (`white`, `black`, `green`, …). |
| `hypothesis` | `auto (classifier)` (default), `hypothesis 1/2/3`, or `average`. |
| `batch_size` | Number of frames sent to the GPU at once. |
| `mask_threshold` | 0 keeps the soft matte. Any value above 0 binarises the mask. |
| `mask_offset` | Grow (+) or shrink (−) the mask, in pixels. |
| `mask_blur` | Feather radius, in pixels. |
| `invert_mask` | Keep the background instead of the subject. |
| `background_image` *(optional)* | Resized to fit. A single image is reused for every frame. |

Outputs: `image`, `mask` (white = subject), `mask_image` (the mask as an RGB image, for previews).

Use **Save Image** to save RGBA output as a transparent PNG.

### BEN3 Remove Video Background

Takes a `VIDEO` (for example, from the core **Load Video** node) and returns a `VIDEO` with the same frame rate and audio.

| Input | Description |
|---|---|
| `background` | `alpha`: the output VIDEO carries an alpha channel. `color`: composite over `background_color`. `video/image`: composite over `background_frames`. |
| `temporal_smoothing` | Forward and backward smoothing of the masks across frames, which reduces edge flicker. 0 turns it off. Values around 0.2–0.4 are a good start. |
| `background_frames` *(optional)* | One image, or frames that loop to the video's length. |
| *(other inputs)* | Same as in **BEN3 Remove Background**. |

Outputs: `video`, `frames` (RGBA in alpha mode, otherwise the composited RGB frames), `mask`.

**Saving a transparent video:**
- **Save Video** with format `mov` (or `mkv`) and codec `prores` writes ProRes 4444 with alpha.
- **Save WEBM** with codec `vp9`, fed the RGBA `frames` output, writes a VP9 WebM with alpha. This path does not keep audio.
- An `mp4` (H.264) file has no alpha. For mp4 output, use `color` or `video/image` mode.

### BEN3 Crop

Connect it after **BEN3 Remove Background** (alpha mode) to remove the fully transparent area around the subject.

| Input | Description |
|---|---|
| `mode` | `crop` trims to the subject's bounding box. `crop square` does the same, then makes the result square with the subject centered. |
| `padding` | Pixels added on every side. Any area beyond the original image is transparent. |
| `threshold` | Pixels with an alpha at or below this count as transparent (default 0.02, about 5/255). BEN3's soft mask can leave faint, invisible pixels in the background that would otherwise stop the crop. 0 keeps every pixel that is not exactly transparent. |
| `mask` *(optional)* | Used instead of the alpha channel, for example with RGB output from `color`/`image` mode. |

Outputs: `image` and `mask`, both cropped. In a batch (video frames), every frame uses the same box, which covers the subject in all frames, so the frames keep one size.

## Example workflow

`example_workflows/ben3_image.json`: Load Image → BEN3 Remove Background → Save Image (transparent PNG) + mask preview.

## Notes

- Preprocessing matches the reference `ben3` package (8-bit RGB, Lanczos resize, ImageNet normalisation).
  The masks match it to within 1/255 on average.
- The released checkpoint stores the DINOv3 blocks as `encoder.layer.N`, but transformers 5.x expects
  `encoder.model.layer.N`. The loader remaps the keys in either direction.
- This repository contains the open BEN3 generator. The commercial fusion network (MHFNet) is available only through
  [backgrounderase.com](https://backgrounderase.com/).

## Credits

- BEN3 model and code: [PramaLLC/BEN3](https://github.com/PramaLLC/BEN3) — MIT license (see the model card).
- ComfyUI nodes: MIT license.
