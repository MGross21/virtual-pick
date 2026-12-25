"""ObjectClear (Zhao et al. 2025): SDXL object-and-effect removal. Needs the `diffusion` extra and a CUDA GPU (~6 GB).

Weights (jixin0101/ObjectClear) and the authors' pipeline code are both non-commercial (NTU S-Lab License 1.0), so
the code is fetched at a pinned commit on first use rather than shipped here.
"""

import io
import sys
import tarfile
import urllib.request

import cv2
import numpy as np

from .inpaint import _composite
from .runtime import model_dir

REPO = "zjx0101/ObjectClear"
COMMIT = "c052d91ecd8772744a5ab97527441c813ab83009"
PROMPT = "remove the instance of object"


def _code() -> None:
    root = model_dir(REPO) / COMMIT[:12]
    if not (root / "objectclear").is_dir():
        url = f"https://codeload.github.com/{REPO}/tar.gz/{COMMIT}"
        with urllib.request.urlopen(url) as r, tarfile.open(fileobj=io.BytesIO(r.read())) as tar:
            prefix = tar.getmembers()[0].name.split("/")[0] + "/"
            members = [m for m in tar.getmembers() if m.name.startswith(prefix + "objectclear/")]
            for m in members:
                m.name = m.name[len(prefix):]
            tar.extractall(root, members=members, filter="data")
        pipeline = root / "objectclear" / "pipelines" / "pipeline_objectclear.py"
        src = pipeline.read_text(encoding="utf-8")  # upstream reads unet.device, the CPU under model offload
        pipeline.write_text(src.replace("self.unet.device", "self._execution_device"), encoding="utf-8")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


class ObjectClear:
    name = "objectclear"
    short_side = 512  # training resolution

    def __init__(self, steps: int = 20, guidance: float = 2.5, dilate_px: int = 7, seed: int = 0):
        import torch
        from diffusers import AutoencoderKL

        _code()
        from objectclear.pipelines import ObjectClearPipeline

        if not torch.cuda.is_available():
            raise RuntimeError("ObjectClear needs a CUDA GPU (~6 GB)")
        dt = torch.float16
        pipe = ObjectClearPipeline.from_pretrained_with_custom_modules(
            "jixin0101/ObjectClear", torch_dtype=dt, apply_attention_guided_fusion=True, variant="fp16")
        pipe.vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=dt)
        embeds = pipe.encode_prompt(PROMPT, device="cpu", num_images_per_prompt=1, do_classifier_free_guidance=True)
        self.embeds = dict(zip(("prompt_embeds", "negative_prompt_embeds", "pooled_prompt_embeds",
                                "negative_pooled_prompt_embeds"), (e.to("cuda") for e in embeds), strict=True))
        pipe.text_encoder = pipe.text_encoder_2 = None  # the prompt is fixed: embeddings are cached above
        pipe.enable_model_cpu_offload()
        self.pipe = pipe
        self.pipe.set_progress_bar_config(disable=True)
        self.steps, self.guidance, self.dilate_px, self.seed = steps, guidance, dilate_px, seed
        self.torch = torch

    def __call__(self, rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
        from PIL import Image

        if not hole.any():
            return rgb.copy()
        k = 2 * self.dilate_px + 1
        grown = cv2.dilate(hole.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        h, w = hole.shape
        s = self.short_side / min(h, w)
        size = (round(w * s / 64) * 64, round(h * s / 64) * 64)  # attention fusion needs multiples of 64
        image = Image.fromarray(rgb).resize(size, Image.BICUBIC)
        mask = Image.fromarray(grown.astype(np.uint8) * 255).resize(size, Image.NEAREST)
        out = self.pipe(image=image, mask_image=mask, height=size[1], width=size[0], num_inference_steps=self.steps,
                        guidance_scale=self.guidance, generator=self.torch.Generator("cuda").manual_seed(self.seed),
                        **self.embeds).images[0]
        self.torch.cuda.empty_cache()
        return _composite(rgb, np.asarray(out.resize((w, h), Image.BICUBIC)), grown)
