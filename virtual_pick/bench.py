"""Benchmark: segmentation and post-pick synthesis against simulator ground truth, many seeds."""

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from . import metrics
from .episode import Mode, Pipeline, run_episode
from .models.depth import DepthAnything
from .models.inpaint import LaMa, MiGan, Telea
from .predict import VirtualPicker
from .segment import DepthSegmenter, SamSegmenter


def _mean(xs) -> float:
    xs = [x for x in xs if np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def run_bench(scenarios: Iterable[str], seeds: Iterable[int], steps: int, out: Path) -> dict:
    """Closed-loop episodes with the default pipeline. Per pick, every method fills the same hole: the true object
    mask grown by the halo (`oracle hole`), so differences are due to the method, not the mask. The `pipeline`
    columns score what the full system produced on its own SAM mask."""
    depth_model = DepthAnything()
    lama = LaMa()
    pipeline = Pipeline(SamSegmenter(), VirtualPicker(lama, depth_model))
    depth_seg = DepthSegmenter()
    inpainters = {"telea": Telea(), "migan": MiGan()}
    with_da, with_telea = pipeline.picker, VirtualPicker(Telea())

    rows: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for name in scenarios:
        for seed in seeds:
            ep = run_episode(name, seed, pipeline, steps=steps, mode=Mode.CLOSED, record=False)
            for s in ep.steps:
                if s.part < 0:
                    continue
                r, m = rows[name], s.metrics
                r["seg/sam2"].append(m["seg_iou"])
                r["seg/fallback"].append(m["seg_fallback"])
                r["seg/depth"].append(metrics.iou(depth_seg(s.source, s.pick, ep.workspace), s.target))
                r["next_pick_agree"].append(m["next_pick_agree"])
                r["disturbance_mm"].append(m["disturbance_mm"])
                for k in ("psnr", "ssim", "depth_mae_mm"):
                    r[f"pipeline/{k}"].append(m[k])

                src, truth = s.source, s.revealed
                hole = pipeline.picker.grow(s.target, src.depth)
                fills = {"no-op": src.rgb, "lama": lama(src.rgb, hole)}
                fills |= {k: f(src.rgb, hole) for k, f in inpainters.items()}
                for k, rgb in fills.items():
                    r[f"psnr/{k}"].append(metrics.psnr(rgb, truth.rgb, hole))
                    r[f"ssim/{k}"].append(metrics.ssim(rgb, truth.rgb, hole))
                px = hole & (truth.depth > 0) & (src.depth > 0)
                depths = {"no-op": src.depth, "telea": with_telea.fill_depth(src.rgb, src.depth, hole),
                          "depth-anything": with_da.fill_depth(fills["lama"], src.depth, hole)}
                for k, d in depths.items():
                    r[f"depth/{k}"].append(metrics.depth_mae_mm(d, truth.depth, px))
            print(f"{name} seed {seed}: {len(ep.steps)} picks", flush=True)

    every: dict[str, list[float]] = defaultdict(list)
    for r in rows.values():
        for k, v in r.items():
            every[k] += v
    table = {name: {k: _mean(v) for k, v in r.items()} for name, r in rows.items()}
    table["all"] = {k: _mean(v) for k, v in every.items()}
    for name, r in [*rows.items(), ("all", every)]:
        table[name]["picks"] = len(r["seg/sam2"])

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(table, indent=2))
    md = to_markdown(table)
    (out / "results.md").write_text(md)
    print(md)
    return table


TABLES = {
    "Segmentation and planning": [
        ("picks", "picks", "{:.0f}"), ("mask IoU depth", "seg/depth", "{:.2f}"),
        ("mask IoU SAM 2.1", "seg/sam2", "{:.2f}"), ("SAM fallback", "seg/fallback", "{:.0%}"),
        ("next pick agrees", "next_pick_agree", "{:.0%}"), ("parts moved mm", "disturbance_mm", "{:.0f}")],
    "Synthesis on the oracle hole (PSNR in dB)": [
        (f"{m.upper()} {k}", f"{m}/{k}", "{:.1f}" if m == "psnr" else "{:.2f}")
        for m in ("psnr", "ssim") for k in ("no-op", "telea", "migan", "lama")],
    "Depth behind the object, MAE mm (oracle hole) and full pipeline": [
        ("no-op", "depth/no-op", "{:.0f}"), ("telea", "depth/telea", "{:.0f}"),
        ("depth anything", "depth/depth-anything", "{:.0f}"), ("pipeline PSNR", "pipeline/psnr", "{:.1f}"),
        ("pipeline SSIM", "pipeline/ssim", "{:.2f}"), ("pipeline depth", "pipeline/depth_mae_mm", "{:.0f}")],
}


def to_markdown(table: dict) -> str:
    out = []
    for title, cols in TABLES.items():
        out += [f"**{title}**", "", "| scenario | " + " | ".join(c[0] for c in cols) + " |",
                "|---|" + "---:|" * len(cols)]
        for name, r in table.items():
            label = f"**{name}**" if name == "all" else name
            out.append(f"| {label} | " + " | ".join(fmt.format(r.get(k, float("nan"))) for _, k, fmt in cols) + " |")
        out.append("")
    return "\n".join(out)
