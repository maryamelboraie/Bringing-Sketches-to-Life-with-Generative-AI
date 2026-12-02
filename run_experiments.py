"""Experiments: (1) sweep sketch x style x control scale x seed, (2) seed grids, (3) ablation of
preprocessing (v1 vs v2 control map) and prompt (short vs specific).

  python run_experiments.py                # full run  (~150 images)
  python run_experiments.py --quick        # 1 style, 1 scale, 1 seed per sketch (smoke test)
  python run_experiments.py --dry          # no model: random images, tests the code path on CPU
"""
import argparse, glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from preprocess import preprocess_sketch, legacy_preprocess_sketch, CROPS
from metrics import sketch_recall
from config import NEGATIVE, NEG_EXTRA

SCALES, SEEDS = [0.4, 0.7, 1.0, 1.3], [1, 2, 3]
STYLES = {
    "photoreal": "{s}, photorealistic, highly detailed, natural lighting, 8k",
    "scifi": "{s}, futuristic sci-fi concept art, neon lights, cinematic",
    "watercolor": "{s}, soft watercolor painting, pastel colors, paper texture",
}
SHORT = {"building": "a futuristic skyscraper", "character": "a fantasy warrior character",
         "product": "a modern designer chair"}                       # prompts used in the v1 run
SPECIFIC = {
    "building": "a T-shaped modern office building with a grid of windows, a road and a small car in front",
    "character": "full body standing fantasy warrior with curly hair holding a sword, triangular cloak, plain background",
    "product": "a designer armchair with faceted geometric panels and angular legs, studio product shot",
}


def label(img, text):
    img = img.copy(); ImageDraw.Draw(img).text((6, 6), text, fill=(255, 0, 0)); return img


def get_generator(dry):
    if dry:
        rng = np.random.default_rng(0)
        return lambda ctrl, prompt, neg, cs, seed: Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8))
    from pipeline import load_pipe, generate
    pipe = load_pipe()
    return lambda ctrl, prompt, neg, cs, seed: generate(pipe, ctrl, prompt, negative=neg, control_scale=cs, seed=seed)


def paste_row(canvas, imgs, row, size=512):
    for c, im in enumerate(imgs):
        canvas.paste(im, (c * size, row * size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", default="results"); a = ap.parse_args()
    out = a.out; os.makedirs(out, exist_ok=True)
    scales, seeds = ([1.0], [1]) if a.quick else (SCALES, SEEDS)
    styles = {"scifi": STYLES["scifi"]} if a.quick else STYLES
    gen = get_generator(a.dry); neg = NEGATIVE + NEG_EXTRA; rows = []

    for path in sorted(glob.glob("sketches/*.*")):
        name = os.path.splitext(os.path.basename(path))[0]
        ctrl = preprocess_sketch(path, crop=CROPS.get(name)); ctrl.save(f"{out}/{name}_control.png")
        subj = SPECIFIC.get(name, "a creative concept"); made = {}
        # ---- (1) sweep ----
        grid = Image.new("RGB", (512 * (len(scales) + 1), 512 * len(styles)), "white")
        for r, (style, tmpl) in enumerate(styles.items()):
            grid.paste(ctrl, (0, r * 512))
            for c, sc in enumerate(scales):
                for seed in seeds:
                    o = gen(ctrl, tmpl.format(s=subj), neg, sc, seed); made[(style, sc, seed)] = o
                    o.save(f"{out}/{name}_{style}_cs{sc}_s{seed}.png")
                    raw, chance, adj = sketch_recall(ctrl, o)
                    rows.append(dict(sketch=name, style=style, control_scale=sc, seed=seed,
                                     recall=raw, chance=chance, adjusted=adj))
                    if seed == seeds[0]:
                        grid.paste(label(o, f"{style} cs={sc} adj={adj:.2f}"), ((c + 1) * 512, r * 512))
        grid.save(f"{out}/{name}_grid.jpg", quality=90)
        # ---- (2) seed variation at scale 1.0 ----
        sg = Image.new("RGB", (512 * (len(seeds) + 1), 512 * len(styles)), "white")
        for r, style in enumerate(styles):
            paste_row(sg, [ctrl] + [label(made[(style, 1.0, s)], f"{style} seed={s}") for s in seeds], r)
        sg.save(f"{out}/{name}_seeds.jpg", quality=90)
        # ---- (3) ablation: map (v1/v2) x prompt (short/specific), scale 1.0, seed 1 ----
        legacy = legacy_preprocess_sketch(path)
        ab = Image.new("RGB", (512 * 6, 512 * len(styles)), "white")
        for r, (style, tmpl) in enumerate(styles.items()):
            cells = [label(legacy, "v1 map"),
                     label(gen(legacy, tmpl.format(s=SHORT[name] if name in SHORT else subj), neg, 1.0, 1), "v1 map + short prompt"),
                     label(gen(legacy, tmpl.format(s=subj), neg, 1.0, 1), "v1 map + specific prompt"),
                     label(ctrl, "v2 map"),
                     label(gen(ctrl, tmpl.format(s=SHORT[name] if name in SHORT else subj), neg, 1.0, 1), "v2 map + short prompt"),
                     label(gen(ctrl, tmpl.format(s=subj), neg, 1.0, 1), "v2 map + specific prompt")]
            paste_row(ab, cells, r)
        ab.save(f"{out}/{name}_ablation.jpg", quality=90)

    df = pd.DataFrame(rows); df.to_csv(f"{out}/metrics.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for key, a_ in zip(["sketch", "style"], ax):
        for n, d in df.groupby(key):
            g = d.groupby("control_scale").adjusted.agg(["mean", "std"]).fillna(0)
            a_.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", capsize=3, label=n)
        a_.set_xlabel("ControlNet conditioning scale"); a_.set_title(f"by {key}"); a_.grid(alpha=.3); a_.legend()
    ax[0].set_ylabel("sketch recall above chance (mean +- std)")
    plt.tight_layout(); plt.savefig(f"{out}/recall_vs_scale.png", dpi=150)
    print(df.groupby(["sketch", "control_scale"])[["recall", "chance", "adjusted"]].mean().round(3))


if __name__ == "__main__":
    main()
