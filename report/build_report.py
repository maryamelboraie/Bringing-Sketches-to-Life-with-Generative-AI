"""Builds report.pdf from results_v1/ + results/ (run from repo root: python report/build_report.py)."""
import os
from PIL import Image, ImageOps
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image as RLImage, KeepTogether)

AUTHOR = "[Your name]"
REPO = "[GitHub repository link]"
R1, R2, SK = "results_v1", "results", "sketches"
os.makedirs("report/tiles", exist_ok=True)
SC = ["0_4", "0_7", "1_0", "1_3"]


def tile(src, name, box=None, size=360, crop_grid=False):
    im = Image.open(src)
    im = ImageOps.exif_transpose(im).convert("RGB")
    if crop_grid:                      # first 512x512 cell of a result grid = the v1 control map
        im = im.crop((0, 0, 512, 512))
    im = ImageOps.pad(im, (size, size), color=(255, 255, 255))
    p = f"report/tiles/{name}.jpg"; im.save(p, quality=85); return p


def img(p, w): return RLImage(p, width=w, height=w)


base = ParagraphStyle("b", fontName="Helvetica", fontSize=9, leading=11.4, alignment=TA_JUSTIFY, spaceAfter=3.5)
h1 = ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=11, leading=13, spaceBefore=5, spaceAfter=2.5, alignment=0, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=9.3, spaceBefore=2, spaceAfter=1.5, alignment=0)
title = ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=15, leading=18, alignment=0, spaceAfter=2)
sub = ParagraphStyle("s", parent=base, fontSize=9, textColor=colors.HexColor("#444444"), alignment=0, spaceAfter=4)
cap = ParagraphStyle("c", parent=base, fontSize=8, leading=9.8, textColor=colors.HexColor("#333333"), spaceAfter=5)
hdr = ParagraphStyle("hd", parent=base, fontSize=7.5, leading=9, alignment=1, spaceAfter=0)
ref = ParagraphStyle("r", parent=base, fontSize=8, leading=9.6, alignment=0, spaceAfter=1.2, leftIndent=10, firstLineIndent=-10)
P = lambda t, s=base: Paragraph(t, s)

# ---------- figures ----------
names = ["building", "character", "product"]
# Fig 1: original photo | v1 control | v2 control
t1 = [[P("", hdr), P("Original photo", hdr), P("v1 control map<br/>(grey threshold)", hdr), P("v2 control map<br/>(blue-ink extraction)", hdr)]]
for n in names:
    t1.append([P(n.capitalize(), hdr),
               img(tile(f"{SK}/{n}.jpeg", f"{n}_orig"), 2.6 * cm),
               img(tile(f"{R1}/{n}_grid.jpg", f"{n}_v1", crop_grid=True), 2.6 * cm),
               img(tile(f"{R2}/{n}_control.png", f"{n}_v2"), 2.6 * cm)])
fig1 = Table(t1, colWidths=[2.2 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm])

# Fig 2: control | cs 0.4 .. 1.3  (style per row)
rows2 = [("building", "photoreal"), ("character", "watercolor"), ("product", "photoreal")]
t2 = [[P("", hdr), P("v1 control map", hdr)] + [P(f"scale {s.replace('_', '.')}", hdr) for s in SC]]
for n, st in rows2:
    t2.append([P(f"{n.capitalize()}<br/>({st})", hdr), img(tile(f"{R1}/{n}_grid.jpg", f"{n}_v1b", crop_grid=True), 2.95 * cm)] +
              [img(tile(f"{R1}/{n}_{st}_cs{s}.png", f"{n}_{st}_{s}"), 2.95 * cm) for s in SC])
fig2 = Table(t2, colWidths=[2.1 * cm] + [3.05 * cm] * 5)

# Fig 3: control | photoreal | scifi | watercolor @ cs 1.0
t3 = [[P("", hdr), P("v1 control map", hdr), P("photorealistic", hdr), P("sci-fi concept art", hdr), P("watercolor", hdr)]]
for n in names:
    t3.append([P(n.capitalize(), hdr), img(tile(f"{R1}/{n}_grid.jpg", f"{n}_v1c", crop_grid=True), 3.6 * cm)] +
              [img(tile(f"{R1}/{n}_{st}_cs1_0.png", f"{n}_{st}_1_0"), 3.6 * cm) for st in ["photoreal", "scifi", "watercolor"]])
fig3 = Table(t3, colWidths=[2.2 * cm] + [3.7 * cm] * 4)
for f in (fig1, fig2, fig3):
    f.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 1), ("RIGHTPADDING", (0, 0), (-1, -1), 1),
                           ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))

# Table 1 from results_v1/metrics.csv
import pandas as pd
d = pd.read_csv(f"{R1}/metrics.csv")
m = d.groupby(["sketch", "control_scale"]).recall.mean().unstack()
overall = d.groupby("control_scale").recall.mean()
tb = [["Sketch (mean over 3 styles)", "0.4", "0.7", "1.0", "1.3"]]
for n in names: tb.append([n.capitalize()] + [f"{m.loc[n, c]:.2f}" for c in m.columns])
tb.append(["All sketches"] + [f"{overall[c]:.2f}" for c in overall.index])
tab = Table(tb, colWidths=[5 * cm] + [1.8 * cm] * 4)
tab.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                         ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                         ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black), ("LINEABOVE", (0, -1), (-1, -1), 0.4, colors.grey),
                         ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))

# ---------- text ----------
S = []
S += [P("Bringing Sketches to Life with Generative AI", title),
      P(f"Sketch-to-image generation with Stable Diffusion 1.5 and ControlNet &nbsp;|&nbsp; {AUTHOR} &nbsp;|&nbsp; Code: {REPO}", sub)]

S += [P("1. Introduction", h1),
      P("This project turns rough ballpoint-pen sketches into finished images with a pretrained diffusion model: the drawn "
        "structure should be preserved while a text prompt supplies materials, lighting and style. I drew three sketches on "
        "lined notebook paper and photographed them with a phone: a T-shaped office building with a road and a small car "
        "(<i>building</i>), a cartoon warrior holding a sword (<i>character</i>) and a faceted armchair (<i>product</i>). The "
        "experiments study how faithfully the sketch is followed as the conditioning strength, the prompt style and the input "
        "preprocessing change, and how this can be measured.")]

S += [P("2. Method", h1),
      P("2.1 Models and tools", h2),
      P("Stable Diffusion 1.5 [1] is a latent diffusion model: a VAE maps images to a 64x64x4 latent space, a U-Net "
        "iteratively denoises a Gaussian-noise latent, and a CLIP text encoder [3] conditions the U-Net through cross-attention. "
        "I add the ControlNet v1.1 scribble model [2] using Hugging Face <i>diffusers</i> [4], with the UniPC scheduler [5], "
        "30 steps, guidance scale 7.5, 512x512 resolution, fp16 on a GPU. No model was trained; the work is the pipeline, "
        "the sketch preprocessing and the evaluation."),
      P("2.2 How the sketch influences the image", h2),
      P("ControlNet is a trainable copy of the U-Net encoder that receives the control image (the processed sketch) next to "
        "the noisy latent. Its outputs pass through zero-initialised convolutions and are added to the frozen U-Net's skip "
        "connections and middle block at <i>every</i> denoising step, multiplied by the <i>conditioning scale</i> (cs). The sketch is "
        "therefore not an initial image as in img2img: generation starts from pure noise and the lines act as a spatial "
        "constraint throughout. A low cs lets the prompt dominate, a high cs enforces the lines; the prompt controls appearance "
        "(material, light, background). The scribble model expects white strokes on a black background."),
      P("2.3 Sketch preprocessing", h2),
      P("<b>v1 (baseline):</b> grey-scale conversion, padding to a square, threshold at 128, inversion. <b>v2 (final):</b> "
        "segment the blue pen ink in HSV space (hue 100-140, saturation >= 45), remove specks under 40 px, crop away stray marks, "
        "centre the drawing in a square with an 8% margin and dilate strokes by 5 px (<i>preprocess.py</i>, with a dark-ink fallback)."),
      P("2.4 Evaluation", h2),
      P("<i>Sketch recall</i> is the fraction of sketch-stroke pixels that lie within 6 px of a Canny edge of the generated image "
        "(<i>metrics.py</i>). It measures line coverage; its limits are discussed in Section 5.")]

S += [P("3. Experimental setup", h1),
      P("For each sketch I generated 3 styles (photorealistic, sci-fi concept art, watercolor) x 4 control scales "
        "(0.4, 0.7, 1.0, 1.3) = 36 images with seed 42 and v1 control maps. Prompts had the form "
        "&ldquo;&lt;subject&gt;, &lt;style suffix&gt;&rdquo; with the subjects &ldquo;a futuristic skyscraper&rdquo;, &ldquo;a fantasy warrior "
        "character&rdquo; and &ldquo;a modern designer chair&rdquo;; negative prompt: &ldquo;blurry, low quality, deformed, extra limbs, text, "
        "watermark, cartoon sketch lines&rdquo;.")]

S += [P("4. Results", h1),
      KeepTogether([fig1, P("<b>Figure 1.</b> Preprocessing. v1 control maps contain shadows, the page edge and ruled lines; "
                            "v2 maps contain only the drawing.", cap)]),
      KeepTogether([fig2, P("<b>Figure 2.</b> Effect of the ControlNet scale (v1 control maps, seed 42). At 0.4 the sketch is ignored; "
                            "from 0.7 the layout appears; 1.0 and 1.3 follow the lines closely.", cap)]),
      KeepTogether([fig3, P("<b>Figure 3.</b> Same sketch and scale (1.0), different style prompts: the structure stays fixed while "
                            "materials, light and background change.", cap)]),
      KeepTogether([P("<b>Table 1.</b> Mean sketch recall (v1 control maps, seed 42). Character values are inflated; see Section 5.", cap), tab])]

S += [P("5. Analysis", h1),
      P("<b>Conditioning scale.</b> At cs = 0.4 the output ignores the sketch in all nine cases (a close-up face, a generic "
        "armchair, a rounded tower). From 0.7 the layout emerges; at 1.0 the building keeps its T-shaped roof and diagonal element, the "
        "character keeps the diagonal sword and triangular cloak, and the chair keeps its faceted shell. At 1.3 results become "
        "stiffer, with artifacts (stray triangles on the building, a washed-out watercolor chair) and almost no recall gain "
        "over 1.0 for building and product (+0.01 to +0.02). A scale of 0.7-1.0 is the practical sweet spot."),
      P("<b>Style.</b> Sci-fi and watercolor prompts kept the figure readable at cs >= 1.0. The photorealistic prompt failed for the character: "
        "&ldquo;fantasy warrior character&rdquo; produced a portrait close-up at low scale, and at high scale the triangle body "
        "became a pyramid emblem on a wooden panel. Photorealism has a strong face/portrait prior in SD 1.5."),
      P("<b>The control map matters more than expected.</b> Anything white in the control map becomes scene geometry. The ruled "
        "notebook lines became window shutters and an arch around the character; the page edge became a wooden board, neon "
        "doorframe or paper sheet behind the chair; the padding produced vertical bands beside the building (Fig. 1 and 2). "
        "Strokes were also reinterpreted: the road lines and car of the building sketch became a ramp attached to the "
        "tower, and the vague prompt &ldquo;futuristic skyscraper&rdquo; made the building taller than drawn."),
      P("<b>The recall metric is misleading on dirty maps.</b> Table 1 reports 0.77-0.95 for the character but 0.24-0.32 for the "
        "other sketches, although the character's photorealistic results are visually the worst. The ruled lines were rendered as "
        "shutters and then counted as matches, so the metric rewards edge-dense images. I therefore added a chance baseline "
        "(the same sketch translated by 96 px) and an adjusted score to <i>metrics.py</i>.")]

S += [P("6. Limitations and future work", h1),
      P("Each condition uses one seed, so differences between neighbouring scales are not statistically established. The v2 "
        "preprocessing, the chance-adjusted metric and a script for 3 seeds with more specific prompts are implemented in the repository "
        "(<i>run_experiments.py</i>) and Fig. 1 shows the improved control maps, but the full rerun is not reported here. Further "
        "directions: ControlNet for SDXL, a LoRA fine-tuned on my drawing style, combining scribble with depth control, and "
        "a learned similarity measure (e.g. LPIPS on line drawings extracted from the outputs) instead of Canny recall.")]

S += [P("7. Reproducibility", h1),
      P("<font face='Courier' size='8'>pip install -r requirements.txt; python preprocess.py; python run_experiments.py; python app.py</font>. "
        "Models: stable-diffusion-v1-5/stable-diffusion-v1-5 and lllyasviel/control_v11p_sd15_scribble (Hugging Face). Settings: 512x512, "
        "UniPC, 30 steps, CFG 7.5, cs in {0.4, 0.7, 1.0, 1.3}, seed 42 (v1 results are in <i>results_v1/</i>). All sketches are my own drawings. "
        "<b>AI assistance:</b> Claude (Anthropic) helped write the code and draft this report; I ran all experiments and checked the results."),
      P("References", h2),
      P("[1] R. Rombach et al., High-Resolution Image Synthesis with Latent Diffusion Models, CVPR 2022.", ref),
      P("[2] L. Zhang, A. Rao, M. Agrawala, Adding Conditional Control to Text-to-Image Diffusion Models, ICCV 2023 (arXiv:2302.05543); "
        "model: huggingface.co/lllyasviel/control_v11p_sd15_scribble.", ref),
      P("[3] A. Radford et al., Learning Transferable Visual Models From Natural Language Supervision (CLIP), ICML 2021.", ref),
      P("[4] P. von Platen et al., Diffusers: State-of-the-art diffusion models, github.com/huggingface/diffusers.", ref),
      P("[5] W. Zhao et al., UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models, NeurIPS 2023.", ref),
      P("[6] Stable Diffusion v1.5 weights: huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5. Also: Gradio, OpenCV (Canny edge detector), PyTorch, ReportLab.", ref)]

doc = SimpleDocTemplate("report/report.pdf", pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
                        topMargin=1.5 * cm, bottomMargin=1.4 * cm, title="Bringing Sketches to Life with Generative AI", author=AUTHOR)
doc.build(S)
print("built")
