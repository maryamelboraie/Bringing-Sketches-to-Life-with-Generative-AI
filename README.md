# Bringing Sketches to Life with Generative AI

Sketch-to-image generation: hand-drawn pen sketches -> images, using **Stable Diffusion 1.5 + ControlNet (scribble)**.
Report: `report/report.pdf` (3 pages).

| Sketch (photo) | Control map (v2) | Example result (scale 1.0) |
|---|---|---|
| `sketches/building.jpeg` | `results/building_control.png` | `results_v1/building_scifi_cs1_0.png` |
| `sketches/character.jpeg` | `results/character_control.png` | `results_v1/character_watercolor_cs1_0.png` |
| `sketches/product.jpeg` | `results/product_control.png` | `results_v1/product_photoreal_cs1_0.png` |

## How it works
ControlNet is a trainable copy of the Stable Diffusion U-Net encoder. The processed sketch (white strokes on black) is fed to it,
and its outputs are added to the frozen U-Net at every denoising step, scaled by `controlnet_conditioning_scale`.
Generation starts from noise (not from the sketch); the lines constrain *structure*, the text prompt controls *appearance*.

## Files
- `pipeline.py` - model loading + generation (`load_pipe`, `generate`); `legacy_preprocess_sketch` = baseline v1.
- `preprocess.py` - v2 preprocessing: blue-ink extraction, speck removal, centred crop (fallback for dark ink).
- `metrics.py` - sketch recall, chance baseline and adjusted recall.
- `run_experiments.py` - sweep sketch x style x scale x seed, saves grids, `results/metrics.csv`, `results/recall_vs_scale.png`, seed-variation grids (`*_seeds.jpg`) and an ablation of control map (v1/v2) x prompt (short/specific) (`*_ablation.jpg`).
- `config.py` - shared negative prompts.
- `app.py` - optional Gradio UI.
- `colab_run.ipynb` - one-click experiment run on Colab.
- `results_v1/` - first experiment run (v1 control maps, seed 42, 36 images + grids + metrics.csv) used in the report.
- `report/build_report.py` - rebuilds `report/report.pdf`.

## Run on Google Colab (no local GPU needed)
Open `colab_run.ipynb` in Colab (T4 GPU), run the cells in order (upload the repo zip when asked).
`python run_experiments.py --quick` is a fast smoke test; `--dry` tests the code path without a model.

## Setup & reproduce
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # GPU with >= 6 GB VRAM (e.g. Colab T4); CPU works but is slow
python preprocess.py                   # control maps from sketches/ -> results/
python run_experiments.py              # full sweep (3 sketches x 3 styles x 4 scales x 3 seeds)
python app.py                          # optional web UI
```
Settings: 512x512, UniPC scheduler, 30 steps, CFG 7.5, control scale 0.4 / 0.7 / 1.0 / 1.3, seeds 1-3 (v1 run: seed 42).
Models download automatically from Hugging Face on first run.
Note: `results_v1` used the v1 preprocessing and short prompts; `run_experiments.py` uses v2 preprocessing and more specific prompts.

## Credits
- Stable Diffusion v1.5 - https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5 (Rombach et al., CVPR 2022)
- ControlNet v1.1 scribble - https://huggingface.co/lllyasviel/control_v11p_sd15_scribble (Zhang et al., ICCV 2023)
- Hugging Face diffusers, Gradio, OpenCV, PyTorch, pandas, matplotlib, ReportLab
- Sketches: drawn by the author. AI assistance: Claude (Anthropic) helped write code and draft the report.
