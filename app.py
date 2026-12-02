"""Optional bonus: Gradio web UI.  python app.py"""
import gradio as gr
from pipeline import load_pipe, generate
from preprocess import preprocess_sketch

pipe = load_pipe()


def run(sketch, prompt, scale, steps, guidance, seed):
    ctrl = preprocess_sketch(sketch)
    return ctrl, generate(pipe, ctrl, prompt, control_scale=scale,
                          steps=int(steps), guidance=guidance, seed=int(seed))


gr.Interface(
    run,
    [gr.Image(type="pil", label="Sketch (dark lines on white)"),
     gr.Textbox(label="Prompt", value="a futuristic building, photorealistic, golden hour"),
     gr.Slider(0, 2, 1.0, label="ControlNet strength"),
     gr.Slider(10, 50, 30, step=1, label="Steps"),
     gr.Slider(1, 15, 7.5, label="Guidance (CFG)"),
     gr.Number(42, label="Seed")],
    [gr.Image(label="Processed control map"), gr.Image(label="Result")],
    title="Sketch to Image",
).launch()
