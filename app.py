"""
STAG — interactive demo (local Gradio app).
===========================================
Upload an audio clip, let an audio MLLM caption it, then inspect — for every
generated word — the spectro-temporal region that supported it.

Run:
    python app.py                 # opens http://127.0.0.1:7860

Notes
-----
* Runs fully locally and requires a GPU.
"""

import os
import re
import glob
import tempfile

import gradio as gr

from stag.config import EVAL_PROMPT
from stag.runners import get_demo_runner, list_models
from demo import _load_gt_events

DEFAULT_MODEL = "Qwen/Qwen2.5-Omni-3B"
EXAMPLE_AUDIO = os.path.join("examples", "test.wav")

_WORD_RE = re.compile(r"^(\d+)_(.+)\.jpg$")


def _resolve_annotations(audio_path, ann_path):
    """
    Resolve the ground-truth event file for the given audio. Priority:
    an explicitly uploaded file, then a sidecar next to the audio, then an
    ``examples/<name>.json`` match (Gradio copies example clips to a temp path,
    so the sidecar next to the original is no longer adjacent to `audio_path`).
    """
    if ann_path:
        return ann_path
    sidecar = os.path.splitext(audio_path)[0] + ".json"
    if os.path.isfile(sidecar):
        return sidecar
    example_json = os.path.join("examples", os.path.splitext(os.path.basename(audio_path))[0] + ".json")
    if os.path.isfile(example_json):
        return example_json
    return None


def _collect_word_maps(vis_dir):
    """Return [(reading_label, image_path), ...] for the per-word heatmaps, in reading order."""
    items = []
    for path in glob.glob(os.path.join(vis_dir, "*.jpg")):
        m = _WORD_RE.match(os.path.basename(path))
        if m:
            items.append((int(m.group(1)), m.group(2), path))
    items.sort(key=lambda x: x[0])  # token order = reading order
    return [(f"{n + 1}. {word}", path) for n, (_, word, path) in enumerate(items)]


def analyze(audio_path, prompt, show_panel, annotations_file, model_name,
            progress=gr.Progress()):
    if not audio_path:
        raise gr.Error("Please provide an audio clip first.")

    prompt = (prompt or EVAL_PROMPT).strip()
    ann_path = None
    if annotations_file is not None:
        ann_path = annotations_file if isinstance(annotations_file, str) else annotations_file.name
    ann_path = _resolve_annotations(audio_path, ann_path)
    gt_events = _load_gt_events(audio_path, ann_path)

    progress(0.1, desc="Loading the model and running STAG…")
    vis_dir = tempfile.mkdtemp(prefix="stag_ui_")
    run_demo = get_demo_runner(model_name)
    caption = run_demo(
        audio_path=audio_path,
        prompt=prompt,
        save_dir=vis_dir,
        model_name=model_name,
        gt_events=gt_events,
        disable_text_panel=not show_panel,
    )

    progress(0.95, desc="Rendering explanations…")
    word_maps = _collect_word_maps(vis_dir)
    mapping = {label: path for label, path in word_maps}
    labels = list(mapping.keys())

    if not labels:
        raise gr.Error("No word-level heatmaps were produced for this clip.")

    caption_md = f"""
<div style="border:1px solid var(--border-color-primary,#e0e0e0); border-radius:12px;
            padding:18px 22px; background:var(--block-background-fill,#fafafa);">
  <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em;
              opacity:0.55; margin-bottom:8px;">Generated caption</div>
  <div style="font-size:1.35rem; line-height:1.5;">{caption.strip()}</div>
</div>

<div style="font-size:0.9rem; opacity:0.7; margin-top:10px;">
  Browse the words with the dropdown or the arrows to see the region that supported each one.
</div>
"""
    state = {"labels": labels, "map": mapping}
    return caption_md, gr.update(choices=labels, value=labels[0]), mapping[labels[0]], state


def load_example_annotations(audio_path):
    """Run only when the example clip is selected."""
    ann = _resolve_annotations(audio_path, None) if audio_path else None
    return gr.update(value=ann) if ann else gr.update()


def show_word(label, state):
    """Return the heatmap for the selected word (dropdown selection)."""
    if not label or not state:
        return None
    return state["map"].get(label)


def navigate(delta, current_label, state):
    """Step to the previous/next word (arrow buttons); wraps around."""
    labels = (state or {}).get("labels", [])
    if not labels:
        return gr.update(), None
    idx = labels.index(current_label) if current_label in labels else 0
    idx = (idx + delta) % len(labels)
    new_label = labels[idx]
    return new_label, state["map"][new_label]


DESCRIPTION = """
<div align="center">

# STAG: Spectro-Temporal Audio Grounding

Post-hoc, token-level explanations for audio MLLMs, grounded jointly in **time** and **frequency**.

</div>

Upload a sound (or pick the example), and the model will caption it. For **each generated word**,
STAG shows the spectro-temporal region of the input that drove it: *which frequency bands, at which
moments*. Provide a ground-truth event file to overlay the **temporal annotation header** on top.
"""


def build_ui():
    with gr.Blocks(title="STAG: Spectro-Temporal Audio Grounding") as demo:
        gr.Markdown(DESCRIPTION)
        state = gr.State({})

        with gr.Row():
            with gr.Column(scale=1):
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                 label="Input audio")
                prompt = gr.Textbox(value=EVAL_PROMPT, label="Prompt", lines=2)
                show_panel = gr.Checkbox(
                    value=True, label="Show temporal annotation header + caption panel")

                with gr.Accordion("Advanced", open=False):
                    model_name = gr.Dropdown(choices=list_models(), value=DEFAULT_MODEL,
                                             label="Model")
                    annotations = gr.File(label="Ground-truth events (optional JSON)",
                                          file_types=[".json"])

                run_btn = gr.Button("Analyze", variant="primary")
                gr.Examples(examples=[[EXAMPLE_AUDIO]], inputs=[audio],
                            outputs=[annotations],
                            fn=load_example_annotations, run_on_click=True,
                            label="Example clip")

            with gr.Column(scale=1):
                caption_out = gr.Markdown()
                word = gr.Dropdown(choices=[], label="Generated word", interactive=True)
                heatmap = gr.Image(label="Spectro-temporal explanation", type="filepath")
                with gr.Row():
                    prev_btn = gr.Button("◀ Previous")
                    next_btn = gr.Button("Next ▶")

        run_btn.click(
            analyze,
            inputs=[audio, prompt, show_panel, annotations, model_name],
            outputs=[caption_out, word, heatmap, state],
        )
        word.change(show_word, inputs=[word, state], outputs=heatmap)
        prev_btn.click(lambda cur, st: navigate(-1, cur, st),
                       inputs=[word, state], outputs=[word, heatmap])
        next_btn.click(lambda cur, st: navigate(+1, cur, st),
                       inputs=[word, state], outputs=[word, heatmap])

        gr.Markdown(
            "<sub>Runs locally on a GPU. Each analysis loads the model and runs the full "
            "STAG pipeline, so allow a short wait for the result.</sub>"
        )
    return demo


if __name__ == "__main__":
    build_ui().launch(theme=gr.themes.Soft())
