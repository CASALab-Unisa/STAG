"""
STAG Demo — single-clip inference
==================================
Run the full STAG pipeline on ONE audio clip and save the per-word heatmaps
(2D spectro-temporal map, 1D collapse, white/black-box components) plus the
generated caption. No ground truth or metrics involved.

Usage
-----
    python demo.py <audio_path> [prompt] [save_dir] [options]

Positional arguments
    audio_path    Path to .wav (or .mp3) file
    prompt        Text prompt  [default: the EVAL_PROMPT in config.py]
    save_dir      Folder for the output heatmaps  [default: vis_demo]

Options
    --model       HuggingFace model id or local path  [default: Qwen/Qwen2.5-Omni-3B]
    --max-tokens  Max tokens to generate  [default: 256]
    --list-models Print all registered models and exit

Example
    python demo.py test.wav "Write a one-sentence caption for this sound:" vis_demo \
        --model Qwen/Qwen2.5-Omni-3B
"""

import os
import sys
import json
import argparse

from stag.config import EVAL_PROMPT
from stag.runners import get_demo_runner, list_models


def _load_gt_events(audio_path, annotations_path):
    """
    Load ground-truth events for the temporal annotation header drawn above each heatmap.
    If no path is given, a sidecar JSON next to the audio (same name, .json) is
    used when present. Accepts either {label: [[start, end], ...]} or a list of
    {"label", "start", "end"} entries. Returns None when nothing is available.
    """
    path = annotations_path
    if not path:
        cand = os.path.splitext(audio_path)[0] + ".json"
        path = cand if os.path.isfile(cand) else None
    if not path or not os.path.isfile(path):
        return None

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    events = []
    if isinstance(data, dict):
        data = data.get("event", data)          # tolerate {"event": {...}} wrappers
        for label, intervals in data.items():
            for iv in intervals:
                if len(iv) == 2:
                    events.append({"label": label,
                                   "start": float(iv[0]), "end": float(iv[1])})
    elif isinstance(data, list):
        for e in data:
            events.append({"label": e.get("label", ""),
                           "start": float(e["start"]), "end": float(e["end"])})
    return events or None


def main():
    parser = argparse.ArgumentParser(
        description="STAG Demo — single-clip inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("audio_path", nargs="?", default=None,
                        help="Path to audio file (.wav / .mp3)")
    parser.add_argument("prompt",     nargs="?", default=EVAL_PROMPT,
                        help=f"Text prompt for the model  [default: {EVAL_PROMPT!r}]")
    parser.add_argument("save_dir",   nargs="?", default="vis_demo",
                        help="Output directory for heatmaps  [default: vis_demo]")
    parser.add_argument("--model",      default="Qwen/Qwen2.5-Omni-3B",
                        help="HuggingFace model id or local path  [default: Qwen/Qwen2.5-Omni-3B]")
    parser.add_argument("--max-tokens", type=int, default=256,
                        dest="max_tokens",
                        help="Max new tokens to generate  [default: 256]")
    parser.add_argument("--annotations", default=None,
                        help="JSON with ground-truth events for the temporal annotation header above each "
                             "heatmap  [default: sidecar <audio>.json if present]")
    parser.add_argument("--no-text-panel", action="store_true", dest="no_text_panel",
                        help="Save only the spectrogram heatmap, without the temporal "
                             "annotation header on top and the caption panel below")
    parser.add_argument("--list-models", action="store_true", dest="list_models",
                        help="Print all registered models and exit")

    args = parser.parse_args()

    if args.list_models:
        print("\nRegistered models:")
        for m in list_models():
            print(f"  {m}")
        return

    if not args.audio_path:
        parser.print_help()
        sys.exit(1)

    gt_events = _load_gt_events(args.audio_path, args.annotations)

    print(f"[DEMO] Model    : {args.model}")
    print(f"[DEMO] Audio    : {args.audio_path}")
    print(f"[DEMO] Prompt   : {args.prompt}")
    print(f"[DEMO] Save dir : {args.save_dir}")
    print(f"[DEMO] GT events : {len(gt_events) if gt_events else 0} (temporal annotation header {'on' if gt_events else 'off'})")

    run_demo = get_demo_runner(args.model)
    run_demo(
        audio_path=args.audio_path,
        prompt=args.prompt,
        save_dir=args.save_dir,
        model_name=args.model,
        max_new_tokens=args.max_tokens,
        gt_events=gt_events,
        disable_text_panel=args.no_text_panel,
    )


if __name__ == "__main__":
    main()
