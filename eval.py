"""
STAG Evaluation — unified CLI
===============================
Evaluate STAG explainability on any registered Audio-Language Model.

Usage
-----
    python eval.py <model_name> <dataset_path> [vis_path] [options]

Positional arguments
    model_name      HuggingFace model id or local path (e.g. Qwen/Qwen2.5-Omni-3B)
    dataset_path    Path to the evaluation dataset
    vis_path        (optional) folder for visual output  [default: '']
                    When set, per-word heatmaps (and counterfactual artifacts,
                    if --counterfactual) are saved; otherwise metrics only.

Options
    --semantic-match       Enable semantic matching (WordNet + sentence-transformers)
    --semantic-threshold   Similarity threshold for semantic matching  [default: 0.8]
    --dataset-type         {audiocaps, audiotime}  [default: auto-detect]
    --max-tokens           Max tokens to generate  [default: 256]
    --max-samples          Limit the number of samples
    --output-json          Save the final metrics to a JSON file
    --counterfactual       Run the counterfactual faithfulness analysis
    --cf-dir               Output dir for counterfactual results (no vis_path case)
    --list-models          Print all registered models and exit

Dataset format
--------------
AudioCaps / AudioSet Strong:
    dataset_path/
        audio/           ← .wav files named by YouTube ID
        annotations.json ← [{ytid, captions, events: [{label, start, end}]}]
        categories.json  ← {class_name: class_id}

AudioTime-test:
    dataset_path/
        audio/
        ordering_captions.json

Adding a new model
    1. Create runners/<family>.py with run()
    2. Register it in runners/__init__.py:MODEL_REGISTRY
    (see the README for the full integration guide)
"""

import os
import sys
import argparse
import random
import warnings

import numpy as np

from stag.evaluation.datasets import load_dataset
from stag.runners import get_runner, list_models

warnings.filterwarnings("ignore")

# Force determinism
random.seed(1024)
np.random.seed(1024)
try:
    import torch
    torch.manual_seed(1024)
    torch.cuda.manual_seed_all(1024)
except ImportError:
    pass

try:
    import transformers
    transformers.set_seed(1024)
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Aggregate results helper
# ---------------------------------------------------------------------------

def aggregate(results: list) -> dict:
    """Average per-sample metric lists into scalar values."""
    res_avg = []
    res_sum = []
    for i in range(len(results[0])):
        values = []
        for r in results:
            values.extend(r[i])
        res_avg.append(sum(values) / len(values) if values else 0.0)
        res_sum.append(sum(values))

    (event_tiou, func_silence, rougel, meteor, prec, rec,
     _tp, _hallu, _unk) = res_avg

    # Event-F1 (Event-tIoU + Func-Silence)
    f1_event = 2 * event_tiou * func_silence / (event_tiou + func_silence + 1e-8)

    # Event counts
    total_tp = res_sum[6]
    total_hallu = res_sum[7]
    total_unknown = res_sum[8]
    total_events_generated = total_tp + total_hallu + total_unknown
    hallucination_rate = total_hallu / total_events_generated if total_events_generated > 0 else 0.0
    unknown_rate = total_unknown / total_events_generated if total_events_generated > 0 else 0.0

    return dict(
        event_tiou=event_tiou,
        func_silence=func_silence,
        event_f1=f1_event,
        precision=prec,
        recall=rec,
        event_tp=total_tp,
        event_hallucinations=total_hallu,
        event_unknowns=total_unknown,
        event_hallucination_rate=hallucination_rate,
        event_unknown_rate=unknown_rate,
        rougel=rougel,
        meteor=meteor,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="STAG Evaluation — Spectro-Temporal Audio Grounding",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("model_name",    nargs="?", default=None,
                        help="HuggingFace model id or local path")
    parser.add_argument("dataset_path",  nargs="?", default=None,
                        help="Path to evaluation dataset")
    parser.add_argument("vis_path",      nargs="?", default="",
                        help="Folder for visual output (optional)")
    parser.add_argument("--semantic-match", action="store_true",
                        dest="semantic_match",
                        help="Enable semantic matching (WordNet synsets + "
                             "sentence-transformers cosine similarity)")
    parser.add_argument("--semantic-threshold", type=float, default=0.8,
                        dest="semantic_threshold",
                        help="Threshold for semantic similarity (default: 0.8)")
    parser.add_argument("--dataset-type", choices=["auto", "audiocaps", "audiotime"],
                        default="auto", dest="dataset_type",
                        help="Dataset format (default: auto-detect from path)")
    parser.add_argument("--max-tokens",  type=int, default=256,
                        dest="max_tokens",
                        help="Max new tokens to generate (default: 256)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit the number of samples to process")
    parser.add_argument("--output-json", type=str, default="",
                        dest="output_json",
                        help="Path to save the final metrics in JSON format")
    parser.add_argument("--counterfactual", action="store_true",
                        help="Run the counterfactual faithfulness analysis. "
                             "With vis_path also saves masked audio and visualizations; "
                             "otherwise only quantitative results (cf_results.json).")
    parser.add_argument("--cf-dir", type=str, default="cf_output",
                        help="Output directory for counterfactual results when no "
                             "vis_path is given (use one per dataset, e.g. cf_audiotime)")
    parser.add_argument("--list-models", action="store_true",
                        dest="list_models",
                        help="Print all registered models and exit")

    args = parser.parse_args()

    if args.list_models:
        print("\nRegistered models:")
        for m in list_models():
            print(f"  {m}")
        return

    if not args.model_name or not args.dataset_path:
        parser.print_help()
        sys.exit(1)

    # Load data
    print(f"[EVAL] Dataset : {args.dataset_path}  (type={args.dataset_type})")

    import stag.evaluation.metrics as metrics
    metrics.SEMANTIC_MATCH = args.semantic_match
    metrics.SEMANTIC_THRESHOLD = args.semantic_threshold
    if args.semantic_match:
        print(f"[EVAL] Semantic Match Enabled (Threshold: {args.semantic_threshold})")

    input_data = load_dataset(args.dataset_path, args.dataset_type)
    if args.max_samples:
        input_data = input_data[:args.max_samples]

    print(f"[EVAL] Samples  : {len(input_data)}")
    print(f"[EVAL] Model    : {args.model_name}")
    if args.vis_path:
        os.makedirs(args.vis_path, exist_ok=True)
        print(f"[EVAL] Vis dir  : {args.vis_path}")
    if args.output_json:
        print(f"[EVAL] Metrics  : {args.output_json}")

    # Get and call runner
    runner = get_runner(args.model_name)
    # Only passed when active: runners that do not implement it never receive it.
    extra_kwargs = ({"counterfactual": True, "cf_output_dir": args.cf_dir}
                    if args.counterfactual else {})
    results = runner(
        args.model_name,
        input_data,
        args.vis_path,
        max_new_tokens=args.max_tokens,
        **extra_kwargs,
    )

    # Aggregate and print
    final_metrics = aggregate(results)
    print("\n" + "=" * 60)
    print(f"RESULTS — {args.model_name}")
    print("=" * 60)
    for k, v in final_metrics.items():
        print(f"  {k:<26}: {v:.4f}")

    if args.output_json:
        import json
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(final_metrics, f, indent=4)
        print(f"\n[INFO] Saved metrics to {args.output_json}")


if __name__ == '__main__':
    main()
