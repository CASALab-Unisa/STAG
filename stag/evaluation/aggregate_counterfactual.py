"""
Counterfactual results aggregation.
====================================
Recursively loads every cf_results.json produced by --counterfactual runs
and computes the final per-dataset metrics:

  - N evaluated events (and per-sample)
  - Mean / median dlog-prob of the removed event (+ 95% bootstrap CI)
  - Confidence Drop Rate : % events whose probability at least halved (dlogp < -ln 2)
  - Disappearance Rate   : % events no longer mentioned in the regenerated caption
  - Specificity          : mean dlog-prob of the OTHER events under the same mask
  - Breakdown of in-GT (TP-like) vs not-in-GT (hallucination-like) events

Usage:
    python STAG/aggregate_counterfactual.py cf_audiotime cf_audioset cf_tacos cf_audiogrounding \
        --csv cf_events.csv
Each argument is a directory (its name is used as the dataset label).
"""

import os
import json
import glob
import math
import argparse
import numpy as np


def load_events(root):
    events = []
    for f in glob.glob(os.path.join(root, "**", "cf_results.json"), recursive=True):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception as e:
            print(f"[WARN] {f}: {e}")
            continue
        for ev in d.get("events", []):
            ev = dict(ev)
            ev["_sample"] = os.path.dirname(f)
            ev["_caption"] = d.get("sample", {}).get("caption", "")
            events.append(ev)
    return events


def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0):
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return (float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2)))


def summarize(events, label):
    if not events:
        print(f"\n=== {label}: no events ===")
        return None
    d = np.array([e["dlogp"] for e in events])
    others = [oe["dlogp"] for e in events for oe in e.get("other_events", [])]
    ln2 = math.log(2)

    lo, hi = bootstrap_ci(d)
    row = {
        "dataset": label,
        "n_samples": len({e["_sample"] for e in events}),
        "n_events": len(events),
        "dlogp_mean": float(d.mean()),
        "dlogp_ci95": (lo, hi),
        "dlogp_median": float(np.median(d)),
        "conf_drop_rate": float((d < -ln2).mean()),          # probability at least halved
        "disappearance_rate": float(np.mean([not e["mentioned_after"] for e in events])),
        "specificity_dlogp_mean": float(np.mean(others)) if others else float("nan"),
        "n_other_pairs": len(others),
        "mean_mask_area": float(np.mean([e["mask_area_frac"] for e in events])),
        "mean_energy_removed": float(np.mean([e["energy_removed"] for e in events])),
    }
    for tag, sel in [("in_gt", [e for e in events if e.get("in_ground_truth")]),
                     ("not_in_gt", [e for e in events if not e.get("in_ground_truth")])]:
        if sel:
            ds = np.array([e["dlogp"] for e in sel])
            row[f"{tag}_n"] = len(sel)
            row[f"{tag}_dlogp_mean"] = float(ds.mean())
            row[f"{tag}_disappearance"] = float(np.mean([not e["mentioned_after"] for e in sel]))
    return row


def print_table(rows):
    print("\n" + "=" * 118)
    print(f"{'dataset':<18}{'N ev.':>7}{'dlogp (CI95%)':>26}{'median':>9}"
          f"{'P halved':>13}{'gone':>9}{'spec. dlogp':>13}{'area':>7}{'energy':>9}")
    print("-" * 118)
    for r in rows:
        if r is None:
            continue
        lo, hi = r["dlogp_ci95"]
        print(f"{r['dataset']:<18}{r['n_events']:>7}"
              f"{r['dlogp_mean']:>+11.3f} [{lo:+.3f},{hi:+.3f}]"
              f"{r['dlogp_median']:>+9.3f}"
              f"{r['conf_drop_rate']:>12.1%}"
              f"{r['disappearance_rate']:>9.1%}"
              f"{r['specificity_dlogp_mean']:>+13.3f}"
              f"{r['mean_mask_area']:>7.1%}"
              f"{r['mean_energy_removed']:>9.1%}")
    print("=" * 118)
    print("Legend: dlogp = mean log-prob drop of the removed event tokens "
          "(negative = confidence collapsed).")
    print("P halved = % events with dlogp < -ln2. gone = % events no longer "
          "mentioned in the regenerated caption.")
    print("spec. dlogp = drop on the OTHER events under the same mask "
          "(expected ~0: the removal is selective).")

    print("\nBreakdown in-GT (TP-like) vs not-in-GT (hallucination-like):")
    for r in rows:
        if r is None:
            continue
        parts = []
        for tag, name in [("in_gt", "in GT"), ("not_in_gt", "not in GT")]:
            if f"{tag}_n" in r:
                parts.append(f"{name}: n={r[f'{tag}_n']}, dlogp {r[f'{tag}_dlogp_mean']:+.3f}, "
                             f"gone {r[f'{tag}_disappearance']:.1%}")
        print(f"  {r['dataset']:<18} " + "  |  ".join(parts))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="Counterfactual result directories (one per dataset)")
    ap.add_argument("--csv", default="", help="Save all events to a CSV file")
    args = ap.parse_args()

    rows, all_events = [], []
    for root in args.dirs:
        label = os.path.basename(os.path.normpath(root))
        evs = load_events(root)
        for e in evs:
            e["_dataset"] = label
        all_events.extend(evs)
        rows.append(summarize(evs, label))

    if len(args.dirs) > 1:
        rows.append(summarize(all_events, "TOTAL"))
    print_table(rows)

    if args.csv:
        import csv
        cols = ["_dataset", "_sample", "text", "in_ground_truth", "dlogp",
                "p_base_mean", "p_masked_mean", "mentioned_after",
                "mask_area_frac", "energy_removed", "caption_masked", "_caption"]
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for e in all_events:
                w.writerow(e)
        print(f"\n[INFO] CSV saved: {args.csv} ({len(all_events)} events)")


if __name__ == "__main__":
    main()
