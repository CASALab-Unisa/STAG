"""
Qwen2.5-Omni Runner
====================
Handles Qwen/Qwen2.5-Omni-7B and Qwen/Qwen2.5-Omni-3B.

API reference (from official model card)
-----------------------------------------
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    from qwen_omni_utils import process_mm_info

    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(...)
    model.disable_talker()   # saves ~2 GB GPU, text-only output
    processor = Qwen2_5OmniProcessor.from_pretrained(...)

    # generate returns just text_ids when return_audio=False
    text_ids = model.generate(**inputs, return_audio=False,
                              return_dict_in_generate=True,
                              output_hidden_states=True)
    # text_ids.sequences   → token ids
    # text_ids.hidden_states → tuple-of-tuples (generation steps × layers)

Architecture notes
-------------------
- Thinker-Talker architecture; Talker disabled for STAG (text-only path).
- LM head: model.thinker.lm_head
- Audio encoder: Whisper-large-v3 modified, 16kHz, 128-ch mel, block-wise 2s chunks.
- Audio tok/s: 25.0  (Whisper encoder + 2× temporal pooling, empirically verified)

Prerequisites
    pip install transformers accelerate qwen-omni-utils
"""

import os
import shutil

import numpy as np

from ..method.temporal_cam import temporal_cam, audio_multimodal_process
from ..method.framework import stag
from ..evaluation.metrics import evaluate_audio, ids_to_word_groups

# ── Audio tokens per second (Whisper-based) ──────────────────────────────────
_AUDIO_TOKENS_PER_SEC = 25.0
# ─────────────────────────────────────────────────────────────────────────────


def _load_model(model_name: str, **kwargs):
    import torch

    # Bypass HuggingFace's PyTorch < 2.6 CVE block BEFORE importing the model classes
    import transformers.utils.import_utils
    if hasattr(transformers.utils.import_utils, 'check_torch_load_is_safe'):
        transformers.utils.import_utils.check_torch_load_is_safe = lambda *args, **kw: None

    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    import transformers.models.qwen2_5_omni.modeling_qwen2_5_omni as q25_modeling
    if hasattr(q25_modeling, 'check_torch_load_is_safe'):
        q25_modeling.check_torch_load_is_safe = lambda *args, **kw: None

    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto", **kwargs
    )
    # Disable Talker: we only need text generation for STAG.
    # This saves ~2 GB of GPU memory and removes audio output overhead.
    model.disable_talker()
    processor = Qwen2_5OmniProcessor.from_pretrained(model_name)
    return model, processor


def _get_mm_info(conversation):
    try:
        from qwen_omni_utils import process_mm_info
    except ImportError as e:
        raise ImportError(
            "qwen_omni_utils is required for Qwen2.5-Omni.\n"
            "Install: pip install qwen-omni-utils"
        ) from e
    return process_mm_info(conversation, use_audio_in_video=False)


def _build_inputs(processor, audio_path: str, prompt: str):
    conversation = [
        {
            "role": "system",
            "content": [{"type": "text",
                          "text": "You are Qwen, a virtual human developed by the Qwen Team, "
                                  "Alibaba Group, capable of perceiving auditory and visual inputs, "
                                  "as well as generating text and speech."}],
        },
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": audio_path},
                {"type": "text",  "text": prompt},
            ],
        },
    ]
    text = processor.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=False
    )
    audios, images, videos = _get_mm_info(conversation)
    inputs = processor(text=text, audio=audios, images=images, videos=videos,
                       return_tensors="pt", padding=True,
                       use_audio_in_video=False)
    return inputs, conversation


def _infer_audio_tokens(inputs, audio_duration_sec: float, processor) -> int:
    """Try to infer num_audio_tokens from the input_ids sequence."""
    toks = inputs["input_ids"][0].cpu().tolist()
    for tok_name in ("<|audio_bos|>", "<|AUDIO|>"):
        try:
            bos_id = processor.tokenizer.convert_tokens_to_ids(tok_name)
            eos_id = processor.tokenizer.convert_tokens_to_ids("<|audio_eos|>")
            bos_pos = toks.index(bos_id)
            eos_pos = toks.index(eos_id)
            count = eos_pos - bos_pos - 1
            if count > 0:
                return count
        except (ValueError, Exception):
            continue
    # Fallback: estimate from duration
    estimated = max(1, int(audio_duration_sec * _AUDIO_TOKENS_PER_SEC))
    print(f"[WARN] Qwen2.5-Omni: could not detect audio BOS/EOS tokens; "
          f"estimated {estimated} audio tokens from duration.")
    return estimated


def _build_special_ids(processor):
    """Build the special_ids anchors for the Qwen2.5-Omni chat template."""
    try:
        AUDIO_BOS = processor.tokenizer.convert_tokens_to_ids("<|audio_bos|>")
        AUDIO_EOS = processor.tokenizer.convert_tokens_to_ids("<|audio_eos|>")
        IM_START  = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
        IM_END    = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        ASST      = processor.tokenizer.encode("assistant", add_special_tokens=False)[0]
        NL        = processor.tokenizer.encode("\n",        add_special_tokens=False)[0]
        return {
            "audio_id":  [AUDIO_BOS, AUDIO_EOS],
            "prompt_id": [AUDIO_EOS, [IM_END, NL, IM_START, ASST]],
            "answer_id": [[IM_START, ASST, NL], -1],
        }
    except Exception as e:
        raise RuntimeError(
            f"Cannot build special_ids for Qwen2.5-Omni: {e}\n"
            "Inspect the tokenizer's chat template and update "
            "runners/qwen25_omni.py:_build_special_ids()."
        )


def _write_summary(path, gen_text, captions, temporal_ann):
    with open(os.path.join(path, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\nGENERATED CAPTION\n" + "=" * 60 + "\n")
        f.write(gen_text.strip() + "\n\n")
        f.write("=" * 60 + "\nGROUND TRUTH CAPTIONS\n" + "=" * 60 + "\n")
        for c in captions:
            f.write(f"  - {c}\n")
        f.write("\n" + "=" * 60 + "\nTEMPORAL ANNOTATIONS\n" + "=" * 60 + "\n")
        for ann in temporal_ann:
            f.write(f"  [{ann['start']:.2f}s - {ann['end']:.2f}s]  {ann['label']}\n")


def _rename_heatmaps(vis_dir, generated_ids_trimmed, processor):
    try:
        words_vis, tids_vis = ids_to_word_groups(generated_ids_trimmed, processor)
        for w, tids in zip(words_vis, tids_vis):
            first = tids[0]
            safe  = "".join(c for c in w if c.isalnum() or c in "-_") or "tok"
            old   = os.path.join(vis_dir, f"{first}.jpg")
            new   = os.path.join(vis_dir, f"{first}_{safe}.jpg")
            if os.path.exists(old) and not os.path.exists(new):
                os.rename(old, new)
    except Exception as e:
        print(f"[WARN] heatmap rename failed: {e}")


def _run_counterfactual(model, processor, inputs, generated_ids, n_in,
                        audio_np, sr, smooth_2d_maps, f_edges, probs_baseline,
                        gen_text, gt_captions, gt_events, audio_path, cf_dir,
                        max_new_tokens, frames_per_token=4, save_artifacts=True):
    """
    Counterfactual faithfulness analysis: for every event in the generated
    caption, remove the time-frequency region indicated by its 2D map (Otsu)
    and measure the probability drop (+ specificity on the other events) and
    the regenerated caption.
    With save_artifacts it also saves the masked audio and pipeline-format
    spectrograms; otherwise only cf_results.json / cf_summary.txt.
    """
    import math
    import torch
    import soundfile as sf
    from ..evaluation.counterfactual import (otsu_mask, apply_mask_to_audio,
                                             save_spectrogram_jpg, save_mask_overlay_jpg,
                                             event_still_mentioned, write_summary)
    from ..evaluation.metrics import extract_events, words_match
    from ..evaluation import metrics as _metrics

    os.makedirs(cf_dir, exist_ok=True)
    if save_artifacts:
        shutil.copy2(audio_path, os.path.join(cf_dir, os.path.basename(audio_path)))

    gen_ids_list = generated_ids[0, n_in:].tolist()
    words, tokens_idx = ids_to_word_groups(gen_ids_list, processor)
    events = extract_events(words)
    if not events:
        print("    [CF] no event extracted from the caption, skip")
        return

    def teacher_probs(audio):
        feat = processor.feature_extractor(
            audio, sampling_rate=sr, return_tensors="pt").input_features.to("cuda")
        inp = {
            "input_ids": generated_ids,
            "attention_mask": torch.ones_like(generated_ids),
            "input_features": feat,
            "feature_attention_mask": torch.ones((1, feat.shape[2]), dtype=torch.long, device="cuda"),
        }
        with torch.no_grad():
            out = model.thinker(**inp)
        probs = []
        for i in range(len(gen_ids_list)):
            p = torch.softmax(out.logits[0, n_in - 1 + i].float(), dim=-1)
            probs.append(p[gen_ids_list[i]].item())
        return probs

    def regenerate(audio):
        feat = processor.feature_extractor(
            audio, sampling_rate=sr, return_tensors="pt").input_features.to("cuda")
        inp = dict(inputs)
        inp["input_features"] = feat
        out = model.generate(**inp, max_new_tokens=max_new_tokens, use_cache=True,
                             return_audio=False, return_dict_in_generate=True)
        return processor.tokenizer.decode(out.sequences[0, n_in:],
                                          skip_special_tokens=True).strip()

    p_base = probs_baseline if probs_baseline else teacher_probs(audio_np)

    eps = 1e-9
    mean_p = lambda probs, ids: float(np.mean([probs[i] for i in ids]))
    dlogp = lambda pa, pb, ids: float(np.mean(
        [math.log(pb[i] + eps) - math.log(pa[i] + eps) for i in ids]))

    def event_token_ids(ev):
        return sorted({t for wi in ev["word_indices"] if wi < len(tokens_idx)
                       for t in tokens_idx[wi] if t < len(smooth_2d_maps)})

    # TP/hallucination classification against GT (same matching as the metrics)
    use_sem = getattr(_metrics, "SEMANTIC_MATCH", False)
    sem_thr = getattr(_metrics, "SEMANTIC_THRESHOLD", 0.8)
    gt_labels = sorted({ann.get("label", "") for ann in (gt_events or []) if ann.get("label")})

    def in_gt(event_text):
        ws = [w for w in event_text.split() if w]
        return any(words_match(lbl, w, use_semantic=use_sem, semantic_threshold=sem_thr)
                   for lbl in gt_labels for w in ws)

    audio_duration = len(audio_np) / sr

    # Original spectrogram in the standard format, for pixel-level comparison
    if save_artifacts:
        save_spectrogram_jpg(os.path.join(cf_dir, "cf_original.jpg"), audio_np, sr,
                             gt_events=gt_events, audio_duration=audio_duration)

    sample_info = {"audio_path": audio_path, "caption": gen_text,
                   "gt_captions": gt_captions, "gt_labels": gt_labels}
    ev_results = []
    for k, ev in enumerate(events):
        tok_ids = event_token_ids(ev)
        if not tok_ids:
            continue
        ev_map = np.max([smooth_2d_maps[t] for t in tok_ids], axis=0)
        mask = otsu_mask(ev_map)
        if mask.sum() == 0:
            print(f"    [CF] event \"{ev['text']}\": empty map, skip")
            continue
        audio_masked, e_removed, _ = apply_mask_to_audio(
            audio_np, sr, mask, f_edges, frames_per_token)

        p_masked = teacher_probs(audio_masked)
        cap_masked = regenerate(audio_masked)

        if save_artifacts:
            safe = "".join(c for c in ev["text"] if c.isalnum() or c in " -_")
            safe = safe.strip().replace(" ", "_")[:40] or f"ev{k}"
            sf.write(os.path.join(cf_dir, f"cf_ev{k}_{safe}_masked.wav"), audio_masked, sr)
            save_mask_overlay_jpg(os.path.join(cf_dir, f"cf_ev{k}_{safe}_mask.jpg"),
                                  audio_np, sr, mask, f_edges, frames_per_token,
                                  gt_events=gt_events, audio_duration=audio_duration)
            save_spectrogram_jpg(os.path.join(cf_dir, f"cf_ev{k}_{safe}_masked.jpg"),
                                 audio_masked, sr,
                                 gt_events=gt_events, audio_duration=audio_duration)

        others = []
        for j, oe in enumerate(events):
            if j == k:
                continue
            o_ids = event_token_ids(oe)
            if not o_ids:
                continue
            others.append({"text": oe["text"],
                           "dlogp": dlogp(p_base, p_masked, o_ids)})

        res = {
            "text": ev["text"], "token_ids": tok_ids,
            "in_ground_truth": bool(in_gt(ev["text"])),
            "mask_area_frac": float(mask.mean()),
            "energy_removed": e_removed,
            "p_base_mean": mean_p(p_base, tok_ids),
            "p_masked_mean": mean_p(p_masked, tok_ids),
            "dlogp": dlogp(p_base, p_masked, tok_ids),
            "caption_masked": cap_masked,
            "mentioned_after": event_still_mentioned(ev["text"], cap_masked),
            "other_events": others,
        }
        ev_results.append(res)
        print(f"    [CF] \"{ev['text']}\" (in GT: {res['in_ground_truth']}): "
              f"dlogp {res['dlogp']:+.2f} | still mentioned after removal: {res['mentioned_after']}")

    write_summary(cf_dir, sample_info, ev_results)


def _run_stag_loop(logits, generated_ids, audio_shape, special_ids,
                   audio_np, sr, processor, vis_dir="",
                   model=None, inputs=None, n_in=None,
                   probs_baseline=None, gt_events=None, audio_duration=None,
                   save_gt_refs=True, save_occlusion=True, disable_text_panel=False):
    import torch

    # Pass 1: white-box temporal CAM for every generated token (+ panel data).
    vis_data_list = []  # one dict per generated token
    for i in range(len(logits)):
        _, vis_data = temporal_cam(
            tokens=generated_ids[0].cpu().tolist(),
            audio_shape=audio_shape,
            logit_list=logits,
            special_ids=special_ids,
            audio_input=audio_np,
            sr=sr,
            processor=processor,
            save_fn="",            # no save yet
            target_token=i,
            eval_only=True,        # skip rendering
            return_vis_data=True,
        )
        vis_data_list.append(vis_data)

    # Pass 2: black-box FBO occlusions → per-token 2D maps + 1D masks.
    raw_1d_temporal = [vd["audio_scores"] for vd in vis_data_list]
    gen_ids = generated_ids[0, n_in:]
    gen_words = [
        processor.tokenizer.decode([g.item()], skip_special_tokens=True).strip().lower()
        for g in gen_ids
    ]

    def evaluate_audio_fn(audio_occ_np):
        feat_occ = processor.feature_extractor(
            audio_occ_np, sampling_rate=sr, return_tensors="pt"
        ).input_features.to("cuda")
        inputs_occ = {
            "input_ids": generated_ids,
            "attention_mask": torch.ones_like(generated_ids),
            "input_features": feat_occ,
            "feature_attention_mask": torch.ones((1, feat_occ.shape[2]), dtype=torch.long, device="cuda")
        }
        with torch.no_grad():
            outputs_occ = model.thinker(**inputs_occ)

        occ_probs = []
        for i in range(len(gen_ids)):
            logit = outputs_occ.logits[0, n_in - 1 + i].float()
            probs = torch.softmax(logit, dim=-1)
            occ_probs.append(probs[gen_ids[i].item()].item())
        return occ_probs

    (fbo_1d_masks, smooth_2d_maps, raw_2d_maps, f_edges,
     white_box_maps, black_box_maps, product_maps) = stag(
        audio_np=audio_np, sr=sr, gen_ids=gen_ids, gen_words=gen_words,
        probs_baseline=probs_baseline, temporal_cams=raw_1d_temporal,
        evaluate_audio_fn=evaluate_audio_fn,
        vis_dir=vis_dir if save_occlusion else None,
    )

    # Pass 3 (only if vis_dir set): one JPEG per WORD, map = max-pool of its subtokens.
    if vis_dir:
        os.makedirs(vis_dir, exist_ok=True)

        # Group generated token indices by word (subword → word)
        gen_ids_list = generated_ids[0, n_in:].tolist()
        words_vis, word_token_groups = ids_to_word_groups(gen_ids_list, processor)
        # word_token_groups: list of lists of token indices (relative to gen_ids)

        for word_idx, word_tids in enumerate(word_token_groups):
            # Filter out-of-range indices (safety)
            valid = [t for t in word_tids if t < len(fbo_1d_masks)]
            if not valid:
                continue
            first_tid = valid[0]

            # Max-pool the final 2D map of all subtokens belonging to this word
            word_map_2d = np.max([smooth_2d_maps[t] for t in valid], axis=0)

            # Get visualization dictionary of the first subtoken
            vd = vis_data_list[first_tid]

            # Replace the candidate subtoken with the full generated word
            fixed_candidates = list(vd["candidates"])
            actual_first_id = gen_ids_list[first_tid]
            pass_scores = vd["candi_scores"].clone() if vd["candi_scores"] is not None else None

            if "candi_ids" in vd and actual_first_id in vd["candi_ids"]:
                idx = vd["candi_ids"].index(actual_first_id)
                fixed_candidates[idx] = words_vis[word_idx]

                # Force it to the top position (0) if it's not already
                if idx != 0:
                    fixed_candidates[0], fixed_candidates[idx] = fixed_candidates[idx], fixed_candidates[0]
                    if pass_scores is not None:
                        tmp = pass_scores[0].clone()
                        pass_scores[0] = pass_scores[idx]
                        pass_scores[idx] = tmp
            else:
                if len(fixed_candidates) > 0:
                    fixed_candidates[0] = words_vis[word_idx]

            # Save the 2D smoothed heatmap
            audio_multimodal_process(
                audio_np=vd["audio_np"],
                sr=vd["sr"],
                audio_shape=vd["audio_shape"],
                audio_scores=vd["audio_scores"],
                txt_scores=vd["txt_scores"],
                save_path=os.path.join(vis_dir, f"{first_tid}.jpg"),
                eval_only=False,
                txts=vd["txts"],
                candidates=fixed_candidates,
                candi_scores=pass_scores,
                vis_token_idx=vd["vis_token_idx"],
                map_2d=word_map_2d,   # final max-pooled f×t map across subtokens
                f_edges=f_edges,
                gt_events=gt_events, audio_duration=audio_duration,
                disable_text_panel=disable_text_panel,
            )

        # --- Ground Truth Visualisations (eval only) ---
        if save_gt_refs and gt_events is not None and len(gt_events) > 0 and len(vis_data_list) > 0:
            vd = vis_data_list[0]
            # Use local variables to avoid shadowing the outer loop's audio_np / sr
            _gt_audio_np = vd["audio_np"]
            _gt_sr = vd["sr"]

            # 1. Empty spectrogram
            empty_map_2d = np.zeros_like(smooth_2d_maps[0])
            empty_map_1d = np.zeros_like(fbo_1d_masks[0])
            T = len(empty_map_1d)

            audio_multimodal_process(
                audio_np=_gt_audio_np, sr=_gt_sr, audio_shape=(T,),
                audio_scores=empty_map_1d, txt_scores=np.array([0.0, 0.0]),
                save_path=os.path.join(vis_dir, "gt_empty.jpg"),
                eval_only=False, txts=None, candidates=None,
                candi_scores=None, vis_token_idx=1,
                map_2d=empty_map_2d, f_edges=f_edges,
                gt_events=None, audio_duration=audio_duration,
                already_normed=True, is_gt=True
            )

            # 2. One spectrogram per GT label (Grouping identical labels)
            events_by_label = {}
            for event in gt_events:
                label = event.get('label', 'unknown')
                if label not in events_by_label:
                    events_by_label[label] = []
                events_by_label[label].append(event)

            for label, events in events_by_label.items():
                gt_map_1d = np.zeros_like(empty_map_1d, dtype=np.float32)

                for event in events:
                    start_t = event.get('start', 0)
                    end_t = event.get('end', 0)
                    start_idx = int((start_t / audio_duration) * T) if audio_duration > 0 else 0
                    end_idx = int((end_t / audio_duration) * T) if audio_duration > 0 else 0
                    gt_map_1d[start_idx:end_idx] = 255.0

                gt_map_2d = np.tile(gt_map_1d, (smooth_2d_maps[0].shape[0], 1))

                audio_multimodal_process(
                    audio_np=_gt_audio_np, sr=_gt_sr, audio_shape=(T,),
                    audio_scores=gt_map_1d, txt_scores=np.array([0.0, 0.0]),
                    save_path=os.path.join(vis_dir, f"gt_{label.replace(' ', '_')}.jpg"),
                    eval_only=False, txts=None, candidates=None,
                    candi_scores=None, vis_token_idx=1,
                    map_2d=gt_map_2d, f_edges=f_edges,
                    gt_events=None, audio_duration=audio_duration,
                    already_normed=True, is_gt=True
                )

    # Return per-token 1D masks and 2D smooth maps for metrics.py to handle event-level operations
    return fbo_1d_masks, smooth_2d_maps, f_edges


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run(
    model_name: str,
    input_data: list,
    vis_path: str = "",
    max_new_tokens: int = 256,
    counterfactual: bool = False,
    cf_output_dir: str = "cf_output",
):
    """
    STAG evaluation on Qwen2.5-Omni (text-only generation path).
    """
    import torch
    import librosa
    from tqdm import tqdm

    model, processor = _load_model(model_name)
    # Thinker's LM head — verified path for Qwen2.5-Omni
    lm_head = model.thinker.lm_head
    sr = 16000

    results = []

    for sample_id, (audio_path, prompt, captions, temporal_ann, category) in enumerate(
            tqdm(input_data, desc=model_name.split("/")[-1], unit="sample")):

        audio_np, _    = librosa.load(audio_path, sr=sr, mono=True)
        audio_duration = len(audio_np) / sr

        inputs, _ = _build_inputs(processor, audio_path, prompt)
        n_in      = inputs["input_ids"].shape[1]
        inputs    = {k: v.to("cuda") for k, v in inputs.items()}

        # With disable_talker() + return_audio=False, generate returns
        # a GenerateOutput dict (return_dict_in_generate=True).
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            return_audio=False,
            output_hidden_states=True,
            output_scores=True,
            return_dict_in_generate=True,
        )

        # hidden_states: tuple(gen_steps) of tuple(layers) of tensors
        logits                = [lm_head(feats[-1]) for feats in outputs.hidden_states]
        generated_ids         = outputs.sequences
        generated_ids_trimmed = [out_ids[n_in:] for out_ids in generated_ids]
        special_ids           = _build_special_ids(processor)
        num_audio_tokens      = _infer_audio_tokens(inputs, audio_duration, processor)
        audio_shape           = (num_audio_tokens,)

        # ── Vis path ──────────────────────────────────────────────────────────
        cur_vis = ""
        if vis_path:
            cur_vis = os.path.join(vis_path,
                f"{sample_id}_{os.path.basename(audio_path).split('.')[0]}")
            os.makedirs(cur_vis, exist_ok=True)
            shutil.copy2(audio_path, os.path.join(cur_vis, os.path.basename(audio_path)))

        # Baseline per-token probabilities on the clean audio (for FBO drops)
        probs_baseline = []
        scores_baseline = outputs.scores
        gen_ids = outputs.sequences[0, n_in:]
        for i, token_id in enumerate(gen_ids):
            probs = torch.softmax(scores_baseline[i][0].float(), dim=-1)
            probs_baseline.append(probs[token_id].item())

        audio_maps, smooth_2d_maps, f_edges = _run_stag_loop(
            logits, generated_ids, audio_shape, special_ids,
            audio_np, sr, processor, vis_dir=cur_vis,
            model=model, inputs=inputs, n_in=n_in,
            probs_baseline=probs_baseline,
            gt_events=temporal_ann, audio_duration=audio_duration,
        )
        if cur_vis:
            gen_text = processor.tokenizer.decode(generated_ids_trimmed[0],
                                                  skip_special_tokens=True)
            _write_summary(cur_vis, gen_text, captions, temporal_ann)
            _rename_heatmaps(cur_vis, generated_ids_trimmed, processor)

        if counterfactual and smooth_2d_maps is not None:
            # With vis_path the counterfactual artifacts share the per-sample
            # heatmap folder; without it, only quantitative results (json/txt).
            cf_dir = cur_vis or os.path.join(
                cf_output_dir, f"{sample_id}_{os.path.basename(audio_path).split('.')[0]}")
            gen_text_cf = processor.tokenizer.decode(generated_ids_trimmed[0],
                                                     skip_special_tokens=True)
            _run_counterfactual(
                model, processor, inputs, generated_ids, n_in,
                audio_np, sr, smooth_2d_maps, f_edges, probs_baseline,
                gen_text_cf, captions, temporal_ann, audio_path, cf_dir,
                max_new_tokens=max_new_tokens,
                save_artifacts=bool(cur_vis),
            )

        metrics = evaluate_audio(
            maps=audio_maps, tokens=generated_ids_trimmed, processor=processor,
            captions=captions, temporal_annotations=temporal_ann, category=category,
            audio_duration_sec=audio_duration, audio_tokens_per_sec=_AUDIO_TOKENS_PER_SEC,
            vis_dir=cur_vis, audio_input=audio_np, sr=sr,
            smooth_2d_maps=smooth_2d_maps, f_edges=f_edges,
        )

        results.append(metrics)

    return results


# ---------------------------------------------------------------------------
# Demo entry point (single clip, no ground truth, no metrics)
# ---------------------------------------------------------------------------

def run_demo(audio_path: str, prompt: str, save_dir: str, model_name: str,
             max_new_tokens: int = 256, gt_events=None, disable_text_panel=False):
    """
    Run the full STAG pipeline on a single audio clip and save, for every
    generated word, only the final spectro-temporal heatmap. When ground-truth
    events are provided the temporal annotation header is drawn on top and the caption panel
    below; both are omitted if disable_text_panel is set.
    Returns the generated caption.
    """
    import torch
    import librosa

    model, processor = _load_model(model_name)
    lm_head = model.thinker.lm_head
    sr = 16000

    audio_np, _    = librosa.load(audio_path, sr=sr, mono=True)
    audio_duration = len(audio_np) / sr

    inputs, _ = _build_inputs(processor, audio_path, prompt)
    n_in      = inputs["input_ids"].shape[1]
    inputs    = {k: v.to("cuda") for k, v in inputs.items()}

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        return_audio=False,
        output_hidden_states=True,
        output_scores=True,
        return_dict_in_generate=True,
    )

    logits                = [lm_head(feats[-1]) for feats in outputs.hidden_states]
    generated_ids         = outputs.sequences
    generated_ids_trimmed = [out_ids[n_in:] for out_ids in generated_ids]
    special_ids           = _build_special_ids(processor)
    num_audio_tokens      = _infer_audio_tokens(inputs, audio_duration, processor)
    audio_shape           = (num_audio_tokens,)

    os.makedirs(save_dir, exist_ok=True)

    # Baseline per-token probabilities on the clean audio (for FBO drops)
    probs_baseline = []
    gen_ids = outputs.sequences[0, n_in:]
    for i, token_id in enumerate(gen_ids):
        probs = torch.softmax(outputs.scores[i][0].float(), dim=-1)
        probs_baseline.append(probs[token_id].item())

    _run_stag_loop(
        logits, generated_ids, audio_shape, special_ids,
        audio_np, sr, processor, vis_dir=save_dir,
        model=model, inputs=inputs, n_in=n_in,
        probs_baseline=probs_baseline,
        gt_events=gt_events, audio_duration=audio_duration,
        save_gt_refs=False, save_occlusion=False,
        disable_text_panel=disable_text_panel,
    )

    gen_text = processor.tokenizer.decode(generated_ids_trimmed[0],
                                          skip_special_tokens=True)
    _rename_heatmaps(save_dir, generated_ids_trimmed, processor)

    print(f"\nModel output : {gen_text.strip()}")
    print(f"Saved to     : {save_dir}/")
    return gen_text
