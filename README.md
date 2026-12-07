<div align="center">

# STAG: Spectro-Temporal Audio Grounding

**This repository is the official implementation of the paper** *"What Did the MLLM Hear? Token-Level Spectro-Temporal Grounding for Audio MLLM Explainability."*

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green.svg">
</p>
</div>

---
We introduce <b>STAG</b>,  a post-hoc framework for token-level
<b>S</b>pectro-<b>T</b>emporal <b>A</b>udio <b>G</b>rounding for audio-based MLLMs. STAG estimates the temporal support for each generated token and measures frequency-band relevance through controlled spectral occlusion, then combines the two signals into a spectro-temporal relevance map.

<div align="center">
  <img src="assets/Methodology.png" alt="STAG architecture" width="90%">
  <br>
</div>



## Installation

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

NLTK resources (`wordnet`, `omw-1.4`, `punkt`, POS tagger) and the `all-MiniLM-L6-v2`
sentence-transformer are downloaded automatically on first use.

Supported models (see [`stag/runners/__init__.py`](stag/runners/__init__.py)):

- `Qwen/Qwen2.5-Omni-3B`
- `Qwen/Qwen2.5-Omni-7B`

## Quick start - single clip

```bash
# python demo.py <audio_path> [prompt] [save_dir] [--model ...]
python demo.py examples/test.wav "Write a one-sentence caption for this sound:" vis_demo \
    --model Qwen/Qwen2.5-Omni-3B
```

For every generated word this saves the final spectro-temporal heatmap over the spectrogram, with the
caption panel below (current word highlighted, future words greyed). When a ground-truth event file is
available — either passed with `--annotations <file.json>` or found as a sidecar next to the audio
(`examples/test.json` for `examples/test.wav`) — the temporal annotation header is drawn on top. Use `--no-text-panel`
to save only the heatmap, without the temporal annotation header and the caption panel.

### Interactive demo

```bash
python app.py     # opens http://127.0.0.1:7860
```

A local [Gradio](https://www.gradio.app/) UI: upload a clip (or pick the example), read the generated
caption, and browse the words with a dropdown or navigation arrows to see the spectro-temporal region
that supported each one. Runs on a GPU.

## Evaluation

```bash
# python eval.py <model_name> <dataset_path> [vis_path] [options]

# quantitative only
python eval.py Qwen/Qwen2.5-Omni-3B data/AudioTime-test/test500_ordering \
    --semantic-match --output-json results/stag_audiotime.json

# with per-word heatmaps (one folder per sample under vis_out/)
python eval.py Qwen/Qwen2.5-Omni-3B data/AudioTime-test/test500_ordering vis_out \
    --semantic-match --max-samples 5
```

## Counterfactual faithfulness analysis
```bash
# quantitative (100 samples): cf_results.json / cf_summary.txt per sample
python eval.py Qwen/Qwen2.5-Omni-3B data/AudioTime-test/test500_ordering \
    --semantic-match --counterfactual --cf-dir cf_audiotime --max-samples 100

# qualitative: pass a vis_path to also save masked audio + spectrograms
python eval.py Qwen/Qwen2.5-Omni-3B data/AudioTime-test/test500_ordering vis_cf \
    --semantic-match --counterfactual --max-samples 5

# final table across datasets (+ optional per-event CSV)
python -m stag.evaluation.aggregate_counterfactual cf_audiotime cf_audioset cf_tacos cf_audiogrounding \
    --csv cf_events.csv
```

## Adding a custom model

Create `stag/runners/<family>.py` with `run()` / `run_demo()` entry points and register it in
[`stag/runners/__init__.py`](stag/runners/__init__.py)`:MODEL_REGISTRY`. The runner must:

1. **Generate with logits.** Run `model.generate(..., output_hidden_states=True,
   return_dict_in_generate=True)` and project the last hidden state of every generation step through
   the LM head:

   ```python
   logits = [lm_head(feats[-1]) for feats in outputs.hidden_states]
   ```

2. **Describe the token layout.** Build `special_ids`, the anchors that locate the audio block, the
   prompt and the answer inside `input_ids` (format `[start_anchor, end_anchor]`; selected tokens are
   `[start + 1 : end]`; anchors can be single ids or id lists):

   ```python
   special_ids = {
       "audio_id":  [AUDIO_BOS_ID, AUDIO_EOS_ID],
       "prompt_id": [AUDIO_EOS_ID, [IM_END, NL, IM_START, ASST]],
       "answer_id": [[IM_START, ASST, NL], -1],
   }
   audio_shape = (num_audio_tokens,)   # audio tokens in the hidden states
   ```

3. **White-box pass.** Call `temporal_cam()` (from [`stag`](stag/__init__.py), defined in
   [`stag/method/temporal_cam.py`](stag/method/temporal_cam.py)) for every generated token with
   `return_vis_data=True` and collect `vis_data["audio_scores"]` as the raw temporal CAMs.

4. **Fusion + black-box FBO pass.** Provide a teacher-forced `evaluate_audio_fn(audio) → per-token
   probabilities` (same generated sequence, occluded audio as input) and call `stag()` (from
   [`stag`](stag/__init__.py), defined in [`stag/method/framework.py`](stag/method/framework.py)) with
   the collected temporal CAMs; it runs Frequency-Band Occlusion
   ([`stag/method/fbo.py`](stag/method/fbo.py)) and fuses both branches into the final maps.

5. **Metrics.** Feed the resulting 1D masks and 2D maps to `metrics.evaluate_audio()`.

[`stag/runners/qwen25_omni.py`](stag/runners/qwen25_omni.py) is the reference implementation of all five steps,
including the optional visualisation pass and the counterfactual hook. Model-specific constants to
verify: the **audio token rate** (`_AUDIO_TOKENS_PER_SEC`, e.g. 25 tok/s for Whisper-based encoders
with 2× pooling) and the corresponding spectrogram `frames_per_token` (4 at 25 tok/s with hop 160).


## License

This project is licensed under the terms of the **MIT License**.
