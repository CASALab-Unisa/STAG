"""
Counterfactual faithfulness analysis for STAG 2D maps.
=======================================================
For every event detected in the generated caption:
  1. the smooth 2D maps of its tokens are fused (max-pool) and binarised
     with Otsu;
  2. the masked time-frequency bins are zeroed in the STFT of the original
     audio;
  3. the teacher-forced probability drop of the event tokens is measured
     (and of the OTHER events in the same caption → specificity);
  4. the caption is regenerated from the masked audio and the event is
     checked for disappearance.

Visualisations use the SAME pixel format as the STAG pipeline
(magma mel-spectrogram, 4200x2400, no text/title) so they are directly
comparable with the existing heatmaps.

This module only contains the model-agnostic utilities; forward and generate
are provided by the runner.
"""

import os
import json
import numpy as np

# Same STFT used by the FBO occlusions
_N_FFT = 400
_HOP = 160
# Same output size as visualize_audio_stag / visualize_audio_stag_2d
_OUT_W, _OUT_H = 4200, 2400
_N_MELS = 80


def otsu_mask(map_2d_uint8: np.ndarray) -> np.ndarray:
    """Binarise a (n_bands x T) uint8 map with Otsu. Returns bool."""
    import cv2
    m = map_2d_uint8.astype(np.uint8)
    if m.max() == 0:
        return np.zeros_like(m, dtype=bool)
    _, binary = cv2.threshold(m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary > 0


def _mask_to_stft(mask: np.ndarray, f_edges: np.ndarray, sr: int,
                  n_frames: int, frames_per_token: int) -> np.ndarray:
    """Upsample the (n_bands x T_token) mask to the STFT grid (n_bins x n_frames)."""
    import librosa
    n_bands, T = mask.shape
    fft_freqs = librosa.fft_frequencies(sr=sr, n_fft=_N_FFT)
    stft_mask = np.zeros((len(fft_freqs), n_frames), dtype=bool)

    time_cols = np.repeat(mask, frames_per_token, axis=1)  # (n_bands, T*fpt)
    n_cols = min(n_frames, time_cols.shape[1])

    for b in range(n_bands):
        f_lo, f_hi = float(f_edges[b]), float(f_edges[b + 1])
        bin_sel = (fft_freqs >= f_lo) & (fft_freqs <= f_hi)
        if not bin_sel.any():
            continue
        stft_mask[np.ix_(bin_sel, np.arange(n_cols))] |= time_cols[b, :n_cols]
    return stft_mask


def apply_mask_to_audio(audio_np: np.ndarray, sr: int, mask: np.ndarray,
                        f_edges: np.ndarray, frames_per_token: int = 4):
    """
    Zero the time-frequency bins indicated by the (n_bands x T_token) mask.
    Returns (masked_audio, fraction_of_energy_removed, stft_mask).
    """
    import librosa
    stft = librosa.stft(audio_np, n_fft=_N_FFT, hop_length=_HOP)
    stft_mask = _mask_to_stft(mask, f_edges, sr, stft.shape[1], frames_per_token)

    total_e = (np.abs(stft) ** 2).sum()
    removed_e = (np.abs(stft[stft_mask]) ** 2).sum()

    stft_out = stft.copy()
    stft_out[stft_mask] = 0.0
    audio_out = librosa.istft(stft_out, hop_length=_HOP, length=len(audio_np))
    return audio_out.astype(np.float32), float(removed_e / (total_e + 1e-12)), stft_mask


# ---------------------------------------------------------------------------
# Visualisations — same pixel format as the STAG pipeline
# ---------------------------------------------------------------------------

def _spec_bgr(audio_np: np.ndarray, sr: int) -> np.ndarray:
    """Magma mel-spectrogram in BGR, low freq at the bottom (identical to stag.py)."""
    import cv2
    import librosa
    S = librosa.feature.melspectrogram(y=audio_np, sr=sr, n_fft=_N_FFT,
                                       hop_length=_HOP, n_mels=_N_MELS, fmax=sr // 2)
    S_db = librosa.power_to_db(S, ref=np.max)
    S_norm = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-8)
    spec = cv2.applyColorMap((S_norm * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    return cv2.flip(spec, 0)


def _mask_to_mel(mask, f_edges, sr, n_frames, frames_per_token):
    """Project the token/band mask onto the mel grid (n_mels x frames)."""
    import librosa
    mel_freqs = librosa.mel_frequencies(n_mels=_N_MELS, fmin=0, fmax=sr // 2)
    out = np.zeros((_N_MELS, n_frames), dtype=bool)
    time_cols = np.repeat(mask, frames_per_token, axis=1)
    n_cols = min(n_frames, time_cols.shape[1])
    for b in range(mask.shape[0]):
        rows = (mel_freqs >= float(f_edges[b])) & (mel_freqs <= float(f_edges[b + 1]))
        if rows.any():
            out[np.ix_(rows, np.arange(n_cols))] |= time_cols[b, :n_cols]
    return out


def _stack_annotation_header(img: np.ndarray, gt_events, audio_duration) -> np.ndarray:
    """Stack the same GT temporal annotation header used by the other visualisations on top."""
    if gt_events and audio_duration and audio_duration > 0:
        try:
            from ..method.temporal_cam import draw_temporal_annotation_header
            header = draw_temporal_annotation_header(img.shape[1], gt_events, audio_duration)
            img = np.vstack((header, img))
        except Exception as e:
            print(f"[CF] temporal annotation header failed: {e}")
    return img


def save_spectrogram_jpg(path: str, audio_np: np.ndarray, sr: int,
                         gt_events=None, audio_duration=None):
    """Spectrogram in the standard format (4200x2400, no text) + GT temporal annotation on top."""
    import cv2
    img = cv2.resize(_spec_bgr(audio_np, sr), (_OUT_W, _OUT_H),
                     interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(path, _stack_annotation_header(img, gt_events, audio_duration))


def save_mask_overlay_jpg(path: str, audio_np: np.ndarray, sr: int,
                          mask: np.ndarray, f_edges: np.ndarray,
                          frames_per_token: int = 4,
                          color_bgr: tuple = (0, 255, 0),
                          gt_events=None, audio_duration=None):
    """
    Original spectrogram + Otsu mask in the standard format + GT temporal annotation on top.
    Blending identical to the GT style of stag.py (50% where mask=1).
    Default color lime green: clearly visible on the magma colormap.
    """
    import cv2
    spec = _spec_bgr(audio_np, sr)
    mel = _mask_to_mel(mask, f_edges, sr, spec.shape[1], frames_per_token)
    mel = np.flipud(mel)  # the spectrogram is flipped (low freq at the bottom)

    m = mel[..., None].astype(np.float32)
    color = np.empty_like(spec, dtype=np.float32)
    color[:] = color_bgr
    vis = (spec.astype(np.float32) * (1 - 0.5 * m) + color * (0.5 * m)).astype(np.uint8)
    vis = cv2.resize(vis, (_OUT_W, _OUT_H), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(path, _stack_annotation_header(vis, gt_events, audio_duration))


# ---------------------------------------------------------------------------
# Text / report
# ---------------------------------------------------------------------------

def event_still_mentioned(event_text: str, new_caption: str) -> bool:
    """Lemma-based check whether the event's content words still appear in the caption."""
    try:
        from .metrics import lemmatizer
        lem = lambda w: lemmatizer.lemmatize(lemmatizer.lemmatize(w.lower(), pos="v"), pos="n")
    except Exception:
        lem = lambda w: w.lower()
    import re
    cap_lemmas = {lem(w) for w in re.findall(r"[a-zA-Z]+", new_caption)}
    ev_lemmas = [lem(w) for w in re.findall(r"[a-zA-Z]+", event_text)]
    return any(l in cap_lemmas for l in ev_lemmas)


def write_summary(cf_dir, sample_info, event_results):
    """cf_results.json (raw data) + cf_summary.txt (human readable)."""
    with open(os.path.join(cf_dir, "cf_results.json"), "w", encoding="utf-8") as f:
        json.dump({"sample": sample_info, "events": event_results}, f, indent=2)

    lines = ["=" * 70, "COUNTERFACTUAL ANALYSIS", "=" * 70,
             f"audio      : {sample_info['audio_path']}",
             f"caption    : {sample_info['caption']}",
             f"GT captions: {sample_info.get('gt_captions')}",
             f"GT labels  : {sample_info.get('gt_labels')}",
             ""]
    for ev in event_results:
        lines += [
            "-" * 70,
            f"EVENT: \"{ev['text']}\"   (tokens {ev['token_ids']}, in GT: {ev['in_ground_truth']})",
            f"  mask area {ev['mask_area_frac']:.1%}   energy removed {ev['energy_removed']:.1%}",
            f"  mean P(event) : base {ev['p_base_mean']:.4f} → masked {ev['p_masked_mean']:.4f}"
            f"   (dlog-prob {ev['dlogp']:+.3f})",
            f"  caption after removal : {ev['caption_masked']}",
            f"      → event still mentioned: {ev['mentioned_after']}",
        ]
        if ev["other_events"]:
            lines.append("  Specificity (dlog-prob of the OTHER events under this mask):")
            for oe in ev["other_events"]:
                lines.append(f"    - \"{oe['text']}\": {oe['dlogp']:+.3f}")
    with open(os.path.join(cf_dir, "cf_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
