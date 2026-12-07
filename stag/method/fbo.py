"""
FBO — Frequency-Band Occlusion.
===============================
Black-box component of STAG: the frequency range [0, sr/2] is partitioned into
B contiguous mel bands and the audio is re-evaluated with each band occluded
over the full recording. The resulting per-token probability drop gives the
spectral relevance profile that, combined (outer product) with the white-box
temporal CAM, yields the rank-1 2D spectro-temporal map of each generated token.

Pipeline (fixed, as published):
  occlusion per band  ->  Δprob profile  ->  outer(freq, time)
  ->  anisotropic Gaussian (time axis only)  ->  collapse over frequency
  ->  global normalisation across tokens
"""

import numpy as np
import librosa

# Fixed STAG configuration
FBO_BANDS = 10
ANISO_SIGMA_TIME = 6.0


def create_occluded_audio_global(audio_np, sr, f_low, f_high, n_fft=400, hop_length=160):
    """Mute a specific frequency band globally across the entire audio."""
    stft = librosa.stft(audio_np, n_fft=n_fft, hop_length=hop_length)
    fft_freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    f_mask = (fft_freqs >= f_low) & (fft_freqs <= f_high)
    stft_occluded = stft.copy()
    stft_occluded[f_mask, :] = 0.0
    audio_occluded = librosa.istft(stft_occluded, hop_length=hop_length)
    if len(audio_occluded) > len(audio_np):
        audio_occluded = audio_occluded[:len(audio_np)]
    elif len(audio_occluded) < len(audio_np):
        audio_occluded = np.pad(audio_occluded, (0, len(audio_np) - len(audio_occluded)))
    return audio_occluded


def anisotropic_gaussian_filter_2d(signal: np.ndarray, sigma_time: float = ANISO_SIGMA_TIME,
                                   sigma_freq: float = 0.0) -> np.ndarray:
    """
    Anisotropic 2D Gaussian filter: heavy blur along time (closes temporal
    gaps, keeping Recall high) and none along frequency, because FBO
    occlusions are inherently discrete and noise-free on that axis.
    """
    import scipy.ndimage as ndimage
    # sigma is (sigma_y, sigma_x): axis 0 = frequency, axis 1 = time
    return ndimage.gaussian_filter(signal, sigma=(sigma_freq, sigma_time))


def collapse_frequency_2d(signal: np.ndarray) -> np.ndarray:
    """
    Collapse a 2D frequency-time map to a 1D temporal profile, weighting each
    frequency band by its squared temporal energy so that consistently active
    bands contribute more than transient spikes.
    """
    band_energy = (signal ** 2).mean(axis=1)                       # (n_bands,)
    total = band_energy.sum()
    if total > 0:
        weights = band_energy / total
    else:
        weights = np.ones(signal.shape[0]) / signal.shape[0]
    return np.sum(weights[:, np.newaxis] * signal, axis=0)         # (n_time,)


def extract_fbo_2d_masks(
    audio_np, sr, gen_ids, gen_words, probs_baseline, raw_1d_temporal,
    evaluate_audio_fn, vis_dir=None,
):
    """
    Full FBO pass for one sample.

    Parameters
    ----------
    audio_np, sr        : original audio
    gen_ids             : generated token ids
    gen_words           : decoded generated tokens (used for debug plot labels)
    probs_baseline      : per-token probability on the clean audio
    raw_1d_temporal     : white-box temporal CAM per token (list of 1D arrays)
    evaluate_audio_fn   : callable(audio) -> per-token probabilities (teacher forced)
    vis_dir             : if set, saves the per-band occlusion debug plot

    Returns
    -------
    final_1d_masks, smooth_2d_maps, raw_2d_maps_for_vis, f_edges,
    white_box_maps, black_box_maps, product_maps
    (all maps are uint8 0-255, globally normalised across tokens)
    """
    import os

    f_edges = librosa.mel_frequencies(n_mels=FBO_BANDS + 1, fmin=0, fmax=sr // 2)
    occluded_probs = np.zeros((FBO_BANDS, len(gen_ids)))

    # Occlude each band and re-evaluate
    audio_occ_list = []
    for b in range(FBO_BANDS):
        audio_occ_list.append(
            create_occluded_audio_global(audio_np, sr, f_edges[b], f_edges[b + 1]))
    for b in range(FBO_BANDS):
        occluded_probs[b, :] = evaluate_audio_fn(audio_occ_list[b])

    # Raw rank-1 2D maps at native resolution (bands x time)
    raw_2d_maps_gen = []
    white_box_maps_gen = []
    black_box_maps_gen = []

    all_drops = [max(0.0, probs_baseline[i] - occluded_probs[b, i])
                 for i in range(len(gen_ids)) for b in range(FBO_BANDS)]
    max_d = max(all_drops) if all_drops else 0.0
    global_max_drop = max_d if max_d > 0.0 else 1.0

    for i in range(len(gen_ids)):
        t_map_raw = raw_1d_temporal[i]
        f_map_raw = np.maximum(probs_baseline[i] - occluded_probs[:, i], 0.0)

        t_pos = np.maximum(t_map_raw, 0)
        raw_2d_maps_gen.append(np.outer(f_map_raw, t_pos))

        # Component visualisations (globally normalised frequency profile)
        f_norm = f_map_raw / global_max_drop
        t_norm = t_pos / (t_pos.max() + 1e-8)
        white_box_maps_gen.append(
            (np.tile(t_norm, (FBO_BANDS, 1)) * 255).astype(np.uint8))
        black_box_maps_gen.append(
            (np.tile(f_norm[:, np.newaxis], (1, len(t_norm))) * 255).astype(np.uint8))

    global_max_p = max(m.max() for m in raw_2d_maps_gen) if raw_2d_maps_gen else 0.0
    product_maps_gen = [
        (np.clip(p / global_max_p if global_max_p > 0 else p, 0, 1) * 255).astype(np.uint8)
        for p in raw_2d_maps_gen]

    # Smoothing + collapse (per token), then global normalisation
    raw_1d_cleans = []
    m_smooths = []
    for i in range(len(gen_ids)):
        m_raw = raw_2d_maps_gen[i]
        if m_raw.max() == 0:
            raw_1d_cleans.append(np.zeros_like(raw_1d_temporal[0], dtype=np.float32))
            m_smooths.append(np.zeros((FBO_BANDS, len(raw_1d_temporal[0])), dtype=np.float32))
            continue
        m_smooth = anisotropic_gaussian_filter_2d(m_raw)
        m_smooths.append(m_smooth)
        raw_1d_cleans.append(collapse_frequency_2d(m_smooth))

    global_max_1d = max(m.max() for m in raw_1d_cleans) if raw_1d_cleans else 0.0
    global_max_smooth = max(m.max() for m in m_smooths) if m_smooths else 0.0
    global_max_raw = max(m.max() for m in raw_2d_maps_gen) if raw_2d_maps_gen else 0.0

    final_1d_masks = []
    smooth_2d_maps = []
    raw_2d_maps_for_vis = []
    for i in range(len(gen_ids)):
        norm_1d = raw_1d_cleans[i] / global_max_1d if global_max_1d > 0 else raw_1d_cleans[i]
        final_1d_masks.append((np.clip(norm_1d, 0, 1) * 255).astype(np.uint8))

        norm_ms = m_smooths[i] / global_max_smooth if global_max_smooth > 0 else m_smooths[i]
        smooth_2d_maps.append((np.clip(norm_ms, 0, 1) * 255).astype(np.uint8))

        norm_mr = raw_2d_maps_gen[i] / global_max_raw if global_max_raw > 0 else raw_2d_maps_gen[i]
        raw_2d_maps_for_vis.append((np.clip(norm_mr, 0, 1) * 255).astype(np.uint8))

    if vis_dir:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(FBO_BANDS + 1, 1,
                                     figsize=(15, 2.5 * (FBO_BANDS + 1)), sharex=True)
            gen_words_vis = [w.replace('\n', ' ')[:10] for w in gen_words]
            x_pos = np.arange(len(gen_ids))

            def plot_ax(ax, aud, title):
                S = librosa.feature.melspectrogram(y=aud, sr=sr, n_fft=400,
                                                   hop_length=160, n_mels=80, fmax=sr // 2)
                S_dB = librosa.power_to_db(S, ref=np.max)
                ax.imshow(S_dB, aspect='auto', origin='lower', cmap='magma',
                          extent=[-0.5, len(gen_ids) - 0.5, 0, 80])
                ax.set_title(title, color='white', backgroundcolor='black')
                ax.set_xticks(x_pos)
                ax.set_xticklabels(gen_words_vis, rotation=90, color='white')
                ax.set_yticks([])

            plot_ax(axes[0], audio_np, "Original Audio")
            axes[0].plot(x_pos, np.array(probs_baseline) * 80, color='lime', lw=2,
                         label="Token Prob")
            axes[0].legend(loc='upper left')
            for b in range(FBO_BANDS):
                plot_ax(axes[b + 1], audio_occ_list[b],
                        f"Band {b+1} Occluded ({f_edges[b]:.0f}-{f_edges[b+1]:.0f} Hz)")
                drop_pos = np.maximum(np.array(probs_baseline) - occluded_probs[b, :], 0)
                axes[b + 1].bar(x_pos, drop_pos * 80, color='cyan', alpha=0.7,
                                label="Prob Drop")
                axes[b + 1].legend(loc='upper left')
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, "occlusion_steps.jpg"),
                        facecolor='black', bbox_inches='tight')
            plt.close(fig)
        except Exception as e:
            print(f"[WARN] Failed to plot occlusion steps: {e}")

    return (final_1d_masks, smooth_2d_maps, raw_2d_maps_for_vis, f_edges,
            white_box_maps_gen, black_box_maps_gen, product_maps_gen)
