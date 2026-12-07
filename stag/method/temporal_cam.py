"""
Temporal CAM — white-box temporal branch of STAG.
=================================================
Support module for the STAG framework (see stag.py). Computes a logit-based
temporal Class Activation Map over the audio tokens of an Audio-Language Model,
for every generated token, and provides the shared heatmap-rendering utilities.
The resulting per-token temporal profile is combined (outer product) with the
black-box Frequency-Band Occlusion profile (fbo.py) to yield the final 2D
spectro-temporal map — the fusion itself is orchestrated in stag.py.

Conventions:
  - audio_shape = (T,): number of audio tokens in the hidden states
  - all activation maps are uint8 in [0, 255], globally normalised per sample
  - visualisations are heatmaps over the mel-spectrogram (fixed 4200x2400)
"""

import os
import torch
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Token ID → Index helper
# ---------------------------------------------------------------------------

def id2idx(inp_id: list, target_id, return_last: bool = False) -> int:
    """
    Find the index of target_id (int or list) inside inp_id.
    """
    if isinstance(target_id, list):
        n = len(target_id)
        indexes = [i for i in range(len(inp_id) - n + 1) if inp_id[i:i + n] == target_id]
        if indexes:
            idx = indexes[-1]
            if return_last:
                idx += len(target_id) - 1
        else:
            idx = -1
    else:
        try:
            idx = inp_id.index(target_id)
        except ValueError:
            idx = -1
    return idx


# ---------------------------------------------------------------------------
# Audio Visualization  (heatmap over mel-spectrogram)
# ---------------------------------------------------------------------------

def visualize_audio_stag(
    audio_np: np.ndarray,
    sr: int,
    audio_scores: np.ndarray,
    n_mels: int = 80,
    audio_duration_sec: float = None,
    tokens_per_sec: float = 25.0,
    whisper_hop: int = 160,
    whisper_frames_per_token: int = 4,
    is_gt: bool = False,
):
    """
    Overlay a 1D per-token activation map as a heatmap on a mel-spectrogram.
    """
    try:
        import librosa
    except ImportError:
        raise ImportError("Please install librosa: pip install librosa")

    # --- Crop scores to real audio only (discard silence-padded tokens) ---
    if audio_duration_sec is not None:
        real_tokens = max(1, int(round(audio_duration_sec * tokens_per_sec)))
        audio_scores_real = audio_scores[:real_tokens]
    else:
        real_tokens = len(audio_scores)
        audio_scores_real = audio_scores

    # --- Mel-spectrogram at Whisper-native resolution (hop=160 = 10ms/frame) ---
    # Each audio token maps to exactly `whisper_frames_per_token` columns.
    # No interpolation needed — perfect alignment.
    S = librosa.feature.melspectrogram(
        y=audio_np, sr=sr,
        n_fft=400, hop_length=whisper_hop,
        n_mels=n_mels, fmax=sr // 2,
    )
    S_db = librosa.power_to_db(S, ref=np.max)   # (n_mels, n_frames)
    # Keep only frames that correspond to real audio
    n_frames_real = min(S_db.shape[1], real_tokens * whisper_frames_per_token)
    S_db = S_db[:, :n_frames_real]

    # --- Normalise spectrogram ---
    S_norm = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-8)
    S_uint8 = (S_norm * 255).astype(np.uint8)
    spec_bgr = cv2.applyColorMap(S_uint8, cv2.COLORMAP_MAGMA)
    spec_bgr = cv2.flip(spec_bgr, 0)  # low freq at bottom

    # --- Expand scores to spectrogram columns (no interpolation) ---
    scores_expanded = np.repeat(audio_scores_real, whisper_frames_per_token)
    if len(scores_expanded) > n_frames_real:
        scores_expanded = scores_expanded[:n_frames_real]
    elif len(scores_expanded) < n_frames_real:
        scores_expanded = np.pad(scores_expanded, (0, n_frames_real - len(scores_expanded)))

    # --- No per-image contrast stretch: keep global normalisation intact ---
    # scores_expanded is already in [0, 1] based on the global max.

    # --- Build heatmap (uniform color per token column) ---
    heatmap_1d = np.tile(scores_expanded, (n_mels, 1))
    heatmap_uint8 = (heatmap_1d * 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_bgr = cv2.flip(heatmap_bgr, 0)

    if is_gt:
        mask = (heatmap_uint8 > 0)[..., None].astype(np.float32)
        vis_img = (spec_bgr * (1 - 0.5 * mask) + heatmap_bgr * (0.5 * mask)).astype(np.uint8)
    else:
        vis_img = cv2.addWeighted(spec_bgr, 0.5, heatmap_bgr, 0.5, 0)

    # Force fixed dimensions for consistent layout across all audio durations
    # (300 DPI equivalent for 14-inch width)
    vis_img = cv2.resize(vis_img, (4200, 2400), interpolation=cv2.INTER_NEAREST)

    return vis_img


def visualize_audio_stag_2d(
    audio_np: np.ndarray,
    sr: int,
    map_2d: np.ndarray,
    f_edges: np.ndarray,
    n_mels: int = 80,
    whisper_hop: int = 160,
    whisper_frames_per_token: int = 4,
    is_gt: bool = False,
):
    """
    Overlay a 2D (n_bands × T) frequency-temporal map on the mel-spectrogram.

    Each frequency band is mapped to the corresponding mel-bin range, giving a
    true f×t heatmap instead of a uniform 1D stripe.

    Parameters
    ----------
    map_2d : np.ndarray, shape (n_bands, T)
        2D activation map (already smoothed; values in [0, 255] uint8 or float).
    f_edges : np.ndarray, shape (n_bands + 1,)
        Frequency edges in Hz for each band (mel-scale boundaries).
    """
    try:
        import librosa
    except ImportError:
        raise ImportError("Please install librosa: pip install librosa")

    n_bands, T = map_2d.shape

    # Build mel spectrogram at Whisper native resolution
    S = librosa.feature.melspectrogram(
        y=audio_np, sr=sr,
        n_fft=400, hop_length=whisper_hop,
        n_mels=n_mels, fmax=sr // 2,
    )
    S_db = librosa.power_to_db(S, ref=np.max)        # (n_mels, n_frames)
    n_frames = S_db.shape[1]

    S_norm = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-8)
    S_uint8 = (S_norm * 255).astype(np.uint8)
    spec_bgr = cv2.applyColorMap(S_uint8, cv2.COLORMAP_MAGMA)
    spec_bgr = cv2.flip(spec_bgr, 0)          # low freq at bottom

    # Map each frequency band to the corresponding mel bins
    mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=0, fmax=sr // 2)
    heatmap = np.zeros((n_mels, n_frames), dtype=np.float32)

    for b in range(n_bands):
        f_lo, f_hi = float(f_edges[b]), float(f_edges[b + 1])
        mel_mask = (mel_freqs >= f_lo) & (mel_freqs <= f_hi)
        if not mel_mask.any():
            continue

        # Expand T token scores → n_frames columns (no interpolation)
        band_scores = map_2d[b].astype(np.float32)
        scores_exp = np.repeat(band_scores, whisper_frames_per_token)[:n_frames]
        if len(scores_exp) < n_frames:
            scores_exp = np.pad(scores_exp, (0, n_frames - len(scores_exp)))

        for mel_idx in np.where(mel_mask)[0]:
            heatmap[mel_idx] = np.maximum(heatmap[mel_idx], scores_exp)

    # --- No per-image contrast stretch: keep global normalisation intact ---
    # map_2d is already in [0, 255] based on the global max.
    heatmap = np.clip(heatmap, 0, 255)
    heatmap_uint8 = heatmap.astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_bgr = cv2.flip(heatmap_bgr, 0)

    if is_gt:
        mask = (heatmap_uint8 > 0)[..., None].astype(np.float32)
        vis_img = (spec_bgr * (1 - 0.5 * mask) + heatmap_bgr * (0.5 * mask)).astype(np.uint8)
    else:
        vis_img = cv2.addWeighted(spec_bgr, 0.5, heatmap_bgr, 0.5, 0)

    # Force fixed dimensions for consistent layout across all audio durations
    # (300 DPI equivalent for 14-inch width)
    vis_img = cv2.resize(vis_img, (4200, 2400), interpolation=cv2.INTER_NEAREST)

    return vis_img


# ---------------------------------------------------------------------------
# Temporal annotation header + text panel
# ---------------------------------------------------------------------------

def draw_temporal_annotation_header(width_px: int, gt_events: list, audio_duration: float) -> np.ndarray:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import textwrap
    import io
    import numpy as _np

    sorted_gts = sorted(gt_events, key=lambda x: x.get('start', 0))
    label_to_color = {}
    colors = ['#EF476F', '#118AB2', '#FFD166', '#06D6A0', '#1B9AAA', '#F78C6B', '#83D483']
    rows = []

    plotted_events = []
    for event in sorted_gts:
        start = event.get('start', 0)
        end = event.get('end', 0)
        label = event.get('label', '')
        if label not in label_to_color:
            label_to_color[label] = colors[len(label_to_color) % len(colors)]
        color = label_to_color[label]

        assigned_row = -1
        for r_idx, row_end in enumerate(rows):
            if start >= row_end:
                assigned_row = r_idx
                rows[r_idx] = end
                break
        if assigned_row == -1:
            assigned_row = len(rows)
            rows.append(end)

        plotted_events.append((start, end, label, color, assigned_row))

    num_rows = len(rows) if rows else 1

    # ── Legend layout ────────────────────────────────────────────────────────
    n_labels     = len(label_to_color)
    legend_ncol  = min(3, n_labels)
    legend_nrows = max(1, (n_labels + legend_ncol - 1) // legend_ncol)
    matched_fontsize = max(4, int(0.0045 * width_px))

    # Figure width
    fig_w_inches = width_px / 300.0
    margin       = 0.02                               # 2% horizontal padding for legend axes
    usable_w_in  = (1.0 - 2 * margin) * fig_w_inches  # effective legend width in inches
    col_w_in     = usable_w_in / legend_ncol

    # Chars that fit per column (avg char ~0.55 of fontsize in points, converted to inches)
    char_w_in     = matched_fontsize * 0.55 / 72.0
    chars_per_col = max(10, int(col_w_in / char_w_in) - 4)   # -4 for handle + padding

    wrapped_labels = {lbl: textwrap.fill(lbl, width=chars_per_col) for lbl in label_to_color}
    legend_patches = [
        mpatches.Patch(color=color, label=wrapped_labels[lbl])
        for lbl, color in label_to_color.items()
    ]

    # Height: 0.35 in per text line × max lines in any item + top/bottom padding
    legend_pad_inches = 0.15                              # padding above AND below legend text
    max_lines_per_item = max(len(wrapped_labels[lbl].split('\n')) for lbl in label_to_color)
    bars_h_inches   = (num_rows - 1 + 1.0) * 0.6
    legend_h_inches = legend_nrows * 0.35 * max_lines_per_item + 2 * legend_pad_inches
    fig_h_inches    = bars_h_inches + legend_h_inches

    # ── Figure ───────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(fig_w_inches, fig_h_inches), dpi=300)

    bars_frac   = bars_h_inches   / fig_h_inches
    legend_frac = legend_h_inches / fig_h_inches
    pad_frac    = legend_pad_inches / fig_h_inches        # fraction to inset ax_leg top+bottom

    # Bars axes: full width (left=0, right=1) → perfect temporal alignment
    ax_bars = fig.add_axes([0, 0, 1, bars_frac])
    for start, end, label, color, y_level in plotted_events:
        ax_bars.broken_barh(
            [(start, end - start)], (y_level - 0.425, 0.85),
            facecolors=color, alpha=0.9, edgecolor='none', linewidth=0,
        )
    ax_bars.set_xlim(0, audio_duration)
    ax_bars.set_ylim(-0.5, num_rows - 1 + 0.5)
    ax_bars.set_yticks([])
    ax_bars.set_xticks([])
    for spine in ['top', 'right', 'left', 'bottom']:
        ax_bars.spines[spine].set_visible(False)

    # Legend axes: horizontal margin + vertical padding so text breathes
    ax_leg = fig.add_axes([margin, bars_frac + pad_frac, 1 - 2 * margin, legend_frac - 2 * pad_frac])
    ax_leg.axis('off')
    ax_leg.legend(
        handles=legend_patches, loc='center',
        ncol=legend_ncol, frameon=False, fontsize=matched_fontsize,
        handlelength=1.0, handletextpad=0.4, columnspacing=1.5, borderaxespad=0,
    )

    # Save: no bbox_inches='tight' → figure exactly width_px wide
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)

    buf.seek(0)
    img_bgr = cv2.imdecode(_np.frombuffer(buf.read(), _np.uint8), cv2.IMREAD_COLOR)
    if img_bgr.shape[1] != width_px:
        img_bgr = cv2.resize(img_bgr, (width_px, img_bgr.shape[0]))
    return img_bgr


def vis_text_pil(
    words: list,
    relevances: np.ndarray,
    candidates: list,
    candi_scores,
    vis_token_idx: int,
    panel_width: int = 600,
    font_size: int = 18,
    pad: int = 1,
) -> np.ndarray:
    """
    Render the text panel shown below each heatmap (PIL-based).

    Visual rules:
      previous tokens  → bold, JET-colored text by relevance, white background
      current token    → bold, black text with underline (the explained token)
      future tokens    → bold, gray text (RGB 200,200,200)
      candidates       → bold, JET-colored text (by softmax score)

    Parameters
    ----------
    words        : all decoded tokens (prompt + answer), including future ones
    relevances   : scores for tokens up to vis_token_idx  (already joint-normalised)
    candidates   : top-3 predicted word strings
    candi_scores : softmax tensor for candidates
    vis_token_idx: index (in words) of the token being explained
    panel_width  : width of the output image in pixels
    font_size    : font size in points
    pad          : horizontal padding between tokens in pixels
    """
    from PIL import Image, ImageDraw, ImageFont

    jet_lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_JET)

    # --- Font ---
    font = None
    for fname in ['arialbd.ttf', 'arial.ttf', 'DejaVuSans-Bold.ttf', 'DejaVuSans.ttf']:
        try:
            font = ImageFont.truetype(fname, font_size)
            break
        except Exception:
            pass
    if font is None:
        font = ImageFont.load_default()

    line_h = font_size + pad * 2 + 2  # pixel height of one text row

    # ------------------------------------------------------------------ #
    # Pass 1: group subtokens into words                                  #
    # ------------------------------------------------------------------ #
    grouped_words = []
    grouped_types = []  # 'current', 'prev', 'future'
    grouped_rels = []   # list of max relevances

    import string
    def _is_punct(c): return c in string.punctuation

    for i, word in enumerate(words[:-1]):
        clean = (word.replace('Ġ', ' ')
                     .replace('▁', ' ')
                     .replace('Ċ', '')
                     .strip())

        prev_was_punct = False
        if len(grouped_words) > 0 and len(grouped_words[-1]) > 0:
            prev_was_punct = all(_is_punct(c) for c in grouped_words[-1])

        is_new_word = (
            len(grouped_words) == 0
            or word.startswith('Ġ')
            or word.startswith('▁')
            or word.startswith(' ')
            or clean == ''
            or _is_punct(clean)
            or prev_was_punct
        )

        # Determine token status
        if i == vis_token_idx:
            status = 'current'
            rel = None
        elif i < len(relevances):
            status = 'prev'
            rel = float(np.clip(relevances[i], 0, 1))
        else:
            status = 'future'
            rel = None

        if is_new_word:
            if not clean and status != 'current':
                # Skip empty tokens unless it's the current token being explained
                continue
            grouped_words.append(clean if clean else '·')
            grouped_types.append(status)
            grouped_rels.append([rel] if rel is not None else [])
        else:
            if not grouped_words:
                if not clean and status != 'current':
                    continue
                grouped_words.append(clean if clean else '·')
                grouped_types.append(status)
                grouped_rels.append([rel] if rel is not None else [])
            else:
                grouped_words[-1] += clean
                # If ANY subtoken is 'current', the whole word becomes 'current'
                if status == 'current' or (grouped_types[-1] == 'future' and status == 'prev'):
                    grouped_types[-1] = status
                if rel is not None:
                    grouped_rels[-1].append(rel)

    # ------------------------------------------------------------------ #
    # Pass 1.5: collect token renders into rows (wrap at panel_width)    #
    # ------------------------------------------------------------------ #
    rows = [[]]   # list of rows; each row = list of (clean, score_type, rgb)
    x_cursor = pad

    # helper to measure text
    _dummy = Image.new('RGB', (1, 1))
    _dd = ImageDraw.Draw(_dummy)

    def _tw(t):
        bb = _dd.textbbox((0, 0), t, font=font)
        return bb[2] - bb[0]

    for w_idx in range(len(grouped_words)):
        clean = grouped_words[w_idx]
        status = grouped_types[w_idx]
        rels = grouped_rels[w_idx]

        is_punct = all(_is_punct(c) for c in clean) if len(clean) > 0 else False
        this_pad = 0 if is_punct else pad
        tw = _tw(clean) + this_pad * 2

        actual_added_width = tw + 2
        if is_punct and x_cursor > pad:
            actual_added_width -= (pad + 2)

        if x_cursor + actual_added_width > panel_width - pad:
            rows.append([])
            x_cursor = pad
            if is_punct:
                actual_added_width = tw + 2

        if status == 'current':
            entry = (clean, 'current', None, is_punct, this_pad)
        elif status == 'prev':
            score = max(rels) if len(rels) > 0 else 0.0
            b, g, r = jet_lut[int(score * 255)][0].tolist()
            entry = (clean, 'prev', (int(r), int(g), int(b)), is_punct, this_pad)
        else:
            entry = (clean, 'future', (200, 200, 200), is_punct, this_pad)

        rows[-1].append(entry)
        x_cursor += actual_added_width

    # ------------------------------------------------------------------ #
    # Pass 2: candidates row                                              #
    # ------------------------------------------------------------------ #
    cand_entries = []
    candi_scores_list = candi_scores.cpu().float().tolist()
    for cand, sc in zip(candidates, candi_scores_list):
        cand_clean = cand.strip().replace('\n', '') or '?'
        b, g, r = jet_lut[int(min(sc, 0.999) * 255)][0].tolist()
        label = f'{cand_clean}'
        cand_entries.append((label, (int(r), int(g), int(b))))

    # ------------------------------------------------------------------ #
    # Draw                                                                #
    # ------------------------------------------------------------------ #
    n_text_rows = len(rows)
    n_cand_rows = 1
    extra_cand_space = 40  # Space above candidates row
    extra_top_space = 40   # Space above the prompt
    img_h = (n_text_rows + n_cand_rows) * line_h + pad * 2 + extra_cand_space + extra_top_space
    img = Image.new('RGB', (panel_width, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    y = pad + extra_top_space
    for row in rows:
        x = pad
        for (clean, stype, color, is_punct, this_pad) in row:
            if is_punct and x > pad:
                x -= (pad + 2)

            tw = _tw(clean) + this_pad * 2

            if stype == 'current':
                # Black underline, black text
                draw.line([(x, y + line_h - 2), (x + tw, y + line_h - 2)], fill=(0, 0, 0), width=2)
                draw.text((x + this_pad, y + pad), clean, font=font, fill=(0, 0, 0))
            elif stype == 'prev':
                draw.text((x + this_pad, y + pad), clean, font=font, fill=color)
            else:
                draw.text((x + this_pad, y + pad), clean, font=font, fill=color)
            x += tw + 2
        y += line_h

    # Candidates row
    y += extra_cand_space
    x = pad
    draw.text((x, y + pad), 'Candidates:', font=font, fill=(0, 0, 0))
    x += _tw('Candidates:') + pad * 3
    for i, (label, color) in enumerate(cand_entries):
        draw.text((x, y + pad), label, font=font, fill=color)
        x += _tw(label)
        if i < len(cand_entries) - 1:
            draw.text((x, y + pad), ",", font=font, fill=(0, 0, 0))
            x += _tw(",") + pad * 2
        else:
            x += pad * 2

    # ---- Convert PIL → BGR numpy (for cv2.imwrite / concatenation) ----
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return bgr


# ---------------------------------------------------------------------------
# Multimodal process: normalise + filter + visualise (1D audio version)
# ---------------------------------------------------------------------------

def audio_multimodal_process(
    audio_np: np.ndarray,
    sr: int,
    audio_shape: tuple,
    audio_scores: np.ndarray,
    txt_scores: np.ndarray,
    save_path: str,
    eval_only: bool = False,
    # text + candidates panel
    txts: list = None,
    candidates: list = None,
    candi_scores=None,
    vis_token_idx: int = 0,
    # 2D mode: when provided, the spectrogram shows the f×t heatmap
    map_2d: np.ndarray = None,
    f_edges: np.ndarray = None,
    already_normed: bool = False,
    gt_events: list = None,
    audio_duration: float = None,
    is_gt: bool = False,
    frames_per_token: int = 4,
    disable_text_panel: bool = False,
):
    """
    Normalise audio + text scores together, apply 1D filter, and optionally visualise.

    frames_per_token: mel-spectrogram frames (hop=160 → 10 ms) covered by one audio
    token. 4 for 25 tok/s models (Whisper 2× pool).

    Parameters
    ----------
    audio_np : np.ndarray
        Raw waveform (mono float32).
    sr : int
        Sample rate.
    audio_shape : tuple
        Shape of audio tokens: (T,).
    audio_scores : np.ndarray
        Activation scores for audio tokens (length T).
    txt_scores : np.ndarray
        Activation scores for text tokens.
    save_path : str
        Path to save visualisation. Empty string = no save.
    eval_only : bool
        If True, skip visualisation and only return the score array.

    Returns
    -------
    vis_img : np.ndarray or None
    audio_map : np.ndarray
        1D uint8 array of activation scores over audio tokens.
    """
    if already_normed:
        txt_scores = txt_scores[:-1]
        txt_scores = (txt_scores - txt_scores.min()) / (txt_scores.max() - txt_scores.min() + 1e-8)
        audio_scores = audio_scores.astype(np.float32) / 255.0

        (T,) = audio_shape
        audio_map_1d = audio_scores[:T]
        audio_map = (audio_map_1d * 255).astype(np.uint8)
    else:
        # --- Joint normalisation of audio and text scores ---
        # The normalised txt_scores color the text panel below the heatmap.
        # No 1D smoothing here: in STAG the smoothing is the anisotropic 2D
        # Gaussian applied by FBO (see fbo.py).
        txt_scores = txt_scores[:-1]  # ignore self-score
        all_scores = np.concatenate([audio_scores, txt_scores], axis=0)
        all_scores = (all_scores - all_scores.min()) / (all_scores.max() - all_scores.min() + 1e-8)
        audio_scores = all_scores[:len(audio_scores)]

        (T,) = audio_shape
        audio_map = (audio_scores[:T] * 255).astype(np.uint8)

    eval_only = True if save_path == "" else eval_only

    # When a 2D f×t map is provided, use it as the returned activation map
    # (it is already smoothed + normalised by the FBO pipeline)
    out_map = map_2d if map_2d is not None else audio_map

    if eval_only:
        return None, out_map

    # --- Spectrogram + heatmap ---
    # Use 2D visualization when a frequency map is available, else fall back to 1D
    audio_duration_sec = len(audio_np) / sr if audio_np is not None else None
    if map_2d is not None and f_edges is not None:
        vis_img = visualize_audio_stag_2d(
            audio_np, sr, map_2d, f_edges, is_gt=is_gt,
            whisper_frames_per_token=frames_per_token,
        )
    else:
        audio_scores_norm = audio_map.astype(np.float32) / 255.0
        vis_img = visualize_audio_stag(
            audio_np, sr, audio_scores_norm,
            audio_duration_sec=audio_duration_sec,
            is_gt=is_gt,
            whisper_frames_per_token=frames_per_token,
        )

    # --- Draw Temporal annotation header ---
    if (not disable_text_panel and gt_events is not None
            and audio_duration is not None and audio_duration > 0):
        try:
            header_img = draw_temporal_annotation_header(vis_img.shape[1], gt_events, audio_duration)
            # Add the temporal annotation header ABOVE the spectrogram
            vis_img = np.vstack((header_img, vis_img))
        except Exception as e:
            print(f"[STAG] Error drawing temporal annotation header: {e}")

    # --- Text panel below the heatmap ---
    if (not disable_text_panel and txts is not None
            and candidates is not None and candi_scores is not None):
        # txt_scores was already trimmed by [:-1] in normalisation above
        try:
            txt_panel = vis_text_pil(
                words=txts,
                relevances=txt_scores,      # already joint-normalised
                candidates=candidates,
                candi_scores=candi_scores,
                vis_token_idx=vis_token_idx,
                panel_width=vis_img.shape[1],
                font_size=130,
                pad=10,
            )
            # Resize text panel to match spectrogram width
            if txt_panel.shape[1] != vis_img.shape[1]:
                txt_panel = cv2.resize(txt_panel, (vis_img.shape[1], txt_panel.shape[0]))
            vis_img = np.concatenate([vis_img, txt_panel], axis=0)
        except Exception as e:
            print(f'[STAG] Skip text panel: {e}')

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        cv2.imwrite(save_path, vis_img)

    return vis_img, out_map


# ---------------------------------------------------------------------------
# Main STAG white-box function (temporal CAM per generated token)
# ---------------------------------------------------------------------------

def temporal_cam(
    tokens: list,
    audio_shape: tuple,
    logit_list: list,
    special_ids: dict,
    audio_input,
    sr: int,
    processor,
    save_fn: str,
    target_token: int = -1,
    eval_only: bool = False,
    return_vis_data: bool = False,
):
    """
    Compute the white-box temporal activation map for a given generated token.

    NOTE on position spaces:
    In audio MLLMs (e.g. Qwen2-Audio), the single <|AUDIO|> placeholder in
    input_ids expands to T audio feature tokens in the hidden states. Therefore:
        hidden_states_len = len(input_ids) - 1 + T
    All score indexing must use hidden-states positions, not input_ids positions.

    Parameters
    ----------
    tokens : list of int
        Full token sequence from input_ids (input + generated).
        Note: <|AUDIO|> appears as a single token here.
    audio_shape : tuple
        Shape of audio tokens in hidden states: (T,).
        T = input_features.shape[-1] // 2  (after Whisper encoder 2x pooling).
    logit_list : list of torch.Tensor
        Logits for each generation round; shape [1, hidden_seq_len, vocab_size].
    special_ids : dict
        Model-specific anchor ids, e.g. for Qwen2-Audio-7B-Instruct:
          'audio_id':  [151647, 151648]  (<|audio_bos|>, <|audio_eos|>)
          'prompt_id': [151648, [151645, 198, 151644, 77091]]
          'answer_id': [[151644, 77091, 198], -1]
    audio_input : np.ndarray   Raw audio waveform (mono float32).
    sr : int                   Sample rate.
    processor :                HuggingFace processor (for decoding text tokens).
    save_fn : str              Path to save visualisation. '' = no save.
    target_token : int or tuple
        Round index (int) or (round_idx, prompt_token_idx) tuple.
    eval_only : bool           If True, skip visualisation.

    Returns
    -------
    audio_map : np.ndarray
        1D activation map (uint8, length T).
    """

    # --- Locate token boundaries in input_ids ---
    audio_id  = special_ids['audio_id']
    prompt_id = special_ids['prompt_id']
    answer_id = special_ids['answer_id']

    # Positions in input_ids
    audio_bos_inp = id2idx(tokens, audio_id[0], True)   # <|audio_bos|> position
    audio_ph_inp  = audio_bos_inp + 1                    # <|AUDIO|> placeholder position

    prompt_idx = [id2idx(tokens, prompt_id[0], True), id2idx(tokens, prompt_id[1])]
    answer_idx = [id2idx(tokens, answer_id[0], True), id2idx(tokens, answer_id[1])]

    # --- Input_ids → hidden states position mapping ---
    # When input_ids is pre-expanded (T <|AUDIO|> tokens), hidden_states and
    # input_ids have the same length → to_h() is identity (audio_expand = 0).
    # When input_ids has 1 placeholder, hidden_states is longer by (T-1).
    # We detect the expansion by comparing logit and input_ids lengths.
    T = audio_shape[0]
    prompt_hidden_len = logit_list[0].shape[1]
    input_ids_len = len(tokens) - (len(logit_list) - 1)
    audio_expand = max(0, prompt_hidden_len - input_ids_len)

    def to_h(inp_pos: int) -> int:
        """Convert an input_ids position to the corresponding hidden states position."""
        if inp_pos < 0:
            return inp_pos
        if inp_pos <= audio_ph_inp:
            return inp_pos
        return inp_pos + audio_expand

    # Hidden states boundaries for audio
    audio_start_h = audio_ph_inp          # first audio token in hidden states
    audio_end_h   = audio_ph_inp + T      # end of REAL audio tokens (T = real only)

    # --- Decode text tokens (using input_ids positions — no hidden states needed) ---
    prompt = processor.tokenizer.convert_ids_to_tokens(tokens[prompt_idx[0] + 1: prompt_idx[1]])
    answer = processor.tokenizer.convert_ids_to_tokens(tokens[answer_idx[0] + 1:])
    txt_all = prompt + answer

    # --- Determine round and token index ---
    round_idx = -1
    this_token_idx_inp = 0  # index in input_ids space

    if isinstance(target_token, int):
        round_idx = target_token
        this_token_idx_inp = -1
        vis_token_idx = len(prompt) + target_token
    else:
        round_idx, prompt_token_idx = target_token
        this_token_idx_inp = prompt_idx[0] + prompt_token_idx + 1
        vis_token_idx = prompt_token_idx

    # --- Recursion for round 0 prompt tokens ---
    if round_idx == 0 and isinstance(target_token, int):
        _last_vis_data = None
        for t in range(len(prompt) + 1):
            _ret = temporal_cam(
                tokens, audio_shape, logit_list, special_ids,
                audio_input, sr, processor,
                save_fn if t == len(prompt) else '',
                [0, t], eval_only,
                return_vis_data=return_vis_data,
            )
            if return_vis_data:
                audio_map, _vis_data = _ret
                if t == len(prompt):
                    _last_vis_data = _vis_data
            else:
                audio_map = _ret
            if t == 0:
                first_ori = audio_map
        if return_vis_data:
            return first_ori, _last_vis_data
        return first_ori

    # --- Assign class id ---
    if round_idx == 0:
        if prompt_token_idx == len(prompt):
            # Last position in round-0 hidden states = first generated token
            this_token_idx_h = logit_list[0].shape[1] - 1
            cls_id = logit_list[0][0, -1].argmax(0).item()
        elif prompt_token_idx == 0:
            cls_id = logit_list[0][0, to_h(prompt_idx[0] + 1)].argmax(0).item()
            this_token_idx_h = to_h(this_token_idx_inp)
        else:
            cls_id = tokens[this_token_idx_inp]
            this_token_idx_h = to_h(this_token_idx_inp)
    else:
        # Prevent out-of-bounds by capping the index
        idx = answer_idx[0] + round_idx + 1
        if idx >= len(tokens):
            idx = len(tokens) - 1
        cls_id = tokens[idx]
        this_token_idx_h = -1

    # --- Top-3 Candidates ---
    try:
        # Cap this_token_idx_h to avoid out of bounds in case of unexpected shapes
        if this_token_idx_h >= logit_list[round_idx].shape[1]:
            this_token_idx_h = logit_list[round_idx].shape[1] - 1
        _logit_row = logit_list[round_idx][0, this_token_idx_h]
        candi_scores_raw, candi_ids = _logit_row.topk(3)
        candi_scores = candi_scores_raw.softmax(0)
        candidates = [processor.tokenizer.decode([c.item()]).strip() for c in candi_ids]
    except Exception:
        candi_scores = None
        candidates = []
        candi_ids = []

    # --- Class Activation Map: scores indexed in hidden states space ---
    scores = torch.cat(
        [logit_list[r][0, :, cls_id] for r in range(round_idx + 1)], dim=-1
    ).clip(min=0)
    scores = scores.detach().cpu().float().numpy()

    # Extract prompt scores using hidden states positions
    prompt_scores  = scores[to_h(prompt_idx[0]) + 1: to_h(prompt_idx[1])]
    last_prompt    = scores[logit_list[0].shape[1] - 1: logit_list[0].shape[1]]
    answer_scores  = scores[to_h(answer_idx[0]) + 1:]
    txt_scores     = np.concatenate([prompt_scores, last_prompt, answer_scores], axis=-1)

    # Audio scores: directly from the hidden states expansion region
    audio_scores   = scores[audio_start_h: audio_end_h]  # shape (T,)

    # (Filter is applied AFTER joint normalisation inside audio_multimodal_process)

    # --- Visualise / return map ---
    vis_img, audio_map = audio_multimodal_process(
        audio_np=audio_input,
        sr=sr,
        audio_shape=audio_shape,
        audio_scores=audio_scores,
        txt_scores=txt_scores,
        save_path=save_fn,
        eval_only=eval_only,
        txts=txt_all,
        candidates=candidates,
        candi_scores=candi_scores,
        vis_token_idx=vis_token_idx,
    )

    if return_vis_data:
        return audio_map, {
            "audio_np": audio_input,
            "sr": sr,
            "audio_shape": audio_shape,
            "audio_scores": audio_scores,
            "txt_scores": txt_scores,
            "txts": txt_all,
            "candidates": candidates,
            "candi_scores": candi_scores,
            "candi_ids": candi_ids.tolist() if hasattr(candi_ids, 'tolist') else candi_ids,
            "vis_token_idx": vis_token_idx,
        }

    return audio_map
