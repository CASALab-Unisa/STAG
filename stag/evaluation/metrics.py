"""
STAG Metrics
============
Model-agnostic evaluation utilities for STAG maps.
All functions in this module are independent of any specific Audio-Language Model.

Imported by:
  - eval.py         (full evaluation pipeline)
  - model runners   (runners/*.py)

Contents
--------
Text helpers
    get_word_type          POS-tag a word → 'noun' / 'function' / 'others'
    extract_events         spaCy-based acoustic-event extraction from a caption
    ids_to_word_groups     Decode token ids → list of words + token index groups
    single_words_match     Lemma-based single-word comparison (strips punctuation)
    words_match            Match a multi-word category label against one word
                           (exact or semantic, see --semantic-match)

Temporal metrics
    temporal_iou           Compute IoU / Precision / Recall for a 1D activation map
                           vs one or more GT intervals (union semantics)
    evaluate_audio         Full per-sample evaluation returning Event-tIoU,
                           Func-Silence, ROUGE-L, METEOR, Precision, Recall
"""

import os
import string
import unicodedata
import warnings

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nltk
import numpy as np
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from nltk.translate import meteor_score
from rouge import Rouge

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------

SEMANTIC_MATCH = False
SEMANTIC_THRESHOLD = 0.8

# Global semantic model holder
sem_model = None

def init_semantic_model():
    global sem_model
    if sem_model is None:
        try:
            # Bypass Windows SSL Cert Store bug (ASN1: NOT_ENOUGH_DATA) 
            # by forcing ssl.create_default_context to use certifi.
            import ssl
            import certifi
            
            _orig_create_default_context = ssl.create_default_context
            def _patched_create_default_context(purpose=ssl.Purpose.SERVER_AUTH, *, cafile=None, capath=None, cadata=None):
                if cafile is None and capath is None and cadata is None:
                    cafile = certifi.where()
                return _orig_create_default_context(purpose=purpose, cafile=cafile, capath=capath, cadata=cadata)
            
            ssl.create_default_context = _patched_create_default_context
            
            from sentence_transformers import SentenceTransformer
            import os
            local_path = os.path.expandvars("$SCRATCH/Modelli/all-MiniLM-L6-v2")
            if os.path.exists(local_path):
                sem_model = SentenceTransformer(local_path)
            else:
                sem_model = SentenceTransformer('all-MiniLM-L6-v2')
        except ImportError:
            raise ImportError("Please install sentence-transformers and certifi to use semantic matching.")


nlp_model = None
def init_nlp_model():
    global nlp_model
    if nlp_model is None:
        try:
            import spacy
            nlp_model = spacy.load("en_core_web_sm")
        except ImportError:
            raise ImportError("Please install spacy and run 'python -m spacy download en_core_web_sm' to use event extraction.")
        except OSError:
            import spacy.cli
            spacy.cli.download("en_core_web_sm")
            nlp_model = spacy.load("en_core_web_sm")

# ---------------------------------------------------------------------------
# NLTK data bootstrap (safe to call multiple times)
# ---------------------------------------------------------------------------

import ssl
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

for _resource, _name in [
    ('taggers/averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger_eng'),
    ('taggers/averaged_perceptron_tagger',     'averaged_perceptron_tagger'),
    ('corpora/wordnet',                        'wordnet'),
]:
    try:
        nltk.data.find(_resource)
    except LookupError:
        nltk.download(_name, quiet=True)

# ---------------------------------------------------------------------------
# Text helpers  (model-agnostic)
# ---------------------------------------------------------------------------

lemmatizer = WordNetLemmatizer()


STOP_VERBS = {
    'be', 'am', 'is', 'are', 'was', 'were', 'been', 'being',
    'have', 'has', 'had', 'having',
    'do', 'does', 'did', 'doing',
    'get', 'gets', 'got', 'getting',
    'make', 'makes', 'made', 'making',
    'take', 'takes', 'took', 'taking',
    'occur', 'occurs', 'occurred', 'occurring',
    'happen', 'happens', 'happened', 'happening',
    'follow', 'follows', 'followed', 'following',
    'start', 'starts', 'started', 'starting',
    'stop', 'stops', 'stopped', 'stopping',
    'begin', 'begins', 'began', 'beginning',
    'end', 'ends', 'ended', 'ending',
    'continue', 'continues', 'continued', 'continuing',
    'hear', 'hears', 'heard', 'hearing',
    'listen', 'listens', 'listened', 'listening',
    's', 'm', 're', 've', 'll', 'd', 'ca', 'wo',
    "there's", "theres", "it's", "its"
}

STOP_NOUNS = {
    'series', 'sequence', 'number', 'lot', 'background',
    'audio', 'clip', 'video', 'recording', 'time', 'times',
    'there', 'it', 'this', 'that'
}

def get_word_type(word: str, include_verbs: bool = False) -> str:
    """
    Return the coarse POS class of *word*:
        'function'  – determiners, pronouns, conjunctions, modals, …
        'noun'      – NN, NNS, NNP, NNPS (and verbs if include_verbs is True)
        'others'    – everything else (adjectives, adverbs, …)
    """
    tagged = nltk.pos_tag([word])
    pos = tagged[0][1]
    
    if pos in ['DT', 'IN', 'CC', 'MD', 'PRP', 'PRP$', 'TO', 
               'UH', 'WDT', 'WP', 'WP$', 'WRB']:
        return 'function'
    elif pos in ['NN', 'NNS', 'NNP', 'NNPS']:
        if word.lower() not in STOP_NOUNS:
            return 'noun'
        else:
            return 'function'
    elif include_verbs and pos.startswith('VB'):
        if word.lower() not in STOP_VERBS:
            return 'noun'  # treat meaningful verbs as valid event nouns for matching
        else:
            return 'function' # filter out auxiliary/light verbs
    return 'others'

def extract_events(words: list) -> list:
    """
    Blindly extract acoustic events from a list of generated words using spaCy.
    Returns a list of dictionaries: [{'text': 'cat meowing', 'word_indices': [1, 3]}]
    """
    if nlp_model is None:
        init_nlp_model()
    
    from spacy.tokens import Doc
    doc = Doc(nlp_model.vocab, words=words)
    doc = nlp_model(doc)
    
    events = []
    # Find meaningful verbs OR nouns acting as compound heads (e.g. "clock ticks", "fire alarm")
    event_centers = []
    for t in doc:
        # A VERB is a center only if it's not acting purely as an adjective (amod)
        if t.pos_ == "VERB" and t.lemma_.lower() not in STOP_VERBS and t.dep_ != "amod":
            event_centers.append(t)
        elif t.pos_ in ("NOUN", "PROPN") and t.lemma_.lower() not in STOP_NOUNS:
            if any(c.dep_ in ("compound", "nsubj", "amod") for c in t.lefts):
                event_centers.append(t)
                
    used_nouns = set()
    for v in event_centers:
        subjects = [w for w in v.lefts if w.dep_ in ("nsubj", "nsubjpass", "compound", "amod") and w.pos_ in ("NOUN", "PROPN", "ADJ", "VERB", "PRON") and w.lemma_.lower() not in STOP_NOUNS]
        if not subjects:
            if v.head.pos_ in ("NOUN", "PROPN") and v.head.lemma_.lower() not in STOP_NOUNS:
                subjects = [v.head]
            else:
                # Climb up verb chains to find a subject (e.g. "music starts playing" -> playing inherits "music" from "starts")
                curr = v
                while curr.head != curr and curr.head.pos_ == "VERB":
                    if curr.dep_ == "conj":
                        break
                    curr = curr.head
                    subs = [w for w in curr.lefts if w.dep_ in ("nsubj", "nsubjpass") and w.pos_ in ("NOUN", "PROPN", "PRON") and w.lemma_.lower() not in STOP_NOUNS]
                    if subs:
                        subjects = subs
                        break
            
        objects = [w for w in v.rights if w.dep_ in ("dobj", "pobj", "dative", "acomp", "compound") and w.pos_ in ("NOUN", "PROPN", "PRON") and w.lemma_.lower() not in STOP_NOUNS]
        for child in v.rights:
            if child.dep_ == "prep":
                objects.extend([w for w in child.rights if w.dep_ == "pobj" and w.pos_ in ("NOUN", "PROPN", "PRON") and w.lemma_.lower() not in STOP_NOUNS])
                
        event_tokens = subjects + [v] + objects
        event_tokens = sorted(event_tokens, key=lambda x: x.i)
        
        # Filter to keep only Nouns, Verbs, Adjs, Pronouns (drop determiners if any sneaked in)
        event_tokens = [t for t in event_tokens if t.pos_ in ("NOUN", "PROPN", "VERB", "ADJ", "PRON")]
        
        # Avoid creating duplicates if the exact same tokens were already added
        if any(set(t.i for t in ev) == set(t.i for t in event_tokens) for ev in events):
            continue
            
        for t in event_tokens:
            if t.pos_ in ("NOUN", "PROPN", "ADJ", "VERB", "PRON"):
                used_nouns.add(t)
        events.append(event_tokens)
        
    # Add standalone nouns that weren't attached to any verb
    for t in doc:
        if t.pos_ in ("NOUN", "PROPN", "PRON") and t not in used_nouns and t.lemma_.lower() not in STOP_NOUNS:
            events.append([t])
            
    extracted = []
    for ev in events:
        if not ev: continue
        text = " ".join([t.text for t in ev])
        indices = [t.i for t in ev]
        extracted.append({"text": text, "word_indices": indices})
        
    return extracted


def is_english_punctuation(char: str) -> bool:
    return char in string.punctuation


def is_chinese_char_or_punctuation(char: str) -> bool:
    return any('CJK' in unicodedata.name(c, '') for c in char)


def ids_to_word_groups(ids, processor):
    """
    Decode a (possibly batched) list of token ids into word groups.

    Parameters
    ----------
    ids       : list / tensor / batch – token ids (special tokens are skipped)
    processor : HuggingFace processor with a `.tokenizer` attribute

    Returns
    -------
    words      : list[str]       one entry per surface word
    tokens_idx : list[list[int]] token indices that compose each word
    """
    if isinstance(ids, list) and len(ids) > 0:
        if hasattr(ids[0], 'tolist'):
            ids = ids[0].tolist()
        elif isinstance(ids[0], list):
            ids = ids[0]
    elif hasattr(ids, 'tolist'):
        ids = ids.tolist()

    tokens = processor.tokenizer.convert_ids_to_tokens(ids)
    words, tokens_idx = [], []

    for i, tok_id in enumerate(ids):
        if tok_id in processor.tokenizer.all_special_ids:
            continue

        word = processor.tokenizer.decode([tok_id])
        tok  = tokens[i]

        is_new_word = (
            len(words) == 0
            or is_english_punctuation(word.strip())
            or is_chinese_char_or_punctuation(word.strip())
            or word.startswith(' ')
            or tok.startswith('Ġ')
            or tok.startswith('▁')
        )

        word_clean = word.replace(' ', '')
        if not word_clean:
            continue

        if is_new_word:
            words.append(word_clean)
            tokens_idx.append([i])
        else:
            if len(words) == 0:
                words.append(word_clean)
                tokens_idx.append([i])
            else:
                words[-1] += word_clean
                tokens_idx[-1].append(i)

    return words, tokens_idx


def single_words_match(w1: str, w2: str) -> bool:
    """
    Lemma-based comparison after stripping punctuation.
    Handles cases like "Baby cry, infant cry" where the comma is part of the
    AudioSet category name.
    """
    w1_clean = w1.translate(str.maketrans('', '', string.punctuation)).lower()
    w2_clean = w2.translate(str.maketrans('', '', string.punctuation)).lower()
    return lemmatizer.lemmatize(w1_clean) == lemmatizer.lemmatize(w2_clean)


_wordnet_cache = {}

def check_wordnet_match(w1: str, w2: str) -> bool:
    """Check if w1 and w2 are related via WordNet synsets (synonyms or derivations)."""
    pair = (w1, w2)
    if pair in _wordnet_cache:
        return _wordnet_cache[pair]
        
    if single_words_match(w1, w2):
        _wordnet_cache[pair] = True
        return True
    
    synsets1 = wordnet.synsets(w1)
    synsets2 = wordnet.synsets(w2)
    
    for s1 in synsets1:
        if s1 in synsets2:
            _wordnet_cache[pair] = True
            return True
        for lemma in s1.lemmas():
            for der in lemma.derivationally_related_forms():
                if der.name().lower() == w2.lower():
                    _wordnet_cache[pair] = True
                    return True
                    
    _wordnet_cache[pair] = False
    return False

_semantic_cache = {}

def semantic_words_match(category_word: str, target_word: str, threshold: float = 0.8) -> bool:
    """True if semantically matched using WordNet or SentenceTransformers."""
    global sem_model
    tokens = category_word.split()
    target_tokens = target_word.split()
    for tk in tokens:
        for tgt_tk in target_tokens:
            if check_wordnet_match(tk, tgt_tk):
                return True
            
    if sem_model is None:
        init_semantic_model()
        
    from sentence_transformers import util
    
    if category_word not in _semantic_cache:
        _semantic_cache[category_word] = sem_model.encode(category_word, convert_to_tensor=True)
    if target_word not in _semantic_cache:
        _semantic_cache[target_word] = sem_model.encode(target_word, convert_to_tensor=True)
        
    emb1 = _semantic_cache[category_word]
    emb2 = _semantic_cache[target_word]
    score = util.cos_sim(emb1, emb2).item()
    return score >= threshold

def words_match(category_word: str, target_word: str, use_semantic: bool = False, semantic_threshold: float = 0.8) -> bool:
    """True if any token in the category name matches any token in target_word (exact or semantic)."""
    if use_semantic:
        return semantic_words_match(category_word, target_word, semantic_threshold)
    else:
        for cat_tk in category_word.split():
            for tgt_tk in target_word.split():
                if single_words_match(cat_tk, tgt_tk):
                    return True
        return False


# ---------------------------------------------------------------------------
# Temporal IoU  (model-agnostic)
# ---------------------------------------------------------------------------

def temporal_iou(
    audio_map: np.ndarray,
    gt_intervals: list,
    total_frames: int,
    save_path: str = '',
    audio_input: np.ndarray = None,
    sr: int = 16000,
    plot_label: str = '',
) -> tuple:
    """
    Compute Temporal IoU between a predicted activation map and one or
    more ground-truth temporal intervals.

    Parameters
    ----------
    audio_map : np.ndarray
        1D uint8 activation map (output of STAG, length = num_audio_tokens).
    gt_intervals : list of (int, int)  or  []
        List of (start_frame, end_frame) pairs **in audio-token space**
        (e.g. at 25 tok/s for Qwen2-Audio).
        When the same sound class occurs multiple times, pass ALL occurrences
        here so the GT mask is their union.  Pass [] when there is no GT.
    total_frames : int
        Total number of audio token frames for this clip.
    save_path : str
        If non-empty, save an overlap spectrogram plot to this path.
    audio_input : np.ndarray or None
        Raw waveform (needed only when save_path is set).
    sr : int
        Sample rate (needed only when save_path is set).
    plot_label : str
        Extra label shown in the plot title.

    Returns
    -------
    iou, precision, recall : float
    """
    has_gt = len(gt_intervals) > 0

    # --- Re-normalise to 0-255 so Otsu always has dynamic range ---
    pred_float = audio_map.astype(np.float32)
    p_min, p_max = pred_float.min(), pred_float.max()
    if p_max > p_min:
        pred_norm = ((pred_float - p_min) / (p_max - p_min) * 255).astype(np.uint8)
    else:
        pred_norm = np.zeros_like(pred_float, dtype=np.uint8)

    # Resize to total_frames (token-space resolution)
    pred_resized = cv2.resize(
        pred_norm.reshape(1, -1).astype(np.float32),
        (total_frames, 1),
    )[0]
    pred_uint8 = np.clip(pred_resized, 0, 255).astype(np.uint8)

    # Binarise with Otsu
    _, pred_binary = cv2.threshold(pred_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pred_binary = pred_binary.flatten()

    # GT binary mask — union of ALL intervals with this label
    gt_binary = np.zeros(total_frames, dtype=np.uint8)
    if has_gt:
        for (gs, ge) in gt_intervals:
            gt_binary[gs:ge] = 255

    pred_bool = pred_binary > 0
    gt_bool   = gt_binary  > 0

    if has_gt:
        tp    = (pred_bool & gt_bool).sum()
        union = (pred_bool | gt_bool).sum()
        iou   = float(tp) / union if union > 0 else 0.0
        prec  = float(tp) / pred_bool.sum() if pred_bool.sum() > 0 else 0.0
        rec   = float(tp) / gt_bool.sum()   if gt_bool.sum()  > 0 else 0.0
    else:
        iou, prec, rec = 0.0, 0.0, 0.0

    # --- Optional overlap plot ---
    if save_path and audio_input is not None:
        import librosa
        hop_length = 160  # 10 ms per frame @ 16 kHz  (matches stag.py exactly)
        S    = librosa.feature.melspectrogram(
            y=audio_input, sr=sr, n_fft=400, hop_length=hop_length, n_mels=80, fmax=sr // 2,
        )
        S_db = librosa.power_to_db(S, ref=np.max)
        w    = S_db.shape[1]

        pred_b = cv2.resize(
            pred_binary.astype(np.uint8).reshape(1, -1), (w, 1),
            interpolation=cv2.INTER_NEAREST,
        )[0] > 0
        gt_b = cv2.resize(
            gt_binary.astype(np.uint8).reshape(1, -1), (w, 1),
            interpolation=cv2.INTER_NEAREST,
        )[0] > 0

        plt.figure(figsize=(12, 4))
        plt.imshow(S_db, aspect='auto', origin='lower', cmap='magma')
        plt.fill_between(range(w), 0, S_db.shape[0],
                         where=pred_b, color='blue', alpha=0.35, label='Predicted (Otsu)')

        if has_gt:
            plt.fill_between(range(w), 0, S_db.shape[0],
                             where=gt_b, color='lime', alpha=0.35, label='Ground Truth (union)')
            plt.fill_between(range(w), 0, S_db.shape[0],
                             where=(pred_b & gt_b), color='red', alpha=0.55, label='Overlap (TP)')
            title_extra = f"IoU: {iou:.2f} | Prec: {prec:.2f} | Rec: {rec:.2f}"
        else:
            plt.text(
                0.5, 0.97, '⚠ No Ground Truth for this word',
                transform=plt.gca().transAxes, ha='center', va='top',
                fontsize=10, color='yellow',
                bbox=dict(boxstyle='round', facecolor='black', alpha=0.6),
            )
            title_extra = "No GT (Hallucination / Unknown category)"

        title_main = f"{plot_label} | {title_extra}" if plot_label else title_extra
        plt.title(title_main)
        plt.xlabel("Spectrogram Columns (hop=160, 10ms each)")
        plt.ylabel("Mel Bins")
        plt.legend(loc='upper right', fontsize=8)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
    return iou, prec, rec


def temporal_iou_2d_plot(map_2d, f_edges, gt_intervals, total_tokens, save_path, audio_input, sr=16000, plot_label="", iou=0.0, prec=0.0, rec=0.0, all_gts=None, duration=None):
    has_gt = len(gt_intervals) > 0
    import librosa
    hop_length = 160  # 10 ms per frame @ 16 kHz
    S = librosa.feature.melspectrogram(
        y=audio_input, sr=sr, n_fft=400, hop_length=hop_length, n_mels=80, fmax=sr // 2,
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    w = S_db.shape[1]
    
    # 1. Upsample map_2d to (n_mels, n_frames)
    n_bands, T = map_2d.shape
    mel_freqs = librosa.mel_frequencies(n_mels=80, fmin=0, fmax=sr // 2)
    heatmap = np.zeros((80, w), dtype=np.float32)
    for b in range(n_bands):
        f_lo, f_hi = float(f_edges[b]), float(f_edges[b + 1])
        mel_mask = (mel_freqs >= f_lo) & (mel_freqs < f_hi)
        if not mel_mask.any():
            continue
        row = cv2.resize(map_2d[b].astype(np.float32).reshape(1, -1), (w, 1), interpolation=cv2.INTER_LINEAR)[0]
        heatmap[mel_mask, :] = row
        
    # Preserve the global normalisation scale (0-255). 
    # Do NOT normalise by heatmap.max(), which artificially boosts weak activations.
    heatmap = np.clip(heatmap / 255.0, 0.0, 1.0)
        
    # Heatmap a "piena potenza" (opacità alta ovunque ci sia attivazione, ma morbida sui bordi)
    cmap = plt.get_cmap('jet')
    heatmap_rgba = cmap(heatmap)
    # Applica un boost per rendere più visibili le attivazioni medio-basse, con tetto a 1.0
    heatmap_rgba[..., 3] = np.clip(heatmap * 1.5, 0, 1.0)

    if all_gts and duration:
        # Sort events by start time
        sorted_gts = sorted(all_gts, key=lambda x: x.get('start', 0))
        
        # PRE-CALCULATE global font size and num_rows
        global_fontsize = 11
        tmp_rows = []
        for event in sorted_gts:
            start = event.get("start", 0)
            end = event.get("end", 0)
            label = event.get("label", "")
            
            assigned_row = -1
            for r_idx, row_end in enumerate(tmp_rows):
                if start >= row_end:
                    assigned_row = r_idx
                    tmp_rows[r_idx] = end
                    break
            if assigned_row == -1:
                tmp_rows.append(end)
                
            box_px = ((end - start) / duration) * 1400  # figsize is 14 inches * 100 dpi
            text_px = len(label) * 8
            usable_box_px = max(1, box_px * 0.85)
            if text_px > usable_box_px:
                size_for_this = int(11 * (usable_box_px / text_px))
                if size_for_this < global_fontsize:
                    global_fontsize = size_for_this
        global_fontsize = max(5, global_fontsize)
        num_rows = len(tmp_rows) if tmp_rows else 1

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), gridspec_kw={'height_ratios': [num_rows * 0.5, 5]})
        
        # --- TOP: Ground-truth temporal annotation header ---
        colors = ['#EF476F', '#118AB2', '#FFD166', '#06D6A0', '#1B9AAA', '#F78C6B', '#83D483']
        label_to_color = {}
        rows = []

        for event in sorted_gts:
            start = event.get("start", 0)
            end = event.get("end", 0)
            label = event.get("label", "")
            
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
                
            y_level = assigned_row
            
            ax1.broken_barh([(start, end - start)], (y_level - 0.35, 0.7), facecolors=color, alpha=0.9, edgecolor='none', linewidth=0)
            text_color = 'white' if color not in ['#FFD166', '#06D6A0', '#83D483'] else 'black'
            
            ax1.text(start + (end-start)/2, y_level, label, ha='center', va='center', color=text_color, fontweight='bold', fontsize=global_fontsize)

        ax1.set_xlim(0, duration)
        ax1.set_ylim(-0.45, num_rows - 1 + 0.45)
        ax1.set_yticks([])
        ax1.set_xticks([])
        ax1.set_ylabel("GT", fontsize=12, fontweight='bold')
        for spine in ['top', 'right', 'left', 'bottom']:
            ax1.spines[spine].set_visible(False)
            
        # --- BOTTOM: Spectrogram ---
        ax2.imshow(S_db, aspect='auto', origin='lower', cmap='gray', extent=[0, duration, 0, 80])
        ax2.imshow(heatmap_rgba, aspect='auto', origin='lower', extent=[0, duration, 0, 80])
        ax2.set_xlim(0, duration)
        ax2.set_yticks([])
        ax2.set_xticks([])
        ax2.set_ylabel("FBO 2D", fontsize=12, fontweight='bold')
        for spine in ['top', 'right', 'bottom', 'left']:
            ax2.spines[spine].set_visible(False)

        title_main = f"{plot_label} | IoU: {iou:.2f} | Prec: {prec:.2f} | Rec: {rec:.2f}" if has_gt else f"{plot_label} | No GT (Hallucination)"
        ax1.set_title(title_main, fontsize=12, fontweight='bold')
        plt.subplots_adjust(hspace=0.05)

    else:
        # Fallback to single plot if GTs aren't passed
        plt.figure(figsize=(12, 4))
        plt.imshow(S_db, aspect='auto', origin='lower', cmap='gray')
        plt.imshow(heatmap_rgba, aspect='auto', origin='lower')
        
        if has_gt:
            title_extra = f"IoU: {iou:.2f} | Prec: {prec:.2f} | Rec: {rec:.2f}"
        else:
            plt.text(
                0.5, 0.97, '⚠ No Ground Truth for this word',
                transform=plt.gca().transAxes, ha='center', va='top',
                fontsize=10, color='yellow',
                bbox=dict(boxstyle='round', facecolor='black', alpha=0.6),
            )
            title_extra = "No GT (Hallucination / Unknown category)"

        title_main = f"{plot_label} | {title_extra}" if plot_label else title_extra
        plt.title(title_main)
        plt.xlabel("Spectrogram Columns")
        plt.ylabel("Mel Bins")
        plt.tight_layout()
        
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()



# ---------------------------------------------------------------------------
# Full per-sample evaluation  (model-agnostic)
# ---------------------------------------------------------------------------

def evaluate_audio(
    maps: list,
    tokens,
    processor,
    captions: list,
    temporal_annotations: list,
    category: dict,
    audio_duration_sec: float,
    audio_tokens_per_sec: float = 25.0,
    vis_dir: str = '',
    audio_input: np.ndarray = None,
    sr: int = 16000,
    semantic_match: bool = None,
    semantic_threshold: float = None,
    smooth_2d_maps: list = None,
    f_edges: np.ndarray = None,
) -> list:
    """
    Evaluate STAG plausibility using Event-level Temporal IoU and NLG metrics.

    This function is fully model-agnostic: it receives pre-computed STAG maps
    and decoded token ids (from any Audio-Language Model) and computes:
        - Event-tIoU : temporal IoU for extracted acoustic events matched to GT
        - Func-Silence  : function-word silence (fraction of the temporal map
                          below the event Otsu threshold; higher = quieter)
        - ROUGE-L    : caption quality
        - METEOR     : caption quality
        - Precision / Recall : event-level temporal statistics

    Parameters
    ----------
    maps : list of np.ndarray
        1D STAG maps for each generated token (uint8, length T).
        maps[i] is the activation map for the i-th generated token.
    tokens : list / tensor
        Generated token ids (trimmed: no input prefix, just answer tokens).
    processor : HuggingFace processor
        Used only for decoding tokens to text.
    captions : list of str
        Reference captions for ROUGE/METEOR.
    temporal_annotations : list of dict
        Each dict: {'label': str, 'start': float, 'end': float} (seconds).
    category : dict
        {class_name: class_id} mapping (e.g. AudioSet 527 classes).
        class_id must be a positive integer (> 0).
    audio_duration_sec : float
        Duration of the audio clip in seconds.
    audio_tokens_per_sec : float
        Audio tokens per second after full encoder downsampling.
        For Qwen2-Audio (Whisper + 2× pool): 25.0 tok/s.
    vis_dir : str
        If non-empty, save per-event overlap plots and a classification log.
    audio_input : np.ndarray or None
        Raw waveform (needed only when vis_dir is set).
    sr : int
        Sample rate.
    smooth_2d_maps, f_edges :
        Per-token 2D maps and band edges from FBO (used for the 2D plots).

    Returns
    -------
    [event_tiou, func_silence, rougel, meteor, precision, recall,
     event_tp, event_hallucinations, event_unknowns]
        Each element is a list of per-event / per-sample floats.
    """
    global SEMANTIC_MATCH, SEMANTIC_THRESHOLD
    if semantic_match is None:
        try:
            semantic_match = SEMANTIC_MATCH
        except NameError:
            semantic_match = False
    if semantic_threshold is None:
        try:
            semantic_threshold = SEMANTIC_THRESHOLD
        except NameError:
            semantic_threshold = 0.8

    total_tokens = int(audio_duration_sec * audio_tokens_per_sec)

    # Build per-label temporal GT lookup  {label: [(start_frame, end_frame), ...]}
    gt_lookup: dict = {}
    for ann in temporal_annotations:
        lbl         = ann['label']
        start_frame = int(ann['start'] * audio_tokens_per_sec)
        end_frame   = int(ann['end']   * audio_tokens_per_sec)
        gt_lookup.setdefault(lbl, []).append((start_frame, end_frame))

    # --- Global Normalisation ---
    # Rescale ALL token maps so that the globally loudest token = 255.
    # This prevents Otsu from amplifying the noise floor of function words,
    # because their maps remain physically dark (low absolute values)
    # relative to the content words, so the event threshold anchor stays high.
    if maps:
        global_max_val = max(m.max() for m in maps if m is not None and m.size > 0)
        if global_max_val > 0:
            maps = [
                np.clip((m.astype(np.float32) / global_max_val * 255.0), 0, 255).astype(np.uint8)
                for m in maps
            ]

    # Decode generated tokens → word groups
    words, tokens_id = ids_to_word_groups(tokens, processor)

    # Function-word flags (needed for Func-Silence)
    is_function_word = []
    for word in words:
        if '<|' in word or '|>' in word:
            is_function_word.append(False)
            continue
        is_function_word.append(get_word_type(word) == 'function')

    # --- Event-tIoU ---
    event_tiou = []
    event_pre = []
    event_rec = []
    events_log = []
    event_thresh = []

    event_tp = 0
    event_hallucination = 0
    event_unknown = 0

    extracted_events = extract_events(words)
    for ev in extracted_events:
        ev_text = ev['text']
        ev_indices = ev['word_indices']
        
        lb = -1
        lbl_name = None
        for k in gt_lookup.keys():
            v = category.get(k)
            if v is not None and words_match(k, ev_text, use_semantic=semantic_match, semantic_threshold=semantic_threshold):
                lb = v
                lbl_name = k
                break
        
        if lb == -1:
            for k, v in category.items():
                if words_match(k, ev_text, use_semantic=semantic_match, semantic_threshold=semantic_threshold):
                    lb = v
                    lbl_name = k
                    break
                    
        event_maps_to_fuse = []
        event_2d_maps_to_fuse = []
        for word_idx in ev_indices:
            for j in tokens_id[word_idx]:
                event_maps_to_fuse.append(maps[j])
                if smooth_2d_maps is not None:
                    event_2d_maps_to_fuse.append(smooth_2d_maps[j])
                
        if event_maps_to_fuse:
            fused_map = np.max(event_maps_to_fuse, axis=0)
            fused_2d_map = np.max(event_2d_maps_to_fuse, axis=0) if event_2d_maps_to_fuse else None
            
            # Calculate Otsu threshold for this EVENT
            if fused_map.dtype != np.uint8:
                fused_map_uint8 = fused_map.astype(np.uint8)
            else:
                fused_map_uint8 = fused_map
            t, _ = cv2.threshold(fused_map_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            event_thresh.append(t)
        else:
            continue
            
        if lb > 0:
            if lbl_name in gt_lookup:
                gt_ivs = gt_lookup[lbl_name]
                iou, p, r = temporal_iou(fused_map, gt_ivs, total_tokens)
                event_tiou.append(iou)
                event_pre.append(p)
                event_rec.append(r)
                event_tp += 1
                events_log.append(f"'{ev_text}' -> EVENT (Matched category: {lbl_name}) [Event-tIoU: {iou:.4f}]")
                
                if vis_dir:
                    safe_ev = "".join(c for c in ev_text if c.isalnum() or c in "-_ ")
                    plot_path = os.path.join(vis_dir, f"overlap_EVENT_{safe_ev.replace(' ', '_')}.jpg")
                    gt_str = ", ".join(f"[{gs / audio_tokens_per_sec:.2f}s–{ge / audio_tokens_per_sec:.2f}s]" for (gs, ge) in gt_ivs)
                    
                    # 1. ALWAYS save the 1D version with Otsu
                    temporal_iou(fused_map, gt_ivs, total_tokens, save_path=plot_path, audio_input=audio_input, sr=sr, plot_label=f"EVENT '{ev_text}' → {lbl_name} | GT {gt_str}")
                    
                    # 2. ALSO save the continuous 2D version if available
                    if fused_2d_map is not None and f_edges is not None:
                        try:
                            plot_path_2d = os.path.join(vis_dir, f"overlap_EVENT_{safe_ev.replace(' ', '_')}_2D.jpg")
                            temporal_iou_2d_plot(
                                fused_2d_map, f_edges, gt_ivs, total_tokens, save_path=plot_path_2d, 
                                audio_input=audio_input, sr=sr, plot_label=f"EVENT (2D) '{ev_text}' → {lbl_name} | GT {gt_str}",
                                iou=iou, prec=p, rec=r, all_gts=temporal_annotations, duration=audio_duration_sec
                            )
                        except Exception as e:
                            print(f"[WARN] Error saving 2D event plot: {e}")
            else:
                event_hallucination += 1
                events_log.append(f"'{ev_text}' -> EVENT (Hallucination: {lbl_name}) [Event-tIoU ignored]")
                if vis_dir:
                    safe_ev = "".join(c for c in ev_text if c.isalnum() or c in "-_ ")
                    plot_path = os.path.join(vis_dir, f"overlap_EVENT_hallucination_{safe_ev.replace(' ', '_')}.jpg")
                    
                    # 1. ALWAYS save the 1D version with Otsu
                    temporal_iou(fused_map, [], total_tokens, save_path=plot_path, audio_input=audio_input, sr=sr, plot_label=f"EVENT HALLUCINATION '{ev_text}' → {lbl_name}")
                    
                    # 2. ALSO save the continuous 2D version if available
                    if fused_2d_map is not None and f_edges is not None:
                        try:
                            plot_path_2d = os.path.join(vis_dir, f"overlap_EVENT_hallucination_{safe_ev.replace(' ', '_')}_2D.jpg")
                            temporal_iou_2d_plot(
                                fused_2d_map, f_edges, [], total_tokens, save_path=plot_path_2d, 
                                audio_input=audio_input, sr=sr, plot_label=f"EVENT HALLUCINATION (2D) '{ev_text}' → {lbl_name}",
                                all_gts=temporal_annotations, duration=audio_duration_sec
                            )
                        except Exception as e:
                            print(f"[WARN] Error saving 2D event hallucination plot: {e}")
        else:
            event_unknown += 1
            events_log.append(f"'{ev_text}' -> EVENT (No match in GT) [Event-tIoU ignored]")
            if vis_dir:
                safe_ev = "".join(c for c in ev_text if c.isalnum() or c in "-_ ")
                plot_path = os.path.join(vis_dir, f"overlap_EVENT_unknown_{safe_ev.replace(' ', '_')}.jpg")
                temporal_iou(fused_map, [], total_tokens, save_path=plot_path, audio_input=audio_input, sr=sr, plot_label=f"UNKNOWN EVENT '{ev_text}'")
                
                # ALSO save the continuous 2D version if available
                if fused_2d_map is not None and f_edges is not None:
                    try:
                        plot_path_2d = os.path.join(vis_dir, f"overlap_EVENT_unknown_{safe_ev.replace(' ', '_')}_2D.jpg")
                        temporal_iou_2d_plot(
                            fused_2d_map, f_edges, [], total_tokens, save_path=plot_path_2d, 
                            audio_input=audio_input, sr=sr, plot_label=f"UNKNOWN EVENT (2D) '{ev_text}'",
                            all_gts=temporal_annotations, duration=audio_duration_sec
                        )
                    except Exception as e:
                        print(f"[WARN] Error saving 2D event unknown plot: {e}")

    # --- Func-Silence: function words scored against the Event-level threshold ---
    func_silence = []
    if event_thresh:
        event_fg_thresh = sum(event_thresh) / len(event_thresh)
        for i in range(len(words)):
            if is_function_word[i]:
                word_map = np.max([maps[j] for j in tokens_id[i]], axis=0)
                neg_score = float((word_map < event_fg_thresh).sum()) / word_map.size
                func_silence.append(neg_score)

    # --- Classification log ---
    if vis_dir:
        word_log_path = os.path.join(vis_dir, "words_classification.txt")
        with open(word_log_path, "w", encoding="utf-8") as f:
            f.write("--- Function Words (Func-Silence) ---\n")
            for i, word in enumerate(words):
                if is_function_word[i]:
                    f.write(f"'{word}' -> FUNCTION WORD [Func-Silence]\n")

            f.write("\n--- Events Extracted (Event-tIoU) ---\n")
            if not events_log:
                f.write("No events extracted.\n")
            else:
                for log_line in events_log:
                    f.write(f"{log_line}\n")

    # --- NLG metrics ---

    output_text = processor.batch_decode(tokens, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
    ref    = [str(c).lower().split() for c in captions]
    hypo   = str(output_text[0]).lower().split()
    meteor_val  = [meteor_score.meteor_score(references=ref, hypothesis=hypo)]
    rouge_scorer = Rouge()
    
    # ROUGE-L can crash with RecursionError on very long generated sequences.
    # Truncate to first 100 words and handle gracefully.
    safe_output = " ".join(str(output_text[0]).split()[:100])
    if not safe_output.strip():
        rougel_val = [0.0]
    else:
        try:
            import sys
            old_limit = sys.getrecursionlimit()
            sys.setrecursionlimit(5000)
            valid_captions = [c for c in captions if c.strip()]
            if valid_captions:
                rougel_val = [
                    max(rouge_scorer.get_scores(safe_output, c)[0]['rouge-l']['f'] for c in valid_captions)
                ]
            else:
                rougel_val = [0.0]
            sys.setrecursionlimit(old_limit)
        except Exception:
            rougel_val = [0.0]

    return [
        event_tiou, func_silence, rougel_val, meteor_val, event_pre, event_rec,
        [event_tp], [event_hallucination], [event_unknown],
    ]
