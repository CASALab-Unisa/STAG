"""
STAG — Spectro-Temporal Audio Grounding.
========================================
Post-hoc, token-level explanations for audio-based MLLMs, grounded jointly in
time and frequency. For each generated token, STAG fuses a white-box temporal
relevance profile (temporal CAM) with a black-box spectral profile (Frequency-
Band Occlusion) into a token-specific spectro-temporal relevance map.

Package layout:
    stag.method       — the attribution method (temporal_cam, fbo, framework)
    stag.evaluation   — metrics, datasets, counterfactual analysis
    stag.runners      — model-specific runners and the model registry

Public API (stable import surface):
    from stag import temporal_cam   # white-box per-token temporal CAM
    from stag import stag           # white-box <> black-box fusion -> maps
    from stag import (audio_multimodal_process, visualize_audio_stag,
                      visualize_audio_stag_2d, draw_temporal_annotation_header, vis_text_pil)
    from stag import extract_fbo_2d_masks, FBO_BANDS, ANISO_SIGMA_TIME
"""

# white-box temporal branch
from .method.temporal_cam import (
    temporal_cam,
    audio_multimodal_process,
    visualize_audio_stag,
    visualize_audio_stag_2d,
    draw_temporal_annotation_header,
    vis_text_pil,
    id2idx,
)
# black-box spectral branch
from .method.fbo import (
    extract_fbo_2d_masks,
    create_occluded_audio_global,
    anisotropic_gaussian_filter_2d,
    FBO_BANDS,
    ANISO_SIGMA_TIME,
)
# framework fusion (white-box <> black-box)
from .method.framework import stag

__all__ = [
    "temporal_cam",
    "stag",
    "audio_multimodal_process",
    "visualize_audio_stag",
    "visualize_audio_stag_2d",
    "draw_temporal_annotation_header",
    "vis_text_pil",
    "id2idx",
    "extract_fbo_2d_masks",
    "create_occluded_audio_global",
    "anisotropic_gaussian_filter_2d",
    "FBO_BANDS",
    "ANISO_SIGMA_TIME",
]
