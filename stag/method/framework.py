"""
STAG framework — fusion of the two attribution branches.
========================================================
Combines the white-box temporal branch (temporal_cam.py) with the black-box
spectral branch (fbo.py) into the final per-token spectro-temporal maps. The
`stag()` function below is the single entry point of the framework; the public
import surface is re-exported by the top-level package (see stag/__init__.py).
"""

from .fbo import extract_fbo_2d_masks


def stag(
    audio_np, sr, gen_ids, gen_words, probs_baseline, temporal_cams,
    evaluate_audio_fn, vis_dir=None,
):
    """
    Fuse the white-box temporal branch with the black-box spectral branch.

    Given the per-token white-box temporal CAMs (`temporal_cams`, produced by
    `temporal_cam()` on the clean audio) and a teacher-forced probability
    function, this runs Frequency-Band Occlusion and combines the two branches
    into the final per-token spectro-temporal maps. Concretely, for each token
    it forms the rank-1 outer product of the temporal profile and the FBO
    spectral profile, then applies anisotropic Gaussian smoothing (time axis
    only), collapse over frequency and global normalisation across tokens.

    Parameters
    ----------
    audio_np, sr        : original audio and sample rate
    gen_ids             : generated token ids
    gen_words           : decoded generated tokens (for the debug plot labels)
    probs_baseline      : per-token probability on the clean audio
    temporal_cams       : white-box temporal CAM per token (list of 1D arrays),
                          i.e. the `audio_scores` returned by `temporal_cam()`
    evaluate_audio_fn   : callable(audio) -> per-token probabilities (teacher forced)
    vis_dir             : if set, saves the per-band occlusion debug plot

    Returns
    -------
    final_1d_masks, smooth_2d_maps, raw_2d_maps_for_vis, f_edges,
    white_box_maps, black_box_maps, product_maps
    (all maps are uint8 0-255, globally normalised across tokens)
    """
    return extract_fbo_2d_masks(
        audio_np, sr, gen_ids, gen_words, probs_baseline, temporal_cams,
        evaluate_audio_fn, vis_dir=vis_dir,
    )
