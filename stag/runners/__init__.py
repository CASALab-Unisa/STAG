"""
STAG Model Registry
====================
Central registry of supported Audio-Language Models for STAG evaluation.

To add a new model:
  1. Create stag/runners/<family>.py implementing run(model_name, input_data, vis_path, ...)
  2. Register it here in MODEL_REGISTRY
(see the README for the full integration guide)

Usage:
    from stag.runners import get_runner, list_models, MODEL_REGISTRY

    runner_fn = get_runner("Qwen/Qwen2.5-Omni-3B")
    results   = runner_fn(model_name, input_data, vis_path)
"""

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# Maps model_name → (module_path, function_name)
# The function signature must be:
#   fn(model_name: str, input_data: list, vis_path: str, ...) -> list
MODEL_REGISTRY: dict[str, tuple[str, str]] = {
    # ── Qwen2.5-Omni ─────────────────────────────────────────────────────────
    "Qwen/Qwen2.5-Omni-7B": ("stag.runners.qwen25_omni", "run"),
    "Qwen/Qwen2.5-Omni-3B": ("stag.runners.qwen25_omni", "run"),
}


def list_models() -> list:
    """Return all registered model names."""
    return sorted(MODEL_REGISTRY.keys())


def get_runner(model_name: str):
    """
    Return the runner function for *model_name*.

    The runner has signature:
        run(model_name: str, input_data: list, vis_path: str, ...) -> list

    Raises ValueError if the model is not registered.
    """
    # Allow partial match (e.g. a local path whose basename matches a registered id)
    if model_name not in MODEL_REGISTRY:
        import os
        basename = os.path.basename(model_name.rstrip('/\\'))
        candidates = [k for k in MODEL_REGISTRY
                      if model_name.lower() in k.lower() or basename.lower() in k.lower()]
        if len(candidates) >= 1:
            model_name = candidates[0]
            print(f"[REGISTRY] Resolved model path → {model_name}")
        else:
            raise ValueError(
                f"Model '{model_name}' (basename: '{basename}') is not registered.\n"
                f"Available models:\n" + "\n".join(f"  {m}" for m in list_models())
            )

    module_path, fn_name = MODEL_REGISTRY[model_name]
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, fn_name)


def get_demo_runner(model_name: str):
    """
    Return the single-clip demo function for *model_name*.

    The demo runner has signature:
        run_demo(audio_path, prompt, save_dir, model_name, max_new_tokens) -> str
    """
    if model_name not in MODEL_REGISTRY:
        import os
        basename = os.path.basename(model_name.rstrip('/\\'))
        candidates = [k for k in MODEL_REGISTRY
                      if model_name.lower() in k.lower() or basename.lower() in k.lower()]
        if len(candidates) >= 1:
            model_name = candidates[0]
            print(f"[REGISTRY] Resolved model path → {model_name}")
        else:
            raise ValueError(
                f"Model '{model_name}' is not registered.\n"
                f"Available models:\n" + "\n".join(f"  {m}" for m in list_models())
            )

    module_path, _ = MODEL_REGISTRY[model_name]
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, "run_demo")
