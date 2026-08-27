"""
sd_webui_torchcompile/core.py
=============================
Torch Compile backend logic for Forge-derived Stable Diffusion WebUIs.

This module contains the compile presets, backend detection, compatibility
handling, and wrapper application logic. The Gradio UI lives in
scripts/sd_webui_torchcompile.py.

Design goals
------------
- Support reForge through the native ldm_patched torch.compile wrapper.
- Support Forge Classic / Forge Neo through KModel apply_model wrapping.
- Optimize for fixed Resolution and Batch Size 1 workloads.
- Keep dynamic-shape behavior out of the public presets.
- Reuse the compiled model object on Forge Classic / Forge Neo.
- Keep CUDA Graph presets separate from --cuda-malloc compatible presets.
- Preserve compatibility by avoiding fullgraph=True and forced GEMM backends.
"""

import logging
import os
from functools import wraps
from typing import Any

logger = logging.getLogger("sd-webui-TorchCompile")

MARKER = "sd_webui_torchcompile_v2"

# Public presets.
PRESETS = (
    "Automatic",
    "Disable",
    "Fast",
    "Max Autotune",
    "Max Autotune No CUDA Graph",
    "Max Performance",
    "Max Performance No CUDA Graph",
)

# These presets explicitly use CUDA Graphs and must not be used with
# Forge's --cuda-malloc option.
_CUDA_GRAPH_PRESETS = (
    "Max Autotune",
    "Max Performance",
)

# KModel state used by the Forge Classic / Forge Neo path.
_ORIG_APPLY_KEY = "_sd_webui_tc_orig_apply_model"
_PRESET_KEY = "_sd_webui_tc_preset"
_WRAPPER_FLAG = "_sd_webui_tc_wrapper"
_COMPILED_MODEL_KEY = "_sd_webui_tc_compiled_model"

_STRATEGY = None


# ---------------------------------------------------------------------------
# Triton availability
# ---------------------------------------------------------------------------

try:
    import triton  # noqa: F401

    TRITON_AVAILABLE = True
except Exception:
    TRITON_AVAILABLE = False


# ---------------------------------------------------------------------------
# Guard filtering
# ---------------------------------------------------------------------------

def skip_torch_compile_dict(guard_entries):
    """
    Ignore guards tied to transformer_options.

    Forge-derived WebUIs can change transformer_options without changing the
    actual tensor shapes used by the diffusion model. Filtering those guards
    can reduce unnecessary recompilation.

    PyTorch treats guard_filter_fn as an unsafe API, so this helper is written
    defensively and the option can be removed automatically when unsupported.
    """
    result = []

    for entry in guard_entries:
        try:
            name = str(getattr(entry, "name", ""))
            result.append("transformer_options" not in name)
        except Exception:
            result.append(True)

    return result


# ---------------------------------------------------------------------------
# Preset configuration
# ---------------------------------------------------------------------------

def _base_options() -> dict[str, Any]:
    return {
        "guard_filter_fn": skip_torch_compile_dict,
    }


def _max_autotune_options(
    *,
    cudagraphs: bool,
    performance: bool,
) -> dict[str, Any]:
    options = _base_options()

    options.update(
        {
            "coordinate_descent_tuning": True,
            "max_autotune": True,
        }
    )

    if cudagraphs:
        options["triton.cudagraphs"] = True

    if performance:
        options["shape_padding"] = True
        options["epilogue_fusion"] = True

    return options


def build_compile_config(preset: str) -> dict[str, Any]:
    """
    Convert a public preset into torch.compile keyword arguments.

    Every performance preset uses dynamic=False because this extension is
    intentionally optimized for fixed Resolution and Batch Size 1 workflows.
    """
    if preset == "Fast":
        return {
            "dynamic": False,
            "fullgraph": False,
            "options": _base_options(),
        }

    if preset == "Max Autotune":
        return {
            "dynamic": False,
            "fullgraph": False,
            "options": _max_autotune_options(
                cudagraphs=True,
                performance=False,
            ),
        }

    if preset == "Max Autotune No CUDA Graph":
        return {
            "dynamic": False,
            "fullgraph": False,
            "options": _max_autotune_options(
                cudagraphs=False,
                performance=False,
            ),
        }

    if preset == "Max Performance":
        return {
            "dynamic": False,
            "fullgraph": False,
            "options": _max_autotune_options(
                cudagraphs=True,
                performance=True,
            ),
        }

    if preset == "Max Performance No CUDA Graph":
        return {
            "dynamic": False,
            "fullgraph": False,
            "options": _max_autotune_options(
                cudagraphs=False,
                performance=True,
            ),
        }

    raise ValueError(f"no compile config for preset {preset!r}")


# ---------------------------------------------------------------------------
# PyTorch / Inductor compatibility
# ---------------------------------------------------------------------------

def _seti_debug_enabled() -> bool:
    """Return True when the shared SETI extension debug flag is enabled."""
    return os.environ.get("SD_WEBUI_SETI_DEBUG", "").strip() == "1"


def _configure_dynamo() -> None:
    """
    Configure Dynamo and optionally enable recompilation diagnostics.

    SD_WEBUI_SETI_DEBUG=1 enables PyTorch recompilation logging so guard
    failures and recompilation reasons are visible in the WebUI console.
    """
    try:
        import torch

        torch._dynamo.config.cache_size_limit = 256
        torch._dynamo.config.suppress_errors = True

        if _seti_debug_enabled():
            try:
                torch._logging.set_logs(
                    recompiles=True,
                    recompiles_verbose=True,
                )
                logger.info(
                    "[TorchCompile] SD_WEBUI_SETI_DEBUG=1: "
                    "torch._dynamo recompilation logging enabled."
                )
            except Exception:
                logger.warning(
                    "[TorchCompile] Failed to enable torch._dynamo "
                    "recompilation logging.",
                    exc_info=True,
                )
    except Exception:
        logger.debug(
            "[TorchCompile] Failed to configure torch._dynamo",
            exc_info=True,
        )


def _get_inductor_option_names() -> set[str] | None:
    """
    Return supported Inductor option names when the installed PyTorch exposes
    a public option-listing helper. Return None when capability discovery is
    unavailable.
    """
    try:
        import torch

        list_options = getattr(torch._inductor, "list_options", None)
        if not callable(list_options):
            return None

        options = list_options()
        if isinstance(options, dict):
            return set(options.keys())

        return set(options)
    except Exception:
        return None


def _sanitize_options(options: dict[str, Any] | None) -> dict[str, Any] | None:
    """
    Remove unsupported Inductor options while preserving torch.compile options
    that are not part of torch._inductor.list_options().

    guard_filter_fn is accepted by torch.compile through its options mapping,
    but it is not an Inductor config key and therefore must not be validated
    against torch._inductor.list_options().
    """
    if not options:
        return options

    supported = _get_inductor_option_names()
    if supported is None:
        return dict(options)

    passthrough_options = {
        "guard_filter_fn",
    }

    clean = {}

    for key, value in options.items():
        if key in passthrough_options:
            clean[key] = value
        elif key in supported:
            clean[key] = value
        else:
            logger.warning(
                "[TorchCompile] Inductor option %s is not supported by this "
                "PyTorch build and will be ignored.",
                key,
            )

    return clean or None


def _sanitize_compile_config(config: dict[str, Any]) -> dict[str, Any]:
    clean = dict(config)
    clean["options"] = _sanitize_options(clean.get("options"))

    if clean["options"] is None:
        clean.pop("options", None)

    return clean


# ---------------------------------------------------------------------------
# Environment detection
# ---------------------------------------------------------------------------

def _cuda_malloc_enabled() -> bool:
    """Return True when the active Forge-derived WebUI uses --cuda-malloc."""
    for module_path in (
        "ldm_patched.modules.args_parser",
        "backend.args",
    ):
        try:
            mod = __import__(module_path, fromlist=["args"])
            args = getattr(mod, "args", None)

            if args is not None:
                return bool(getattr(args, "cuda_malloc", False))
        except Exception:
            continue

    return False


def _detect_strategy() -> str:
    """
    Detect how Torch Compile must be attached.

    reforge:
        Native ldm_patched APPLY_MODEL wrapper.

    monkeypatch:
        Forge Classic / Forge Neo KModel apply_model wrapper.

    unknown:
        Unsupported backend.
    """
    global _STRATEGY

    if _STRATEGY is not None:
        return _STRATEGY

    try:
        import ldm_patched.helpers.torch_compile  # noqa: F401

        _STRATEGY = "reforge"
        return _STRATEGY
    except Exception:
        pass

    try:
        import backend.utils  # noqa: F401

        _STRATEGY = "monkeypatch"
        return _STRATEGY
    except Exception:
        pass

    _STRATEGY = "unknown"
    return _STRATEGY


# ---------------------------------------------------------------------------
# reForge path
# ---------------------------------------------------------------------------

def _apply_reforge(unet, preset: str, config: dict[str, Any]) -> bool:
    """
    Apply the compile configuration through reForge's native wrapper.

    The native path is intentionally preserved so reForge remains responsible
    for temporary model replacement and patcher integration.
    """
    from ldm_patched.helpers.torch_compile import set_torch_compile_wrapper

    clean_config = _sanitize_compile_config(config)

    set_torch_compile_wrapper(
        model=unet,
        backend="inductor",
        options=clean_config.get("options"),
        mode=clean_config.get("mode"),
        fullgraph=clean_config.get("fullgraph", False),
        dynamic=clean_config.get("dynamic"),
    )

    return True


def _remove_reforge(unet) -> None:
    """Remove this extension's native reForge compile wrapper."""
    try:
        from ldm_patched.helpers.torch_compile import COMPILE_KEY
        from ldm_patched.modules.patcher_extension import WrappersMP

        unet.remove_wrappers_with_key(
            WrappersMP.APPLY_MODEL,
            COMPILE_KEY,
        )
    except Exception:
        logger.debug(
            "[TorchCompile] reForge wrapper removal skipped",
            exc_info=True,
        )


# ---------------------------------------------------------------------------
# Forge Classic / Forge Neo path
# ---------------------------------------------------------------------------

def _get_kmodel_diffusion_model(kmodel):
    try:
        from backend.utils import get_attr

        return get_attr(kmodel, "diffusion_model")
    except Exception:
        return getattr(kmodel, "diffusion_model")


def _set_kmodel_diffusion_model(kmodel, model) -> None:
    try:
        from backend.utils import set_attr_raw

        set_attr_raw(kmodel, "diffusion_model", model)
        return
    except Exception:
        pass

    setattr(kmodel, "diffusion_model", model)


def _apply_monkeypatch(
    unet,
    preset: str,
    config: dict[str, Any],
) -> bool:
    """
    Install the Forge Classic / Forge Neo apply_model wrapper.

    torch.compile is called only once for a given installed preset. The returned
    compiled module is cached on KModel and reused on every denoising call.
    """
    import torch

    kmodel = getattr(unet, "model", None)
    if kmodel is None:
        logger.error("[TorchCompile] Forge KModel is missing.")
        return False

    original_apply_model = getattr(kmodel, "apply_model", None)
    if original_apply_model is None:
        logger.error("[TorchCompile] KModel.apply_model is missing.")
        return False

    clean_config = _sanitize_compile_config(config)

    setattr(kmodel, _ORIG_APPLY_KEY, original_apply_model)
    setattr(kmodel, _PRESET_KEY, preset)

    @wraps(original_apply_model)
    def apply_model_with_compile(*args, **kwargs):
        original_model = _get_kmodel_diffusion_model(kmodel)

        compiled_model = getattr(
            kmodel,
            _COMPILED_MODEL_KEY,
            None,
        )

        if compiled_model is None:
            try:
                compiled_model = torch.compile(
                    original_model,
                    backend="inductor",
                    **clean_config,
                )
                setattr(
                    kmodel,
                    _COMPILED_MODEL_KEY,
                    compiled_model,
                )
            except Exception:
                logger.exception(
                    "[TorchCompile] Failed to create compiled diffusion model. "
                    "Falling back to the original model."
                )
                return original_apply_model(*args, **kwargs)

        _set_kmodel_diffusion_model(
            kmodel,
            compiled_model,
        )

        try:
            return original_apply_model(*args, **kwargs)
        finally:
            _set_kmodel_diffusion_model(
                kmodel,
                original_model,
            )

    kmodel.apply_model = apply_model_with_compile
    setattr(kmodel.apply_model, _WRAPPER_FLAG, True)

    return True


def _remove_monkeypatch(unet) -> None:
    """Remove the Forge Classic / Forge Neo wrapper and compiled model cache."""
    kmodel = getattr(unet, "model", None)
    if kmodel is None:
        return

    original_apply_model = getattr(
        kmodel,
        _ORIG_APPLY_KEY,
        None,
    )

    current_apply_model = getattr(
        kmodel,
        "apply_model",
        None,
    )

    if (
        original_apply_model is not None
        and current_apply_model is not None
        and getattr(current_apply_model, _WRAPPER_FLAG, False)
    ):
        kmodel.apply_model = original_apply_model

    for attr in (
        _ORIG_APPLY_KEY,
        _PRESET_KEY,
        _COMPILED_MODEL_KEY,
    ):
        try:
            if hasattr(kmodel, attr):
                delattr(kmodel, attr)
        except Exception:
            logger.debug(
                "[TorchCompile] Failed to remove KModel attribute %s",
                attr,
                exc_info=True,
            )


def _monkeypatch_current_preset(unet):
    kmodel = getattr(unet, "model", None)
    if kmodel is None:
        return None

    if getattr(kmodel, _ORIG_APPLY_KEY, None) is None:
        return None

    return getattr(kmodel, _PRESET_KEY, None)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def remove_compile(unet) -> None:
    """Remove any compile wrapper installed by this extension."""
    strategy = _detect_strategy()

    if strategy == "reforge":
        _remove_reforge(unet)
    elif strategy == "monkeypatch":
        _remove_monkeypatch(unet)


def apply_compile(unet, preset: str) -> None:
    """
    Apply a fixed-shape Torch Compile preset to the supplied UNet.

    Automatic:
        Leave the current compile state unchanged.

    Disable:
        Remove the wrapper installed by this extension.

    Other presets:
        Use dynamic=False and fullgraph=False. CUDA Graph presets are blocked
        when --cuda-malloc is active.
    """
    if preset == "Automatic":
        return

    strategy = _detect_strategy()

    if strategy == "unknown":
        logger.warning(
            "[TorchCompile] Unsupported backend. reForge, Forge Classic, "
            "or Forge Neo is required."
        )
        return

    if preset == "Disable":
        remove_compile(unet)
        logger.info("[TorchCompile] disabled")
        return

    if preset not in PRESETS:
        logger.warning(
            "[TorchCompile] Unknown preset %r; skipping.",
            preset,
        )
        return

    if not TRITON_AVAILABLE:
        logger.warning(
            "[TorchCompile] Triton is not installed. The Inductor backend "
            "cannot compile the model."
        )
        return

    if preset in _CUDA_GRAPH_PRESETS and _cuda_malloc_enabled():
        logger.error(
            "[TorchCompile] %s uses CUDA Graphs and cannot be used with "
            "--cuda-malloc. Select a No CUDA Graph preset.",
            preset,
        )
        return

    try:
        config = build_compile_config(preset)
    except ValueError:
        logger.warning(
            "[TorchCompile] Unknown preset %r; skipping.",
            preset,
        )
        return

    _configure_dynamo()

    if (
        strategy == "monkeypatch"
        and _monkeypatch_current_preset(unet) == preset
    ):
        return

    remove_compile(unet)

    try:
        if strategy == "reforge":
            success = _apply_reforge(
                unet,
                preset,
                config,
            )
        else:
            success = _apply_monkeypatch(
                unet,
                preset,
                config,
            )
    except Exception:
        logger.exception(
            "[TorchCompile] Failed to apply preset %s.",
            preset,
        )
        success = False

    if success:
        logger.info(
            "[TorchCompile] Model configured (%s, %s backend).",
            preset,
            strategy,
        )
    else:
        logger.error(
            "[TorchCompile] Failed to configure model (%s).",
            preset,
        )
