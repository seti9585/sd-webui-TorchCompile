"""
sd-webui-TorchCompile - Torch Compile for Forge-derived WebUIs
==============================================================

Location:
    extensions/sd-webui-TorchCompile/scripts/sd_webui_torchcompile.py

This file contains only the Gradio UI, script lifecycle integration, and
XYZ Grid support. Compile algorithms and backend handling live in:

    sd_webui_torchcompile/core.py

Supported backends:
    - reForge
    - Forge Classic
    - Forge Neo

The extension is intentionally optimized for fixed Resolution and Batch Size 1
workloads. Use Batch Count when generating multiple images.
"""

import logging
import os
import sys
import traceback
from functools import partial
from typing import Any

import gradio as gr
from modules import script_callbacks, scripts

# ---------------------------------------------------------------------------
# Extension import path
# ---------------------------------------------------------------------------

_EXT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

if _EXT_ROOT not in sys.path:
    sys.path.insert(0, _EXT_ROOT)

from sd_webui_torchcompile import PRESETS, TRITON_AVAILABLE, apply_compile

logger = logging.getLogger(__name__)


def _has_forge_backend(p) -> bool:
    """Return True when the processing object exposes Forge UNet objects."""
    try:
        return (
            hasattr(p, "sd_model")
            and hasattr(p.sd_model, "forge_objects")
            and hasattr(p.sd_model.forge_objects, "unet")
        )
    except Exception:
        return False


class TorchCompileScript(scripts.Script):
    """
    Torch Compile Integrated.

    sorting_priority is used by ScriptRunner.setup_ui_for_section() to order
    the accordion in the UI. It does not control the callback execution order
    of process_batch, which is resolved by script_callbacks.sort_callbacks()
    from extension metadata order instructions and user callback priorities.
    The high value here is therefore an intentional UI placement choice only,
    and this extension makes no assumption about running after other
    extensions have finished configuring the UNet.
    """

    sorting_priority = 99999

    def __init__(self):
        self.preset = "Automatic"

    def title(self) -> str:
        return "Torch Compile Integrated"

    def show(self, is_img2img: bool):
        return scripts.AlwaysVisible

    def ui(self, is_img2img: bool):
        with gr.Accordion(
            open=False,
            label=self.title(),
        ):
            preset = gr.Dropdown(
                label="Preset",
                value="Automatic",
                choices=list(PRESETS),
                info='"Automatic" maintains the current compile status',
            )

            gr.Markdown(
                r"""
**torch.compile** optimization for fixed Resolution and Batch Size 1.

Use **Batch Count** when generating multiple images.

- **Fast:** Shorter compile time. Fixed shape. CUDA Graph disabled.
- **Max Autotune:** Kernel autotuning with CUDA Graph enabled. Does not work with `--cuda-malloc`.
- **Max Autotune No CUDA Graph:** Kernel autotuning without CUDA Graph. Recommended with `--cuda-malloc`.
- **Max Performance:** Max Autotune plus shape padding and epilogue fusion. Experimental. Does not work with `--cuda-malloc`.
- **Max Performance No CUDA Graph:** Max Performance without CUDA Graph. Experimental and compatible with `--cuda-malloc`.

Changing Resolution or Batch Size can require recompilation because all
performance presets use fixed shapes.
                """
            )

            if not TRITON_AVAILABLE:
                gr.HTML(
                    "<p style='color:#c0392b;font-size:0.9em;'>"
                    "Triton is not installed. The Inductor backend cannot "
                    "compile the model. Install the Triton package required "
                    "by your WebUI environment."
                    "</p>"
                )

        return [preset]

    def process_batch(self, p, *args, **kwargs):
        try:
            if len(args) >= 1:
                self.preset = str(args[0])
            else:
                logger.warning(
                    "[TorchCompile] process_batch received no preset."
                )
                return

            xyz = getattr(
                p,
                "_torchcompile_xyz",
                {},
            )

            if "preset" in xyz:
                self.preset = str(
                    xyz["preset"]
                )

            if self.preset == "Automatic":
                return

            if not _has_forge_backend(p):
                logger.warning(
                    "[sd-webui-TorchCompile] A Forge-derived backend is "
                    "required. Supported backends are reForge, Forge Classic, "
                    "and Forge Neo."
                )
                return

            unet = p.sd_model.forge_objects.unet

            apply_compile(
                unet,
                self.preset,
            )

            p.sd_model.forge_objects.unet = unet

            if self.preset not in (
                "Automatic",
                "Disable",
            ):
                p.extra_generation_params.update(
                    {
                        "torch_compile": self.preset,
                    }
                )

        except Exception:
            logger.error(
                "[TorchCompile] process_batch failed:\n%s",
                traceback.format_exc(),
            )


# ---------------------------------------------------------------------------
# XYZ Grid support
# ---------------------------------------------------------------------------

def _set_xyz_value(
    p,
    x: Any,
    xs: Any,
    *,
    field: str,
) -> None:
    try:
        if not hasattr(
            p,
            "_torchcompile_xyz",
        ):
            p._torchcompile_xyz = {}

        p._torchcompile_xyz[field] = x
    except Exception:
        logger.error(
            "[TorchCompile] Failed to set XYZ Grid value:\n%s",
            traceback.format_exc(),
        )


def _register_xyz_axes() -> None:
    xyz_grid = None

    for script in scripts.scripts_data:
        try:
            if script.script_class.__module__ == "xyz_grid.py":
                xyz_grid = script.module
                break
        except Exception:
            continue

    if xyz_grid is None:
        return

    try:
        if any(
            option.label.startswith("(Torch Compile)")
            for option in xyz_grid.axis_options
        ):
            return

        xyz_grid.axis_options.extend(
            [
                xyz_grid.AxisOption(
                    "(Torch Compile) Preset",
                    str,
                    partial(
                        _set_xyz_value,
                        field="preset",
                    ),
                    choices=lambda: list(PRESETS),
                ),
            ]
        )
    except Exception:
        logger.error(
            "[TorchCompile] XYZ Grid registration failed:\n%s",
            traceback.format_exc(),
        )


def _on_before_ui() -> None:
    try:
        _register_xyz_axes()
    except Exception:
        logger.error(
            "[TorchCompile] on_before_ui failed:\n%s",
            traceback.format_exc(),
        )


script_callbacks.on_before_ui(_on_before_ui)
