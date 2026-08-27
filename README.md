# sd-webui-TorchCompile

A standalone preset-driven `torch.compile` extension for Forge-derived WebUIs.

This release package contains the implementation prepared for reForge and
Forge Classic / Forge Neo compatibility.

## Included presets

- Automatic
- Disable
- Fast
- Max Autotune
- Max Autotune No CUDA Graph
- Max Performance
- Max Performance No CUDA Graph

## Debug

Set the following environment variable before starting the WebUI to enable
TorchDynamo recompilation diagnostics:

`SD_WEBUI_SETI_DEBUG=1`

The full bilingual README will be prepared separately before the public
release.
