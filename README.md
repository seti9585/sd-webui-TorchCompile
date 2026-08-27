# sd-webui-TorchCompile

**EN** | [日本語](#日本語)

Standalone `torch.compile` extension for Forge-derived Stable Diffusion WebUIs.

This extension brings Forge Neo's built-in **Torch Compile Integrated** functionality to a standalone extension, while keeping compatibility with reForge and Forge Classic. The public presets are simplified for fixed-resolution, Batch Size 1 workflows and separate CUDA Graph presets from `--cuda-malloc` compatible presets.

Upstream implementation: [Haoming02/sd-webui-forge-classic — `sd_forge_compile`](https://github.com/Haoming02/sd-webui-forge-classic/blob/neo/extensions-builtin/sd_forge_compile/scripts/compile.py)

> Forge Neo already includes Torch Compile Integrated. Do not enable both the built-in panel and this extension at the same time.

---

## Installation

**Extensions → Install from URL:**

```text
https://github.com/seti9585/sd-webui-TorchCompile
```

Restart the WebUI after installation.

---

## Supported WebUIs

| WebUI | Support | Integration method |
| --- | --- | --- |
| reForge | Yes | Native `ldm_patched.helpers.torch_compile` wrapper |
| Forge Classic | Yes | `KModel.apply_model` wrapper |
| Forge Neo | Yes | `KModel.apply_model` wrapper |
| AUTOMATIC1111 | No | Forge backend is required |

The extension detects the available backend automatically.

On reForge, the native compile wrapper is used instead of replacing the diffusion model permanently. On Forge Classic / Forge Neo, the extension temporarily swaps in the compiled diffusion model only while `apply_model()` is running, then restores the original model afterward.

---

## Requirements

- A PyTorch build with `torch.compile`
- NVIDIA CUDA environment supported by the WebUI
- Triton available to PyTorch Inductor

On Windows, Forge-derived WebUIs commonly use **triton-windows**. The Python import remains `import triton`, so the extension detects it normally.

This repository intentionally does not pin or install Triton automatically because the appropriate Triton package and version depend on the WebUI, PyTorch, CUDA, and platform combination.

---

## Design target

This extension is intentionally optimized for:

- fixed Resolution during a generation run
- **Batch Size 1**
- multiple images through Batch Count
- Stable Diffusion / Forge inference workloads where recompilation on shape changes is acceptable

Dynamic-shape presets are intentionally not exposed.

All performance presets use:

- `backend="inductor"`
- `dynamic=False`
- `fullgraph=False`

`fullgraph=False` is kept for compatibility with Forge / reForge model patches, extension hooks, attention replacements, LoRA and related runtime modifications.

---

## Presets

| Preset | CUDA Graph | `--cuda-malloc` | Main options | Intended use |
| --- | --- | --- | --- | --- |
| **Automatic** | — | Yes | Keeps current state | Leave the current compile state unchanged |
| **Disable** | — | Yes | Removes this extension's compile wrapper | Turn Torch Compile off |
| **Fast** | No | Yes | `guard_filter_fn` | Shorter compile time, fixed-shape use |
| **Max Autotune** | Yes | No | `max_autotune`, coordinate-descent tuning | Runtime performance with CUDA Graphs |
| **Max Autotune No CUDA Graph** | No | Yes | `max_autotune`, coordinate-descent tuning | Autotuning without CUDA Graphs |
| **Max Performance** | Yes | No | Max Autotune + `shape_padding` + `epilogue_fusion` | More aggressive performance tuning |
| **Max Performance No CUDA Graph** | No | Yes | Max Performance without CUDA Graphs | Aggressive tuning with `--cuda-malloc` compatibility |

### Automatic

Does not apply or remove a compile wrapper. The current state is left unchanged.

### Disable

Removes the compile wrapper installed by this extension and clears the Forge Classic / Forge Neo compiled-model cache.

### Fast

Uses the same basic fixed-shape strategy as Forge Neo's `guard_filter_fn` preset, but exposes it under a user-facing name.

The compile configuration is intentionally minimal. It keeps `dynamic=False`, avoids CUDA Graphs, and applies the `transformer_options` guard filter described below.

### Max Autotune

Enables Inductor autotuning and coordinate-descent tuning, together with CUDA Graphs.

This preset is blocked when Forge is started with `--cuda-malloc`.

### Max Autotune No CUDA Graph

Uses the same autotuning strategy without enabling CUDA Graphs.

This is the recommended Max Autotune variant when `--cuda-malloc` is enabled.

Unlike Forge Neo's current built-in `max-autotune-no-cudagraphs` preset, this extension keeps `dynamic=False` because the public preset set is designed specifically for fixed-shape Batch Size 1 workloads.

### Max Performance

Adds the following PyTorch Inductor options on top of Max Autotune:

- `shape_padding`
- `epilogue_fusion`

`shape_padding` may improve GPU matrix-kernel alignment, particularly for Tensor Core workloads. `epilogue_fusion` allows compatible pointwise operations to be fused into autotuned templates.

These options are performance experiments, not a guarantee that this preset will always outperform Max Autotune. Results depend on GPU architecture, PyTorch, Triton, CUDA, model, resolution, and generated graph structure.

This preset uses CUDA Graphs and is therefore blocked with `--cuda-malloc`.

### Max Performance No CUDA Graph

The same aggressive Inductor tuning as Max Performance, but without CUDA Graphs.

Use this variant when `--cuda-malloc` is enabled or when CUDA Graph compatibility is uncertain.

---

## `guard_filter_fn`

Forge-derived WebUIs can modify `transformer_options` while the actual diffusion tensor shapes remain unchanged. Those changes can create Dynamo guards that cause recompilation even when recompiling the diffusion graph is not useful.

This extension provides a guard filter that ignores guards whose entry name contains:

```text
transformer_options
```

The filter is applied to **Fast**, **Max Autotune**, and both **Max Performance** families.

`guard_filter_fn` is a special `torch.compile` option. It is not an ordinary `torch._inductor.list_options()` key, so the compatibility sanitizer preserves it separately instead of incorrectly discarding it.

> PyTorch documents `guard_filter_fn` as an unsafe API without backward-compatibility guarantees for guard data structures. The extension therefore treats it as a compatibility-sensitive feature and keeps the implementation defensive.

---

## `--cuda-malloc`

Forge's `--cuda-malloc` enables the CUDA asynchronous allocator.

This extension blocks the presets that explicitly enable CUDA Graphs:

- **Max Autotune**
- **Max Performance**

When `--cuda-malloc` is active, use:

- **Fast**
- **Max Autotune No CUDA Graph**
- **Max Performance No CUDA Graph**

The restriction is intentionally handled at the preset level rather than attempting to modify the allocator or PyTorch CUDA Graph internals.

---

## SageAttention

SageAttention can be used together with this extension.

The upstream SageAttention project documents support for `torch.compile` in **non-CUDA-Graph** mode and uses non-fullgraph compilation for compatibility. For a Forge / reForge setup using SageAttention, the safer presets are therefore:

- **Fast**
- **Max Autotune No CUDA Graph**
- **Max Performance No CUDA Graph**

This also matches the required choice when `--cuda-malloc` is enabled.

GPU-generation compatibility of SageAttention itself is separate from this extension. The upstream project currently lists optimized kernels for Ampere, Ada and Hopper GPUs.

---

## Ampere and Ada GPUs

The guard filtering and preset-selection logic is not tied to a specific NVIDIA GPU generation.

The primary release targets are:

- **Ampere** — including RTX 30-series and RTX A4000-class GPUs
- **Ada Lovelace** — including RTX 40-series GPUs

Performance can differ substantially between architectures because Inductor/Triton kernel selection, Tensor Core behavior, CUDA Graph overhead, `shape_padding`, `epilogue_fusion`, and autotuning results depend on the environment.

For this reason, **Max Performance is not documented as universally faster than Max Autotune**.

---

## Compile cache behavior

### reForge

The extension delegates compilation to reForge's native `ldm_patched.helpers.torch_compile` wrapper.

### Forge Classic / Forge Neo

The compiled diffusion model is created lazily on first use and cached on the active `KModel`.

During each `apply_model()` call:

1. the current original diffusion model is obtained;
2. the compiled model is temporarily installed;
3. the original `apply_model()` runs;
4. the original diffusion model is restored in `finally`.

Changing the selected preset removes the previous wrapper and compiled-model cache before installing the new configuration.

---

## Resolution changes and recompilation

All performance presets use `dynamic=False`.

Changing tensor shapes, including resolution and potentially other model-input dimensions, can therefore trigger a new Dynamo compilation.

This behavior is intentional. The extension does not attempt to support arbitrary dynamic resolutions under one compiled graph.

---

## Debug output

Set the shared extension debug environment variable before starting the WebUI:

```text
SD_WEBUI_SETI_DEBUG=1
```

When enabled, the extension asks PyTorch to emit Dynamo recompilation diagnostics:

- recompilation events
- recompilation reasons
- verbose guard failures

The extension also increases Dynamo's cache-size limit to 256 and enables `suppress_errors` so unsupported compile paths can fall back instead of terminating the entire generation.

### What to look for

A recompilation does **not** automatically mean the guard filter failed. Legitimate recompilation can still occur because of resolution, tensor shape, dtype, device state, Python state, or other guards.

The useful check is whether a reported failed guard is specifically caused by `transformer_options`. Those guards are the ones this extension is designed to filter.

Unset the variable or set it to an empty value to disable the diagnostic mode.

---

## Tested environment

Current release validation has been performed primarily on reForge with:

- Windows
- Python 3.12
- PyTorch 2.11 + CUDA 12.8 build
- NVIDIA GeForce RTX 4080 SUPER 16 GB
- `--cuda-malloc`
- `--cuda-stream`
- SageAttention enabled
- fixed-resolution, Batch Size 1 generation

Forge Neo compatibility is an implementation target derived from its built-in Torch Compile code path, but performance and extension-stack behavior should still be validated on the user's actual environment.

Ampere is an intended release target. Performance characteristics remain environment-dependent.

---

## Notes

- The first generation after compilation is expected to be slower.
- Autotune presets can take considerably longer on the first compile.
- Changing preset clears the Forge Classic / Forge Neo compiled-model cache.
- Changing resolution can cause recompilation.
- Triton / triton-windows compatibility depends on the installed PyTorch and CUDA environment.
- Unsupported Inductor options are removed when the installed PyTorch exposes option discovery.
- If compilation fails, the extension logs the error and falls back to the original model where possible.
- Do not enable this extension together with Forge Neo's built-in Torch Compile Integrated panel.

---

# 日本語

**[English](#sd-webui-torchcompile)** | 日本語

Forge 系 Stable Diffusion WebUI 向けの、独立した `torch.compile` 拡張機能です。

Forge Neo に組み込まれている **Torch Compile Integrated** を基礎として、reForge・Forge Classic・Forge Neo で共通して使用できる独立拡張機能として構成しています。公開プリセットは固定解像度・Batch Size 1 の運用を前提に整理し、CUDA Graph を使用するプリセットと `--cuda-malloc` 互換プリセットを明確に分離しています。

上流実装: [Haoming02/sd-webui-forge-classic — `sd_forge_compile`](https://github.com/Haoming02/sd-webui-forge-classic/blob/neo/extensions-builtin/sd_forge_compile/scripts/compile.py)

> Forge Neo には Torch Compile Integrated が既に組み込まれています。ビルトイン版と本拡張機能を同時に有効化しないでください。

---

## インストール

**Extensions → Install from URL:**

```text
https://github.com/seti9585/sd-webui-TorchCompile
```

インストール後に WebUI を再起動してください。

---

## 対応 WebUI

| WebUI | 対応 | 組み込み方式 |
| --- | --- | --- |
| reForge | 対応 | `ldm_patched.helpers.torch_compile` のネイティブラッパー |
| Forge Classic | 対応 | `KModel.apply_model` ラッパー |
| Forge Neo | 対応 | `KModel.apply_model` ラッパー |
| AUTOMATIC1111 | 非対応 | Forge バックエンドが必要 |

利用可能なバックエンドは自動検出されます。

reForge では拡散モデルを恒久的に置き換えず、reForge 本体のネイティブ compile wrapper を使用します。Forge Classic / Forge Neo では `apply_model()` の実行中だけコンパイル済み拡散モデルへ一時的に差し替え、終了後に元のモデルを復元します。

---

## 必要環境

- `torch.compile` を利用できる PyTorch
- WebUI が対応する NVIDIA CUDA 環境
- PyTorch Inductor から利用できる Triton

Windows の Forge 系 WebUI では **triton-windows** が一般的に使用されます。Python からの import 名は `triton` のままなので、本拡張機能からも通常どおり検出できます。

適切な Triton パッケージとバージョンは WebUI・PyTorch・CUDA・OS の組み合わせによって異なるため、本リポジトリから Triton を固定バージョンで自動導入することはしません。

---

## 設計対象

本拡張機能は意図的に次の運用へ最適化しています。

- 1 回の生成中は解像度を固定
- **Batch Size 1**
- 複数枚生成には Batch Count を使用
- shape が変わった場合の再コンパイルを許容する Stable Diffusion / Forge 推論

dynamic shape 用の公開プリセットは用意していません。

すべての性能プリセットは以下を共通で使用します。

- `backend="inductor"`
- `dynamic=False`
- `fullgraph=False`

`fullgraph=False` は、Forge / reForge のモデルパッチ、拡張機能フック、Attention 差し替え、LoRA などの実行時変更との互換性を優先するためです。

---

## プリセット

| プリセット | CUDA Graph | `--cuda-malloc` | 主なオプション | 用途 |
| --- | --- | --- | --- | --- |
| **Automatic** | — | 対応 | 現在の状態を維持 | compile 状態を変更しない |
| **Disable** | — | 対応 | 本拡張の compile wrapper を解除 | Torch Compile を無効化 |
| **Fast** | なし | 対応 | `guard_filter_fn` | コンパイル時間を抑えた固定 shape 用 |
| **Max Autotune** | あり | 非対応 | `max_autotune`、coordinate-descent tuning | CUDA Graph を含む実行性能重視 |
| **Max Autotune No CUDA Graph** | なし | 対応 | `max_autotune`、coordinate-descent tuning | CUDA Graph なしの autotune |
| **Max Performance** | あり | 非対応 | Max Autotune + `shape_padding` + `epilogue_fusion` | より積極的な性能チューニング |
| **Max Performance No CUDA Graph** | なし | 対応 | Max Performance から CUDA Graph を除外 | `--cuda-malloc` 互換の積極的チューニング |

### Automatic

compile wrapper の適用・解除を行わず、現在の状態をそのまま維持します。

### Disable

本拡張機能が設定した compile wrapper を解除します。Forge Classic / Forge Neo ではコンパイル済みモデルのキャッシュも削除します。

### Fast

Forge Neo の `guard_filter_fn` プリセットと同じ基本的な固定 shape 方針を、利用者向けに分かりやすい名称で公開したものです。

構成を最小限にし、`dynamic=False`、CUDA Graph なし、後述する `transformer_options` 用 guard filter を使用します。

### Max Autotune

Inductor の autotune と coordinate-descent tuning に加えて CUDA Graph を使用します。

Forge を `--cuda-malloc` 付きで起動している場合、このプリセットは使用できません。

### Max Autotune No CUDA Graph

Max Autotune と同じ autotune 方針を使用しつつ、CUDA Graph を有効化しません。

`--cuda-malloc` を使用する場合はこちらを推奨します。

Forge Neo の現行ビルトイン `max-autotune-no-cudagraphs` と異なり、本拡張機能では `dynamic=False` を維持します。公開プリセット全体を固定 shape・Batch Size 1 運用向けに統一しているためです。

### Max Performance

Max Autotune に加えて、次の PyTorch Inductor オプションを有効化します。

- `shape_padding`
- `epilogue_fusion`

`shape_padding` は GPU の行列演算 shape を調整し、特に Tensor Core を利用する処理でメモリアクセスやカーネル形状の適合を改善できる場合があります。`epilogue_fusion` は対応する pointwise 演算を autotune 対象テンプレートへ融合します。

ただし、**Max Performance が常に Max Autotune より速いことを保証するものではありません。** GPU 世代、PyTorch、Triton、CUDA、モデル、解像度、生成される graph によって結果は変化します。

CUDA Graph を使用するため、`--cuda-malloc` では使用できません。

### Max Performance No CUDA Graph

Max Performance と同じ積極的な Inductor チューニングを使用し、CUDA Graph だけを無効化します。

`--cuda-malloc` を使用している場合や、CUDA Graph との互換性が不明な構成ではこちらを使用してください。

---

## `guard_filter_fn`

Forge 系 WebUI は、実際の拡散モデル入力 tensor shape が変化していなくても `transformer_options` を変更する場合があります。この変更が Dynamo guard に含まれると、拡散 graph を作り直す必要がない状況でも再コンパイルが発生することがあります。

本拡張機能では、guard entry 名に次の文字列を含む guard を除外します。

```text
transformer_options
```

この filter は **Fast**、**Max Autotune**、両方の **Max Performance** 系プリセットで使用されます。

`guard_filter_fn` は通常の `torch._inductor.list_options()` のキーではなく、`torch.compile` が扱う特殊な option です。そのため互換性 sanitizer では Inductor option と同じ方法で判定せず、個別に保持します。

> PyTorch は `guard_filter_fn` を unsafe API として文書化しており、guard のデータ型について後方互換性を保証していません。本拡張機能でも互換性に注意が必要な機能として防御的に扱っています。

---

## `--cuda-malloc`

Forge の `--cuda-malloc` は CUDA asynchronous allocator を有効にします。

本拡張機能では CUDA Graph を明示的に使用する以下のプリセットをブロックします。

- **Max Autotune**
- **Max Performance**

`--cuda-malloc` 使用時は次を使用してください。

- **Fast**
- **Max Autotune No CUDA Graph**
- **Max Performance No CUDA Graph**

allocator や PyTorch の CUDA Graph 内部処理を書き換えるのではなく、プリセット単位で安全側に分離する設計です。

---

## SageAttention

SageAttention と本拡張機能は併用できます。

SageAttention の上流リポジトリでは、**CUDA Graph を使用しないモード**での `torch.compile` 対応が明記されており、non-fullgraph compile での互換処理も含まれています。そのため Forge / reForge で SageAttention を使用する場合は、次のプリセットを安全側の選択とします。

- **Fast**
- **Max Autotune No CUDA Graph**
- **Max Performance No CUDA Graph**

これは `--cuda-malloc` 使用時の推奨とも一致します。

SageAttention 自体の GPU 世代対応は本拡張機能とは別です。上流プロジェクトでは現在 Ampere、Ada、Hopper 向け最適化 kernel が案内されています。

---

## Ampere / Ada GPU

guard filtering やプリセット選択のロジック自体は、特定の NVIDIA GPU 世代へ依存しません。

本拡張機能の主要なリリース対象は以下です。

- **Ampere** — RTX 30 系、RTX A4000 系を含む
- **Ada Lovelace** — RTX 40 系を含む

ただし性能は GPU 世代によって大きく変わる可能性があります。Inductor / Triton が生成する kernel、Tensor Core の特性、CUDA Graph のオーバーヘッド、`shape_padding`、`epilogue_fusion`、autotune の選択結果は環境に依存するためです。

そのため **Max Performance が常に Max Autotune より高速であるとは記載していません。**

---

## compile キャッシュの挙動

### reForge

reForge のネイティブ `ldm_patched.helpers.torch_compile` wrapper に compile を委譲します。

### Forge Classic / Forge Neo

コンパイル済み拡散モデルは初回使用時に遅延作成され、現在の `KModel` にキャッシュされます。

各 `apply_model()` では次の順序で処理します。

1. 現在の元の拡散モデルを取得
2. コンパイル済みモデルへ一時的に差し替え
3. 元の `apply_model()` を実行
4. `finally` で元の拡散モデルを復元

プリセットを変更すると、それまでの wrapper とコンパイル済みモデルキャッシュを削除してから新しい構成を適用します。

---

## 解像度変更と再コンパイル

すべての性能プリセットは `dynamic=False` です。

したがって、解像度を含む tensor shape やその他の入力条件が変化すると、Dynamo が新しい graph をコンパイルすることがあります。

これは意図した動作です。本拡張機能は 1 つの compiled graph で任意の動的解像度へ対応することを目的としていません。

---

## デバッグ出力

起動前に共通デバッグ環境変数を設定します。

```text
SD_WEBUI_SETI_DEBUG=1
```

有効時、本拡張機能は PyTorch に Dynamo の再コンパイル診断を出力させます。

- recompilation event
- 再コンパイル理由
- 詳細な guard failure

また Dynamo の cache size limit を 256 に設定し、`suppress_errors` を有効化します。対応できない compile path があった場合に、生成全体を停止させず fallback できるようにするためです。

### 確認すべき内容

再コンパイルが発生しただけでは guard filter の失敗とは判断できません。解像度、tensor shape、dtype、device、Python state などの正当な理由でも再コンパイルは発生します。

確認対象は、failed guard の原因として `transformer_options` が出ているかどうかです。本拡張機能が除外対象としているのはこの guard です。

デバッグを無効化する場合は環境変数を削除するか空にしてください。

---

## 動作確認環境

現在のリリース準備では、主に以下の reForge 環境で実機確認しています。

- Windows
- Python 3.12
- PyTorch 2.11 + CUDA 12.8 build
- NVIDIA GeForce RTX 4080 SUPER 16 GB
- `--cuda-malloc`
- `--cuda-stream`
- SageAttention 有効
- 固定解像度、Batch Size 1

Forge Neo はビルトイン Torch Compile のコード経路を基礎とした実装対象ですが、性能や他拡張機能との組み合わせについては利用者の実環境での検証を前提とします。

Ampere は正式なリリース対象としていますが、性能特性は環境依存です。

---

## 注意事項

- compile 後の初回生成は遅くなります。
- autotune 系プリセットは初回コンパイルにかなり時間がかかる場合があります。
- プリセット変更時は Forge Classic / Forge Neo の compiled-model cache を削除します。
- 解像度変更で再コンパイルが発生する場合があります。
- Triton / triton-windows の互換性は PyTorch・CUDA・WebUI の組み合わせに依存します。
- 利用中の PyTorch が option discovery を提供する場合、未対応の Inductor option は自動的に除外されます。
- compile に失敗した場合はエラーをログへ出し、可能な場合は元のモデルへフォールバックします。
- Forge Neo のビルトイン Torch Compile Integrated と同時に有効化しないでください。

---

## License / ライセンス

This extension is derived from the Forge Neo built-in Torch Compile implementation in `Haoming02/sd-webui-forge-classic`, which is distributed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**.

Accordingly, this extension should be distributed under **AGPL-3.0**.

本拡張機能は、**GNU Affero General Public License v3.0 (AGPL-3.0)** で配布されている `Haoming02/sd-webui-forge-classic` の Forge Neo ビルトイン Torch Compile 実装を基礎として移植・再構成しています。

したがって、本拡張機能も **AGPL-3.0** で配布します。

Copyright (C) 2026 seti9585

---

## Acknowledgements / 謝辞

### Forge Neo

The original WebUI integration and preset-driven Torch Compile panel are based on the Forge Neo built-in implementation by **Haoming02**.

Forge Neo における WebUI 統合およびプリセット式 Torch Compile パネルは **Haoming02** 氏のビルトイン実装を基礎としています。

- [Haoming02/sd-webui-forge-classic](https://github.com/Haoming02/sd-webui-forge-classic)
- [`extensions-builtin/sd_forge_compile/scripts/compile.py`](https://github.com/Haoming02/sd-webui-forge-classic/blob/neo/extensions-builtin/sd_forge_compile/scripts/compile.py)

### ComfyUI

The Forge Neo implementation itself references ComfyUI's Torch Compile node as its upstream source.

Forge Neo 側の実装は、さらに上流として ComfyUI の Torch Compile node を参照しています。

- [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI)
- [`comfy_extras/nodes_torch_compile.py`](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_torch_compile.py)

---

## References / 典拠

### PyTorch

- [`torch.compile`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)
- [PyTorch compiler troubleshooting](https://docs.pytorch.org/docs/stable/torch.compiler_troubleshooting.html)
- [`torch._logging`](https://docs.pytorch.org/docs/stable/logging.html)

The PyTorch documentation is the source for the behavior and status of `max_autotune`, `shape_padding`, `epilogue_fusion`, `triton.cudagraphs`, and `guard_filter_fn`.

PyTorch の各オプション、`max_autotune`、`shape_padding`、`epilogue_fusion`、`triton.cudagraphs`、`guard_filter_fn` の挙動・位置付けは公式 PyTorch ドキュメントを典拠としています。

### SageAttention

- [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention)

SageAttention's official repository documents support for `torch.compile` in non-CUDA-Graph mode and optimized kernels for Ampere, Ada and Hopper.

SageAttention の `torch.compile` non-CUDA-Graph mode 対応、および Ampere / Ada / Hopper 向け kernel 対応については公式リポジトリを典拠としています。
