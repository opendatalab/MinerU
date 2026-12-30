# Tiers and Runtimes

Tiers express parsing quality and cost. Small-model backends and VLM engines are configured independently; they are not tier names.

When upgrading to 4.5, [download the small models for your backend](model_source.md#offline-models). If you are upgrading from 4.0.x, also see the [4.1 migration guide](../reference/migration_4_1.md).

| Tier | Purpose | Local execution |
| --- | --- | --- |
| `flash` | Fast previews, indexing, native documents | Native PDF text / document parsing; Flash OCR for scans and images |
| `basic` | OCR, formulas, and tables | ONNX or Torch small models; no local VLM required |
| `standard` | Complex layouts and high-quality parsing | Small models + VLM |
| `advanced` | More demanding quality requirements | Standard models and runtime, with more inference computation |

Flash TXT reads a native layout confidence score per page from DocVortex. MinerU runs PP-DocLayoutV4 when the score is below 1 and strictly below `flash.layout_confidence_threshold`. The default is `0.90`. Set `MINERU_FLASH_LAYOUT_CONFIDENCE_THRESHOLD` in the parsing process to override it with a value from 0 to 1. Selected pages use PP regions, types, and reading order filled with native PDF content. Pages with failed inference keep their native layout. Documents with no selected pages and DocVortex versions without confidence scores use native layout throughout.

## Supported input formats {#supported-formats}

PDFs and images support all four tiers. Only PDFs support page ranges. OFD and other native documents use local Flash for whole-document parsing. For those formats, pass `tier="flash"` explicitly in the local Python SDK. The document library can index and read plain text directly without parsing it.

| Document family | File extensions |
| --- | --- |
| PDF/OFD | `.pdf`, `.ofd` |
| Images | `.jpg`, `.jpeg`, `.png`, `.webp`, `.gif`, `.bmp`, `.tif`, `.tiff`, `.jp2` |
| Word & rich text | `.doc`, `.docx`, `.rtf` |
| Presentations | `.ppt`, `.pptx` |
| Spreadsheets | `.xls`, `.xlsx`, `.csv`, `.tsv` |
| [WPS Office](#native-document-inputs) | `.wps`, `.et`, `.dps` |
| OpenDocument | `.odt`, `.ods`, `.odp` |
| [Apple iWork](#native-document-inputs) | `.pages`, `.numbers`, `.key` |
| [LaTeX source](#native-document-inputs) | `.tex`, `.latex` |
| E-books | `.epub` |
| Web documents | `.html`, `.htm`, `.shtml`, `.mhtml`, `.mht` |

Web documents include HTML pages and MHTML web archives. To parse a saved web archive, run the following command.

```bash
mineru-kit parse saved-page.mhtml -o saved-page.md --tier flash
```

## Native document inputs

- **WPS Office** inputs include modern Writer (`.wps`), Spreadsheets (`.et`), and Presentation (`.dps`) files. Run `mineru-kit parse budget.et -o budget.md --tier flash` without first saving the file as an Excel workbook. Use unencrypted files compatible with Microsoft Office. Early proprietary formats are unsupported. Some WPS-specific objects may be omitted or appear as preview images. Flash selects the reader based on file content. The original extension is stored in `extensions.source_file_suffix`, while `metadata.file_suffix` reports `doc/docx`, `xls/xlsx`, or `ppt/pptx`, respectively.
- **Apple iWork** accepts modern, unencrypted single files (`.pages`, `.numbers`, `.key`). Save directory packages as single files in iWork first. Pages uses logical pages. Numbers reads stored values and creates a page per visible sheet. Keynote skips hidden slides and retains presenter notes.
- **LaTeX** accepts a single UTF-8 source file (`.tex` or `.latex`) up to 8 MiB as one logical page. Flash reads sections, math, and simple tables and expands supported math macros without running TeX or loading external files. Formulas and complex structures that cannot be converted reliably may remain as source text. JSON stores only the resulting formulas. LaTeX export uses them directly without restoring removed labels or previous equation environments.
- **Word comments** appear as superscript links such as `[C1]` in DOC and DOCX text. Follow a link to the comment and replies at the end of that logical page. Anchored paragraphs and headings support return links. DOCX exports use linked notes that cannot be edited as Word comments.

**Check presenter notes and comments before sharing.** Exports include comment text and authors, even for resolved comments. Doclib keeps existing caches. Run `mineru parse report.docx --force` to refresh Word comments and the search index. Existing TeX indexes update on the next successful parse.

## Default selection

- `mineru-kit parse` and local Python `parse()` default to Standard for PDFs.
- After discovering service capabilities, the document library prefers Standard, then Basic for PDF/images. If neither is available, it returns `quality_tier_unavailable` rather than silently choosing Flash or uploading to the official service.
- Tasks and Gradio share the Standard → Basic → Flash → Advanced preference, selecting Advanced automatically only when it is the sole available tier. Advanced shares models with Standard rather than downloading separate Advanced weights; the service must enable Advanced to accept corresponding PDF/image requests.
- Library `read` consumes cached results without starting a new parse. Without an explicit tier, it prefers cached Advanced, Standard, then Basic results.

The API startup `--tier` is a ceiling including itself and lower tiers; `--tier standard` does not enable Advanced. Omission or `--tier auto` recommends a ceiling from the effective backend and hardware, potentially calibrating ONNX at startup. HTTP requests without a tier choose Standard → Basic → Flash → Advanced. Native documents always use Flash, independently of the enabled PDF/image tiers. See [Tasks](tasks.md) for the full rules.

## Backends and engines

| Environment | Automatic small models | Automatic VLM |
| --- | --- | --- |
| Apple Silicon / MPS | Torch / MPS | llama.cpp / Metal |
| Windows x64, base package | ONNX / GPU (DirectML, WebGPU) or CPU when no Torch accelerator runtime is available | llama.cpp |
| Linux x86_64 or aarch64, base package | ONNX / WebGPU or CPU when no Torch accelerator runtime is available | llama.cpp |
| Linux, accelerator and `full` | Torch | vLLM, otherwise installed LMDeploy |
| Windows, accelerator and `full` | Torch | LMDeploy |
| CPU environment | ONNX / CPU | llama.cpp |

Automatic selection uses installed dependencies and available devices. An explicit choice with missing dependencies fails instead of silently selecting another backend. `model.onnx_device=auto|cpu|gpu` controls ONNX device selection. `MINERU_MODEL_ONNX_DEVICE` overrides file configuration without persisting the override.

On Linux and Windows, when small models use ONNX, llama.cpp follows the ONNX CPU/GPU decision by default and selects the specific GPU through its native runtime. Explicit llama.cpp device settings take precedence.

The MinerU 4.5 base package installs `onnxruntime-windowsml` on Windows x64 and `onnxruntime` on other platforms. All platforms also install the `onnxruntime-ep-webgpu` plugin. Windows still uses DirectML to select the GPU. On Linux, WebGPU runs through Vulkan.

In automatic mode, ONNX prefers confirmed, compatible discrete GPUs. MinerU calibrates integrated or unclassified GPUs as needed and selects the CPU if performance gains are too small or execution is unreliable. On Linux, MinerU uses the CPU for Intel GPUs with Xe-LP, older, or unrecognized architectures even when you specify `gpu`. MinerU logs the reason when it falls back to the CPU because a GPU is unavailable or fails to initialize.

Valid automatic choices can be saved to configuration. Set `model.onnx_device` back to auto and restart to recalibrate. Hardware changes invalidate old performance evidence; explicit or saved cpu choices are not overwritten when a discrete GPU is later connected. First calibration may download the recognition model; `hardware info` does not trigger it.

If an Intel DirectML session starts slowly during automatic calibration on Windows, MinerU checks which shader cache the worker is reading. If a cache of at least 100 MiB meets the recovery criteria, MinerU renames it to `<original filename>.mineru.bak` in the same directory and retries once. Both attempts share a 15-second budget. Other programs using that cache may need to recompile shaders on their next run.

Both Torch and ONNX select the **body text detector** by device. They use PP-OCRv6 Tiny Det on CPU and Small Det on GPU. Table text detection always uses Small Det. Seal detection uses a dedicated PP-OCRv4 model.

When ONNX selects a GPU on Windows, layout analysis and text recognition use DirectML. The body text, table text, and seal detectors first try WebGPU on the same GPU. If initialization fails, they try DirectML, then CPU. On Linux, all these models use WebGPU for GPU inference.

Both Torch and ONNX use PP-FormulaNet Plus-M Lite by default for **math formula recognition (MFR)**. ONNX processes up to eight formula images per batch. When a GPU is selected, it encodes even partial batches. Decoding runs on the same GPU for NVIDIA and on the CPU for Intel and AMD.

**Table structure models** always run through ONNX Runtime. With either small model backend, UNet, the LynxTSR splitter, and the merge head prefer the CUDA execution provider when the installed runtime can load it. All three CUDA sessions disable TF32. Torch is optional. Set `MINERU_TABLE_DEVICE=cpu` to skip CUDA for tables. The ONNX backend also respects `model.onnx_device=cpu`.

Without CUDA, the merge head runs on the CPU. The backend determines where UNet and the LynxTSR splitter run.

- ONNX keeps the existing DirectML, WebGPU, or CPU selection.
- On Apple Silicon with Torch MPS for table OCR, `MINERU_TABLE_DEVICE=auto` prefers WebGPU and falls back to the CPU if WebGPU is unavailable. Other Torch configurations use the CPU.

Grid decoding always runs on the CPU. For device selection and fallback details, see [ONNX model presets (in Chinese)](../../next/onnx-device.md#model-presets).

Intel XPU is excluded from automatic LMDeploy selection. Linux prefers an installed XPU-compatible vLLM and otherwise falls back to llama.cpp; Windows uses llama.cpp.

```yaml
model:
  small_backend: auto
  onnx_device: auto
  vlm:
    engine: auto
```

`small_backend` accepts `auto/onnx/torch`; `engine` accepts `auto/llama-cpp/vllm/lmdeploy/mlx`. macOS defaults to llama.cpp.

```bash
mineru-kit hardware detect --json
mineru-kit hardware info --json
```

detect shares API startup recommendations and may perform applicable ONNX calibration. info reads hardware, installed runtimes, effective configuration, and calibration records without benchmarking, downloading weights, or writing configuration.

Automatic API/WebUI tiers use the small-model backend’s device decision: GPU enables all four tiers; CPU with at least 12 available logical cores enables up to Standard, 4–11 cores up to Basic, and fewer than 4 cores only Flash. Recommendations add no separate memory probe. On Windows/Linux, ONNX auto selection uses a discrete GPU only when its total memory rounds to at least 6 GB (`1024³` bytes per GB); insufficient or unavailable capacity selects CPU without calibration. Multiple cards of the same model use the smallest capacity. Configured `cpu/gpu` preferences and Torch selection retain their existing behavior. Standard is the default request tier when available; CPU does not automatically enable Advanced. An explicit startup ceiling bypasses automatic recommendation.

## Resources and platform boundaries

Native text parsing needs no inference models. Basic can run on CPU. Standard / Advanced speed and memory depend on the VLM engine, input size, and concurrency. Plan for at least 16 GB of system memory for higher-throughput local deployment. NVIDIA deployments also need an engine-supported GPU, driver, and sufficient free VRAM; 8 GB is only a planning starting point, not a guarantee for every workload.

Basic PDF processing (both OCR and native text/TXT modes) groups pages into windows. By default, MinerU can process two windows at once on NVIDIA or AMD GPUs on Windows or Linux, or with Torch MPS on macOS. MinerU processes one window at a time when available memory is low. MPS requires at least 16 GiB of unified memory for two windows. CPU processing does not use parallel windows. Set `MINERU_MAX_CONCURRENT_WINDOWS=1` to disable parallel windows. See the [CLI guide](cli_tools.md) for details.

For Apple Silicon, at least 16 GB of unified memory and a direct macOS installation are recommended. The ONNX backend supports compatible Intel, AMD, and NVIDIA GPUs on Windows and Linux. Legacy vendor-accelerator guides apply to [MinerU <4](compatibility.md).

See [extension modules](../quick_start/extension_modules.md) for installation and [Model Source](model_source.md) for downloads and configuration.
