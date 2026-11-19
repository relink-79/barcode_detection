# Grounding DINO video barcode detection

This folder runs Grounding DINO on a video, draws barcode-like candidate boxes, and saves timing data for each inference stage. Grounding DINO localizes image regions from a text prompt; it does not decode barcode contents.

## Requirements

- Windows; an NVIDIA GPU and a CUDA-enabled PyTorch build for GPU execution
- Python 3.12 (the locally verified environment)
- Internet access on the first run to download the model from Hugging Face

The model weights are cached by Transformers and are intentionally not stored in this repository.

## Install and run

From the repository root:

```powershell
py -3.12 -m venv .venv-dino
# Install PyTorch first as explained below, then install the detector dependencies.
.\.venv-dino\Scripts\python.exe -m pip install -r .\grounding_dino\requirements.txt
.\.venv-dino\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
.\.venv-dino\Scripts\python.exe .\grounding_dino\detect_video.py --video "video/연속촬영.mp4"
```

Before installing the requirements, use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) with `.\.venv-dino\Scripts\python.exe -m pip` to install the CPU or CUDA build for your machine. For the commands below, `python` refers to this environment's interpreter.

The default model is `IDEA-Research/grounding-dino-tiny`. To use the larger model, pass `--model-id IDEA-Research/grounding-dino-base`. Use `--device cpu` only when CUDA is unavailable.

## Options

```powershell
.\.venv-dino\Scripts\python.exe .\grounding_dino\detect_video.py `
  --video "C:\path\to\input.mp4" `
  --prompt "a barcode on a book spine" `
  --roi 800 0 1600 1080 `
  --stride 1
```

- `--roi X1 Y1 X2 Y2` limits inference to a region in source-frame pixels. Omit it to use the full frame.
- `--stride N` runs inference on every Nth frame while preserving the source video frame rate in the output.
- `--box-threshold` and `--text-threshold` control the Grounding DINO candidate thresholds.
- `--min-aspect`, `--min-width-px`, `--min-height-px`, and `--max-area-fraction` filter boxes by shape and frame area. Adjust these for vertical or small barcodes.
- `--output-video` and `--output-json` set output paths. Defaults are written under `grounding_dino/outputs/`.

The annotated video is encoded as H.264. The JSON includes the boxes, device, throughput, and mean/median/p95 time for preprocessing, transfer, model forward, and postprocessing.

## Profile CPU and GPU work

`profile_video.py` runs one warmed-up frame through PyTorch Profiler and exports a Chrome trace. It reports tensor placement and the largest CPU and CUDA operators.

```powershell
.\.venv-dino\Scripts\python.exe .\grounding_dino\profile_video.py `
  --video "C:\path\to\input.mp4" `
  --model "C:\path\to\grounding-dino-tiny" `
  --local-files-only `
  --frame-index 100 `
  --roi 800 0 1600 1080
```

Omit `--model` and `--local-files-only` to load the default model ID from Hugging Face.

Open the generated `grounding_dino/outputs/grounding_dino_cpu_cuda_trace.json` in `chrome://tracing` or Perfetto. The trace adds profiling overhead; use the normal detector's timing report for FPS. Video decoding, color conversion, and Transformers preprocessing are CPU work; the model's tensor operations run on CUDA when the parameters and inputs are on `cuda`. Postprocessing can mix Python/CPU work with tensor operations, and converting boxes to Python values can synchronize GPU results back to the CPU.

The accompanying summary JSON reports CPU/GPU tensor sizes, model parameter memory, and PyTorch CUDA allocator peak usage. These allocation figures show live/reserved VRAM, not GPU DRAM read/write bandwidth; use NVIDIA Nsight Compute for per-kernel bandwidth and cache counters.
