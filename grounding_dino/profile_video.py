from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import torch
from PIL import Image
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"


def tensor_devices(value: Any) -> list[str]:
    if isinstance(value, torch.Tensor):
        return [str(value.device)]
    if isinstance(value, Mapping):
        return sorted({device for item in value.values() for device in tensor_devices(item)})
    if isinstance(value, (list, tuple)):
        return sorted({device for item in value for device in tensor_devices(item)})
    return []


def tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, Mapping):
        return sum(tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(item) for item in value)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Profile Grounding DINO CPU and CUDA operations on one video frame."
    )
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument(
        "--model",
        default="IDEA-Research/grounding-dino-tiny",
        help="Hugging Face model ID or local model directory.",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--frame-index", type=int, default=100)
    parser.add_argument("--prompt", default="a barcode on a book spine")
    parser.add_argument("--box-threshold", type=float, default=0.20)
    parser.add_argument("--text-threshold", type=float, default=0.15)
    parser.add_argument(
        "--roi",
        nargs=4,
        type=int,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Optional ROI in source-frame pixels.",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()

    if not args.video.is_file():
        raise FileNotFoundError(args.video)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false.")
    device = torch.device(args.device)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trace_path = args.trace or OUTPUT_DIR / "grounding_dino_cpu_cuda_trace.json"
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    # Kineto's Windows trace writer can fail on paths containing non-ASCII
    # characters. Export to an ASCII staging path, then copy with Python.
    export_trace_path = trace_path
    if any(ord(character) > 127 for character in str(trace_path)):
        public_dir = Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / "gdino_profile"
        public_dir.mkdir(parents=True, exist_ok=True)
        export_trace_path = public_dir / f"trace_{uuid.uuid4().hex}.json"

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise OSError(f"Could not open video: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if args.frame_index < 0 or (frame_total and args.frame_index >= frame_total):
        cap.release()
        raise ValueError(f"frame-index must be within [0, {frame_total - 1}].")
    if args.roi and not (
        0 <= args.roi[0] < args.roi[2] <= width
        and 0 <= args.roi[1] < args.roi[3] <= height
    ):
        cap.release()
        raise ValueError(f"ROI {args.roi} is outside {width}x{height}.")

    processor = AutoProcessor.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        args.model,
        use_safetensors=True,
        local_files_only=args.local_files_only,
    ).eval().to(device)

    def run_one_frame(profile_context: Any | None = None) -> dict[str, Any]:
        stage_devices: dict[str, Any] = {}
        stage_memory: dict[str, int] = {}
        with record_function("stage/video_decode_opencv_cpu"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame_index)
            ok, frame = cap.read()
            if not ok:
                raise OSError(f"Could not decode frame {args.frame_index}.")
        stage_devices["decoded_frame"] = "CPU (OpenCV)"
        stage_memory["decoded_frame_cpu_bytes"] = int(frame.nbytes)

        with record_function("stage/image_and_text_preprocess_cpu"):
            if args.roi:
                x1, y1, x2, y2 = args.roi
                frame = frame[y1:y2, x1:x2]
            stage_memory["roi_bgr_frame_cpu_bytes"] = int(frame.nbytes)
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            stage_memory["pil_rgb_image_cpu_bytes"] = image.width * image.height * 3
            inputs = processor(
                images=image,
                text=[[args.prompt]],
                return_tensors="pt",
            )
        stage_devices["processor_output_before_transfer"] = tensor_devices(inputs)
        stage_memory["processor_tensors_cpu_bytes"] = tensor_bytes(inputs)

        with record_function("stage/host_to_device_transfer"):
            inputs = inputs.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        stage_devices["model_inputs"] = tensor_devices(inputs)
        stage_memory["model_input_tensors_device_bytes"] = tensor_bytes(inputs)

        with record_function("stage/model_forward"):
            with torch.inference_mode():
                outputs = model(**inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        stage_memory["model_output_tensors_device_bytes"] = tensor_bytes(outputs)
        stage_devices["model_parameters"] = sorted(
            {str(parameter.device) for parameter in model.parameters()}
        )
        stage_devices["model_outputs"] = tensor_devices(outputs)

        with record_function("stage/transformers_postprocess"):
            result = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=args.box_threshold,
                text_threshold=args.text_threshold,
                target_sizes=[(image.height, image.width)],
                text_labels=[[args.prompt]],
            )[0]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        stage_devices["postprocess_output"] = tensor_devices(result)
        stage_memory["postprocess_tensors_device_bytes"] = tensor_bytes(result)

        with record_function("stage/python_detection_extraction_cpu"):
            boxes = result["boxes"].detach().cpu().tolist()
            scores = result["scores"].detach().cpu().tolist()
            stage_memory["detection_boxes_cpu_bytes"] = (
                result["boxes"].shape[0] * result["boxes"].element_size() * 4
            )
            stage_memory["detection_scores_cpu_bytes"] = (
                result["scores"].shape[0] * result["scores"].element_size()
            )
            labels = [str(label) for label in result["labels"]]
            detections = [
                {"label": label, "score": score, "box": box}
                for label, score, box in zip(labels, scores, boxes)
            ]
        return {
            "image_size": [image.width, image.height],
            "detections": len(detections),
            "stage_devices": stage_devices,
            "stage_memory_bytes": stage_memory,
        }

    # Warm up CUDA/context, transformer kernels, and allocator before collecting a trace.
    for _ in range(args.warmup):
        run_one_frame()

    gpu_memory = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        allocated_before = torch.cuda.memory_allocated(device)
        reserved_before = torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:
        result = run_one_frame()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        peak_allocated = torch.cuda.max_memory_allocated(device)
        gpu_memory = {
            "model_parameter_bytes": sum(
                parameter.numel() * parameter.element_size()
                for parameter in model.parameters()
            ),
            "allocated_before_frame_bytes": allocated_before,
            "allocated_after_frame_bytes": torch.cuda.memory_allocated(device),
            "peak_allocated_bytes": peak_allocated,
            "peak_increment_over_baseline_bytes": max(0, peak_allocated - allocated_before),
            "reserved_before_frame_bytes": reserved_before,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "device_total_bytes": total_bytes,
            "device_free_after_frame_bytes": free_bytes,
        }
    prof.export_chrome_trace(str(export_trace_path))
    if export_trace_path != trace_path:
        shutil.copyfile(export_trace_path, trace_path)
        export_trace_path.unlink()

    operators = prof.key_averages()
    cuda_sort_key = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
    cpu_table = operators.table(sort_by="self_cpu_time_total", row_limit=35)
    device_table = operators.table(sort_by=cuda_sort_key, row_limit=35)

    report = {
        "video": str(args.video),
        "frame_index": args.frame_index,
        "source": {"fps": fps, "frame_count": frame_total, "size": [width, height]},
        "model": args.model,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "prompt": args.prompt,
        "roi": args.roi,
        "observed_devices": result["stage_devices"],
        "observed_tensor_memory_bytes": result["stage_memory_bytes"],
        "gpu_memory": gpu_memory,
        "profile_trace": str(trace_path),
        "cpu_operator_table": cpu_table,
        "cuda_operator_table": device_table,
    }
    report_path = trace_path.with_suffix(".summary.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"device={device}; gpu={report['gpu']}; torch={torch.__version__}")
    print(f"video={width}x{height} @ {fps:.3f} FPS; frame={args.frame_index}")
    print(f"detections={result['detections']}")
    print("\nTensor placement by stage:")
    print(json.dumps(result["stage_devices"], ensure_ascii=False, indent=2))
    print("\nTensor bytes by stage:")
    print(json.dumps(result["stage_memory_bytes"], ensure_ascii=False, indent=2))
    if gpu_memory:
        print("\nCUDA allocator and device memory:")
        print(json.dumps(gpu_memory, ensure_ascii=False, indent=2))
    print(f"\nProfiler trace: {trace_path}")
    print(f"Profiler summary: {report_path}")
    print("\nTop CPU operators:")
    print(cpu_table)
    if device.type == "cuda":
        print("\nTop CUDA operators:")
        print(device_table)
    cap.release()


if __name__ == "__main__":
    main()
