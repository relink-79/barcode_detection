"""Self-supervised ByteTrack miner: propagates sharp-frame CTC checksum labels to blurry frames in the same track.

100% open-source / self-supervised (no commercial SDK):
- Tracks every barcode across frames with YOLOv8s + ByteTrack.
- If a track reaches consensus (>=2 checksum-verified frames agreeing on a valid library barcode),
  all blurry / failed / hard crops in that SAME track inherit the verified ground-truth label
  and are saved to `mined_dataset/labeled/` (excluding any test_labels.csv labels to prevent leakage).
- Tracks that could NEVER be decoded are saved separately to `mined_dataset/unread/` for inspection.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src_ctc.code128_codec import START_C
from src_ctc.ctc_decoder import decode_with_rotation_check
from src_ctc.model import VariableWidthBarcodeCNN

BOOK_RE = re.compile(r"^\d{7}$")
SHELF_RE = re.compile(r"^\d[A-Z]-\d-[A-Z]-\d-[a-z]$")


def classify_label(text: str) -> str | None:
    if BOOK_RE.match(text):
        return "book"
    if SHELF_RE.match(text):
        return "shelf"
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="Mine real blurry labeled crops + unread crops via YOLOv8s ByteTrack")
    p.add_argument("--video", type=str, default="testvideo/camera-20261126-204150-617198.avi")
    p.add_argument("--yolo", type=str, default="model/YOLOV8s_Barcode_Detection.pt")
    p.add_argument("--ctc-ckpt", type=str, default="checkpoints/ctc_cnn_v2/best_real.pt")
    p.add_argument("--test-csv", type=str, default="verified_dataset/test_labels.csv", help="Labels to exclude from mined train set")
    p.add_argument("--out-dir", type=str, default="mined_dataset")
    p.add_argument("--stride", type=int, default=2, help="Process every N frames (2 -> 15fps)")
    p.add_argument("--yolo-conf", type=float, default=0.05)
    p.add_argument("--imgsz", type=int, default=1280)
    args = p.parse_args()

    # Load held-out test labels so we NEVER leak them into mined_train.csv
    excluded_labels: Set[str] = set()
    test_p = Path(args.test_csv)
    if test_p.exists():
        with test_p.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("label"):
                    excluded_labels.add(r["label"].strip())
    print(f"[Guard] Excluding {len(excluded_labels)} held-out test labels from mined training set")

    out_dir = Path(args.out_dir)
    labeled_dir = out_dir / "labeled"
    unread_dir = out_dir / "unread"
    labeled_dir.mkdir(parents=True, exist_ok=True)
    unread_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo = YOLO(args.yolo)

    ck = torch.load(args.ctc_ckpt, map_location=device, weights_only=False)
    ctc = VariableWidthBarcodeCNN().to(device).eval()
    ctc.load_state_dict(ck["model_state"])

    @torch.no_grad()
    def pred_ctc(img_bgr: np.ndarray) -> np.ndarray:
        arr = img_bgr.astype(np.float32) / 127.5 - 1.0
        inp = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))[None, ...]).to(device)
        return ctc(inp)[0].float().cpu().numpy()

    cap = cv2.VideoCapture(args.video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    t0 = time.time()

    # track_id -> list of observations
    tracks: Dict[int, List[dict]] = defaultdict(list)
    sampled = 0

    for idx in range(total_frames):
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.stride != 0:
            continue
        sampled += 1

        # Rotate 90 deg CCW so vertical barcodes are horizontal for YOLOv8s
        rot = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        H, W = rot.shape[:2]

        res = yolo.track(
            rot,
            persist=True,
            tracker="bytetrack.yaml",
            conf=args.yolo_conf,
            iou=0.45,
            imgsz=args.imgsz,
            verbose=False,
        )[0]

        if res.boxes is not None and res.boxes.id is not None:
            ids = res.boxes.id.int().cpu().tolist()
            xyxys = res.boxes.xyxy.int().cpu().tolist()
            confs = res.boxes.conf.float().cpu().tolist()
            for tid, (x0, y0, x1, y1), yconf in zip(ids, xyxys, confs):
                bw, bh = x1 - x0, y1 - y0
                if bw < 20 or bh < 14:
                    continue
                pad_x = max(16, int(bw * 0.14))
                crop = rot[y0:y1, max(0, x0 - pad_x) : min(W, x1 + pad_x)]
                if crop.size == 0:
                    continue

                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                d = decode_with_rotation_check(crop, pred_ctc, beam_width=16, auto_rotate_vertical=False)
                ltype = classify_label(d.text) if (d.checksum_verified and d.confidence >= 0.85) else None
                mode = "C_B" if (d.symbols and d.symbols[0] == START_C) else "B"

                # Keep crop in memory only for reasonable track lengths (cap 30 obs per track)
                if len(tracks[tid]) < 30:
                    tracks[tid].append({
                        "frame": idx,
                        "crop": crop.copy(),
                        "lap": lap,
                        "yolo_conf": yconf,
                        "pred": d.text,
                        "cs_ok": d.checksum_verified,
                        "conf": d.confidence,
                        "valid_type": ltype,
                        "rot180": int(d.rotated_180),
                        "mode": mode,
                    })

        if sampled % 400 == 0:
            print(f"[Mining] sampled={sampled} ({idx}/{total_frames}) | active_tracks={len(tracks)}", flush=True)

    cap.release()

    # Consolidate tracks into labeled (propagated blurry + sharp) vs unread
    train_rows: List[dict] = []
    unread_rows: List[dict] = []
    stats = Counter()
    saved_labeled = 0
    saved_unread = 0

    for tid, obs_list in sorted(tracks.items()):
        valid_votes = Counter(o["pred"] for o in obs_list if o["valid_type"] is not None)
        if valid_votes:
            best_label, vote_cnt = valid_votes.most_common(1)[0]
            if vote_cnt >= 2:
                stats["tracks_verified"] += 1
                if best_label in excluded_labels:
                    stats["tracks_skipped_test_leakage"] += 1
                    continue

                # Determine consensus rot180 & encoding mode from matching verified obs
                matched_obs = [o for o in obs_list if o["pred"] == best_label and o["valid_type"] is not None]
                rot180 = Counter(o["rot180"] for o in matched_obs).most_common(1)[0][0]
                mode = Counter(o["mode"] for o in matched_obs).most_common(1)[0][0]
                ltype = classify_label(best_label) or "book"

                # Select ALL hard/failed/blurry crops from this track (up to 6) + 2 sharp crops
                hard_obs = [
                    o for o in obs_list
                    if (o["pred"] != best_label or not o["cs_ok"] or o["conf"] < 0.92)
                ]
                hard_obs.sort(key=lambda o: o["lap"])  # blurriest first
                chosen_hard = hard_obs[:6]

                sharp_obs = sorted(matched_obs, key=lambda o: o["lap"], reverse=True)[:2]

                for tag, subset in [("hard", chosen_hard), ("sharp", sharp_obs)]:
                    for o in subset:
                        saved_labeled += 1
                        fname = f"labeled/t{tid:04d}_f{o['frame']:04d}_{tag}_{best_label}.png"
                        cv2.imwrite(str(out_dir / fname), o["crop"])
                        train_rows.append({
                            "id": saved_labeled,
                            "filename": fname,
                            "label": best_label,
                            "label_type": ltype,
                            "rot180": rot180,
                            "encoding_mode": mode,
                            "source": f"track_{tag}",
                            "track_id": tid,
                            "frame": o["frame"],
                            "lap": round(o["lap"], 1),
                            "orig_pred": o["pred"],
                            "orig_conf": round(o["conf"], 4),
                        })
                        stats[f"saved_{tag}"] += 1
                continue

        # Track was NEVER reliably decoded -> save up to 2 representative crops to unread/
        if len(obs_list) >= 2:
            stats["tracks_unread"] += 1
            # Save sharpest + median frame of this unread track
            obs_sorted = sorted(obs_list, key=lambda o: o["lap"], reverse=True)
            picks = [obs_sorted[0]]
            if len(obs_sorted) >= 3:
                picks.append(obs_sorted[len(obs_sorted) // 2])
            for k, o in enumerate(picks):
                saved_unread += 1
                fname = f"unread/t{tid:04d}_f{o['frame']:04d}_p{k}.png"
                cv2.imwrite(str(out_dir / fname), o["crop"])
                unread_rows.append({
                    "id": saved_unread,
                    "filename": fname,
                    "track_id": tid,
                    "track_len": len(obs_list),
                    "frame": o["frame"],
                    "lap": round(o["lap"], 1),
                    "yolo_conf": round(o["yolo_conf"], 3),
                    "ctc_pred": o["pred"],
                    "ctc_cs": o["cs_ok"],
                    "ctc_conf": round(o["conf"], 4),
                })

    # Write CSVs & summary
    if train_rows:
        with (out_dir / "mined_train.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(train_rows[0].keys()))
            w.writeheader()
            w.writerows(train_rows)

    if unread_rows:
        with (out_dir / "unread_summary.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(unread_rows[0].keys()))
            w.writeheader()
            w.writerows(unread_rows)

    summary = {
        "video": args.video,
        "sampled_frames": sampled,
        "total_tracks": len(tracks),
        "elapsed_sec": round(time.time() - t0, 1),
        "saved_labeled_total": saved_labeled,
        "saved_hard_blurry": stats["saved_hard"],
        "saved_sharp": stats["saved_sharp"],
        "saved_unread_crops": saved_unread,
        "tracks_verified": stats["tracks_verified"],
        "tracks_skipped_test_leakage": stats["tracks_skipped_test_leakage"],
        "tracks_unread": stats["tracks_unread"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== TRACK MINING COMPLETE ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
