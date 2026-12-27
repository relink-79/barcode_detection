"""CTC Prefix Beam Search + ISO/IEC 15417 Code128 Mod 103 Checksum Constrained Decoder.

Works for arbitrary-length Code128A/B/C barcodes (7-digit book, 10-char shelf, or any Code128).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .code128_codec import (
    ctc_ids_to_symbols,
    decode_code128_symbols,
    verify_symbol_sequence,
)
from .config import CTC_BLANK_IDX, INPUT_HEIGHT, MAX_WIDTH, MIN_WIDTH, WIDTH_DIVISOR


@dataclass
class CTCDecodeResult:
    text: str
    symbols: List[int]
    log_prob: float
    confidence: float
    checksum_verified: bool
    db_verified: bool
    raw_greedy_text: str
    rotated_180: bool = False


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_sum_exp


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def greedy_ctc_decode(log_probs: np.ndarray) -> Tuple[List[int], float]:
    """Greedy CTC collapse on (T, C) log-probabilities."""
    best_ids = np.argmax(log_probs, axis=-1)
    best_lp = float(np.sum(np.max(log_probs, axis=-1)))
    collapsed: List[int] = []
    prev = -1
    for idx in best_ids.tolist():
        if idx != prev and idx != CTC_BLANK_IDX:
            collapsed.append(idx)
        prev = idx
    return ctc_ids_to_symbols(collapsed), best_lp


def ctc_prefix_beam_search(
    log_probs: np.ndarray,
    beam_width: int = 24,
    top_k_per_step: int = 6,
) -> List[Tuple[List[int], float]]:
    """Fast CTC prefix beam search returning Top-K (Code128 symbol list, log_prob) candidates."""
    T, C = log_probs.shape
    k = min(top_k_per_step, C)

    # beam maps prefix tuple of CTC class IDs -> (p_blank, p_non_blank) in log space
    beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, -math.inf)}

    for t in range(T):
        step_lp = log_probs[t]
        # Always include CTC_BLANK_IDX + top_k_per_step highest classes
        top_idx = np.argpartition(step_lp, -k)[-k:]
        cand_ids = set(int(i) for i in top_idx.tolist())
        cand_ids.add(CTC_BLANK_IDX)

        next_beams: Dict[Tuple[int, ...], Tuple[float, float]] = {}

        for prefix, (pb, pnb) in beams.items():
            p_total = _log_add(pb, pnb)
            last_id = prefix[-1] if prefix else -1

            for c in cand_ids:
                lp = float(step_lp[c])
                if c == CTC_BLANK_IDX:
                    nb, nnb = next_beams.get(prefix, (-math.inf, -math.inf))
                    next_beams[prefix] = (_log_add(nb, p_total + lp), nnb)
                elif c == last_id:
                    # Extending same symbol without blank keeps prefix
                    nb, nnb = next_beams.get(prefix, (-math.inf, -math.inf))
                    next_beams[prefix] = (nb, _log_add(nnb, pnb + lp))
                    # Repeating same symbol after a blank extends prefix
                    if pb > -math.inf:
                        new_pref = prefix + (c,)
                        nb2, nnb2 = next_beams.get(new_pref, (-math.inf, -math.inf))
                        next_beams[new_pref] = (nb2, _log_add(nnb2, pb + lp))
                else:
                    new_pref = prefix + (c,)
                    nb2, nnb2 = next_beams.get(new_pref, (-math.inf, -math.inf))
                    next_beams[new_pref] = (nb2, _log_add(nnb2, p_total + lp))

        # Prune to top beam_width prefixes
        scored = sorted(
            next_beams.items(),
            key=lambda kv: _log_add(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_width]
        beams = dict(scored)

    results: List[Tuple[List[int], float]] = []
    for prefix, (pb, pnb) in beams.items():
        results.append((ctc_ids_to_symbols(prefix), _log_add(pb, pnb)))
    results.sort(key=lambda x: x[1], reverse=True)
    return results


def decode_ctc_logits(
    logits: np.ndarray,
    beam_width: int = 24,
    top_k_per_step: int = 6,
    whitelist_db: Optional[Set[str]] = None,
) -> CTCDecodeResult:
    """Decode (T, 108) CTC logits with Code128 Mod 103 checksum verification."""
    log_probs = _log_softmax_np(logits.astype(np.float64))
    T = max(1, log_probs.shape[0])

    greedy_syms, greedy_lp = greedy_ctc_decode(log_probs)
    raw_greedy_text = decode_code128_symbols(greedy_syms, require_valid=False) or ""

    candidates = ctc_prefix_beam_search(
        log_probs,
        beam_width=beam_width,
        top_k_per_step=top_k_per_step,
    )

    best_both: Optional[Tuple[str, List[int], float]] = None
    best_cs: Optional[Tuple[str, List[int], float]] = None
    best_db: Optional[Tuple[str, List[int], float]] = None

    for syms, lp in candidates:
        cs_ok = verify_symbol_sequence(syms)
        text = decode_code128_symbols(syms, require_valid=cs_ok)
        if not text:
            continue
        db_ok = (whitelist_db is not None) and (text in whitelist_db)

        if cs_ok and db_ok and best_both is None:
            best_both = (text, syms, lp)
            break
        if cs_ok and best_cs is None:
            best_cs = (text, syms, lp)
        if db_ok and best_db is None:
            best_db = (text, syms, lp)

    if best_both is not None:
        text, syms, lp = best_both
        cs_ok, db_ok = True, True
    elif best_cs is not None:
        text, syms, lp = best_cs
        cs_ok, db_ok = True, False
    elif best_db is not None:
        text, syms, lp = best_db
        cs_ok, db_ok = False, True
    else:
        text, syms, lp = raw_greedy_text, greedy_syms, greedy_lp
        cs_ok = verify_symbol_sequence(greedy_syms)
        db_ok = (whitelist_db is not None) and (text in whitelist_db)

    # Length-normalized per-step probability in [0, 1]
    confidence = float(math.exp(lp / T)) if lp > -1e9 else 0.0
    return CTCDecodeResult(
        text=text,
        symbols=syms,
        log_prob=float(lp),
        confidence=confidence,
        checksum_verified=cs_ok,
        db_verified=db_ok,
        raw_greedy_text=raw_greedy_text,
    )


def prepare_barcode_crop(
    img_bgr: np.ndarray,
    target_height: int = INPUT_HEIGHT,
    min_width: int = MIN_WIDTH,
    max_width: int = MAX_WIDTH,
    width_divisor: int = WIDTH_DIVISOR,
    auto_rotate_vertical: bool = True,
) -> np.ndarray:
    """Rotate vertical crop (h > w) to horizontal and resize preserving aspect ratio."""
    if auto_rotate_vertical and img_bgr.shape[0] > img_bgr.shape[1]:
        img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)

    h, w = img_bgr.shape[:2]
    scale = target_height / max(1, h)
    new_w = int(round(w * scale))
    new_w = max(min_width, min(max_width, new_w))
    # Round up/nearest to width_divisor for clean CNN stride alignment
    new_w = max(min_width, ((new_w + width_divisor - 1) // width_divisor) * width_divisor)
    if new_w > max_width:
        new_w = (max_width // width_divisor) * width_divisor

    interp = cv2.INTER_AREA if new_w < w else cv2.INTER_LINEAR
    return cv2.resize(img_bgr, (new_w, target_height), interpolation=interp)


def decode_with_rotation_check(
    img_bgr: np.ndarray,
    predict_logits_fn: Callable[[np.ndarray], np.ndarray],
    beam_width: int = 24,
    whitelist_db: Optional[Set[str]] = None,
    auto_rotate_vertical: bool = True,
) -> CTCDecodeResult:
    """Decode barcode trying both 0° and 180° orientations, preferring Mod 103 checksum-verified output."""
    prep_0 = prepare_barcode_crop(img_bgr, auto_rotate_vertical=auto_rotate_vertical)
    res_0 = decode_ctc_logits(
        predict_logits_fn(prep_0),
        beam_width=beam_width,
        whitelist_db=whitelist_db,
    )
    if res_0.checksum_verified and (whitelist_db is None or res_0.db_verified):
        return res_0

    prep_180 = cv2.rotate(prep_0, cv2.ROTATE_180)
    res_180 = decode_ctc_logits(
        predict_logits_fn(prep_180),
        beam_width=beam_width,
        whitelist_db=whitelist_db,
    )
    res_180.rotated_180 = True

    def _rank(r: CTCDecodeResult) -> Tuple[int, int, float]:
        return (int(r.db_verified), int(r.checksum_verified), r.confidence)

    return res_180 if _rank(res_180) > _rank(res_0) else res_0
