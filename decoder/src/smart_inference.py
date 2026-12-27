"""KAIST Smart Inference adapted for Code128 (7-digit Book & 10-char Shelf barcodes).

Combines:
1. Top-K joint probability candidate search (priority queue / beam enumeration)
2. Code128 Mod 103 checksum verification against the model's checksum head
3. Optional library DB whitelist verification (book_db / shelf_db)
4. Optional 0° / 180° rotation retry for upside-down barcode crops
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .code128 import valid_code128_checksums
from .config import (
    BOOK_VOCAB,
    SHELF_SLOT_VOCABS,
    TYPE_BOOK,
    TYPE_NAMES,
    TYPE_SHELF,
    format_shelf_slots,
)


@dataclass
class DecodeResult:
    text: str
    barcode_type: str
    confidence: float
    type_confidence: float
    checksum_verified: bool
    db_verified: bool
    raw_top1_text: str
    rotated_180: bool = False


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _enumerate_top_candidates(
    slot_probs: Sequence[np.ndarray],
    vocabs: Sequence[str],
    top_k_per_slot: int = 3,
    max_candidates: int = 128,
) -> List[Tuple[float, Tuple[str, ...]]]:
    """Enumerate slot character combinations in strictly decreasing order of joint log-probability."""
    num_slots = len(slot_probs)
    sorted_slots: List[List[Tuple[float, str]]] = []
    for probs, vocab in zip(slot_probs, vocabs):
        k = min(top_k_per_slot, len(probs))
        top_idx = np.argpartition(probs, -k)[-k:]
        top_idx = top_idx[np.argsort(probs[top_idx])[::-1]]
        entries = [(math.log(max(float(probs[i]), 1e-12)), vocab[int(i)]) for i in top_idx]
        sorted_slots.append(entries)

    # Max-heap via negated log-prob: (-sum_log_prob, (rank_0, rank_1, ...))
    init_ranks = tuple(0 for _ in range(num_slots))
    init_score = sum(sorted_slots[s][0][0] for s in range(num_slots))
    heap: List[Tuple[float, Tuple[int, ...]]] = [(-init_score, init_ranks)]
    visited: Set[Tuple[int, ...]] = {init_ranks}
    results: List[Tuple[float, Tuple[str, ...]]] = []

    while heap and len(results) < max_candidates:
        neg_score, ranks = heapq.heappop(heap)
        chars = tuple(sorted_slots[s][ranks[s]][1] for s in range(num_slots))
        results.append((-neg_score, chars))

        for s in range(num_slots):
            nxt_r = ranks[s] + 1
            if nxt_r < len(sorted_slots[s]):
                nxt_ranks = ranks[:s] + (nxt_r,) + ranks[s + 1 :]
                if nxt_ranks not in visited:
                    visited.add(nxt_ranks)
                    nxt_score = sum(sorted_slots[i][nxt_ranks[i]][0] for i in range(num_slots))
                    heapq.heappush(heap, (-nxt_score, nxt_ranks))

    return results


def smart_decode_single(
    type_logits: np.ndarray,
    book_logits: np.ndarray,
    shelf_logits: Sequence[np.ndarray],
    checksum_logits: np.ndarray,
    force_type: Optional[int] = None,
    book_db: Optional[Set[str]] = None,
    shelf_db: Optional[Set[str]] = None,
    top_k_per_slot: int = 3,
    max_candidates: int = 128,
    checksum_top_k: int = 3,
) -> DecodeResult:
    """Run KAIST-style Smart Inference on a single sample's logits (numpy arrays)."""
    type_probs = _softmax_np(type_logits)
    btype = int(np.argmax(type_probs)) if force_type is None else int(force_type)
    type_conf = float(type_probs[btype])

    checksum_probs = _softmax_np(checksum_logits)
    top_cs_idx = np.argpartition(checksum_probs, -checksum_top_k)[-checksum_top_k:]
    top_cs_set = {int(i) for i in top_cs_idx}

    if btype == TYPE_BOOK:
        slot_probs = [_softmax_np(book_logits[i]) for i in range(book_logits.shape[0])]
        vocabs = [BOOK_VOCAB] * len(slot_probs)
        format_fn = lambda chars: "".join(chars)
        db = book_db
    else:
        slot_probs = [_softmax_np(s) for s in shelf_logits]
        vocabs = list(SHELF_SLOT_VOCABS)
        format_fn = format_shelf_slots
        db = shelf_db

    candidates = _enumerate_top_candidates(
        slot_probs=slot_probs,
        vocabs=vocabs,
        top_k_per_slot=top_k_per_slot,
        max_candidates=max_candidates,
    )

    raw_log_p, raw_chars = candidates[0]
    raw_text = format_fn(raw_chars)

    # Priority 1: Both DB-verified and Checksum-verified (when DB is provided)
    # Priority 2: DB-verified (if DB is provided) or Checksum-verified
    # Priority 3: Fallback to greedy top-1
    best_both: Optional[Tuple[float, str]] = None
    best_cs: Optional[Tuple[float, str]] = None
    best_db: Optional[Tuple[float, str]] = None

    for log_p, chars in candidates:
        text = format_fn(chars)
        valid_cs = valid_code128_checksums(text)
        matched_cs = valid_cs.intersection(top_cs_set)
        cs_ok = len(matched_cs) > 0
        db_ok = (db is not None) and (text in db)

        if cs_ok:
            best_cs_prob = max(float(checksum_probs[c]) for c in matched_cs)
            combined_log_p = log_p + 0.5 * math.log(max(best_cs_prob, 1e-12))
            if best_cs is None or combined_log_p > best_cs[0]:
                best_cs = (combined_log_p, text)
            if db_ok and (best_both is None or combined_log_p > best_both[0]):
                best_both = (combined_log_p, text)

        if db_ok and best_db is None:
            best_db = (log_p, text)

        # Early exit once we found a high-confidence verified match
        if db is None and best_cs is not None:
            break
        if db is not None and best_both is not None:
            break

    if best_both is not None:
        return DecodeResult(
            text=best_both[1],
            barcode_type=TYPE_NAMES[btype],
            confidence=float(math.exp(best_both[0] / (len(slot_probs) + 0.5))),
            type_confidence=type_conf,
            checksum_verified=True,
            db_verified=True,
            raw_top1_text=raw_text,
        )
    if best_db is not None:
        return DecodeResult(
            text=best_db[1],
            barcode_type=TYPE_NAMES[btype],
            confidence=float(math.exp(best_db[0] / len(slot_probs))),
            type_confidence=type_conf,
            checksum_verified=False,
            db_verified=True,
            raw_top1_text=raw_text,
        )
    if best_cs is not None:
        return DecodeResult(
            text=best_cs[1],
            barcode_type=TYPE_NAMES[btype],
            confidence=float(math.exp(best_cs[0] / (len(slot_probs) + 0.5))),
            type_confidence=type_conf,
            checksum_verified=True,
            db_verified=False,
            raw_top1_text=raw_text,
        )

    return DecodeResult(
        text=raw_text,
        barcode_type=TYPE_NAMES[btype],
        confidence=float(math.exp(raw_log_p / len(slot_probs))),
        type_confidence=type_conf,
        checksum_verified=False,
        db_verified=False,
        raw_top1_text=raw_text,
    )


def decode_with_rotation_check(
    img_bgr: np.ndarray,
    predict_logits_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]],
    force_type: Optional[int] = None,
    book_db: Optional[Set[str]] = None,
    shelf_db: Optional[Set[str]] = None,
    min_conf_no_retry: float = 0.85,
) -> DecodeResult:
    """Run Smart Inference at 0°; if unverified or low-confidence, retry at 180° (KAIST paper)."""
    t0, b0, s0, c0 = predict_logits_fn(img_bgr)
    res0 = smart_decode_single(t0, b0, s0, c0, force_type=force_type, book_db=book_db, shelf_db=shelf_db)
    if res0.checksum_verified and res0.confidence >= min_conf_no_retry:
        return res0

    img_180 = np.ascontiguousarray(img_bgr[::-1, ::-1])
    t1, b1, s1, c1 = predict_logits_fn(img_180)
    res1 = smart_decode_single(t1, b1, s1, c1, force_type=force_type, book_db=book_db, shelf_db=shelf_db)
    res1.rotated_180 = True

    score0 = (2 if res0.db_verified else 0) + (1 if res0.checksum_verified else 0) + res0.confidence
    score1 = (2 if res1.db_verified else 0) + (1 if res1.checksum_verified else 0) + res1.confidence
    return res1 if score1 > score0 else res0
