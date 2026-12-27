"""Full ISO/IEC 15417 Code128A/B/C encoder, symbol decoder, Mod 103 verifier, and renderer.

Maps Code128 symbol values 0..106 to CTC class IDs 1..107 (0 is reserved for CTC Blank).
"""

from __future__ import annotations

from typing import List, Literal, Optional, Sequence, Tuple
import numpy as np

from .config import CTC_BLANK_IDX

# ISO/IEC 15417 Code128 bar/space width patterns for values 0..106.
# Values 0..105: 6 widths (bar, space, bar, space, bar, space), sum = 11 modules.
# Value 106 (STOP): 7 widths (bar, space, bar, space, bar, space, bar), sum = 13 modules.
CODE128_PATTERNS: Tuple[str, ...] = (
    "212222", "222122", "222221", "121223", "121322",  # 0..4
    "131222", "122213", "122312", "132212", "221213",  # 5..9
    "221312", "231212", "112232", "122132", "122231",  # 10..14
    "113222", "123122", "123221", "223211", "221132",  # 15..19
    "221231", "213212", "223112", "312131", "311222",  # 20..24
    "321122", "321221", "312212", "322112", "322211",  # 25..29
    "212123", "212321", "232121", "111323", "131123",  # 30..34
    "131321", "112313", "132113", "132311", "211313",  # 35..39
    "231113", "231311", "112133", "112331", "132131",  # 40..44
    "113123", "113321", "133121", "313121", "211331",  # 45..49
    "231131", "213113", "213311", "213131", "311123",  # 50..54
    "311321", "331121", "312113", "312311", "332111",  # 55..59
    "314111", "221411", "431111", "111224", "111422",  # 60..64
    "121124", "121421", "141122", "141221", "112214",  # 65..69
    "112412", "122114", "122411", "142112", "142211",  # 70..74
    "241211", "221114", "413111", "241112", "134111",  # 75..79
    "111242", "121142", "121241", "114212", "124112",  # 80..84
    "124211", "411212", "421112", "421211", "212141",  # 85..89
    "214121", "412121", "111143", "111341", "131141",  # 90..94
    "114113", "114311", "411113", "411311", "113141",  # 95..99
    "114131", "311141", "411131", "211412", "211214",  # 100..104 (103=StartA, 104=StartB)
    "211232", "2331112",                               # 105=StartC, 106=STOP
)

SHIFT_AB = 98
CODE_C_SWITCH = 99
CODE_B_SWITCH = 100
CODE_A_SWITCH = 101
FNC1 = 102
START_A = 103
START_B = 104
START_C = 105
STOP_CODE = 106

EncodingMode = Literal["B", "C_B", "B_C", "auto"]


def _char_to_code_b(ch: str) -> int:
    val = ord(ch) - 32
    if not (0 <= val <= 95):
        raise ValueError(f"Character {ch!r} is not representable in Code128B")
    return val


def compute_checksum(data_symbols: Sequence[int]) -> int:
    """Compute ISO/IEC 15417 Mod 103 checksum from [START, data_1, data_2, ...]."""
    if not data_symbols:
        raise ValueError("Symbol sequence cannot be empty")
    total = int(data_symbols[0])
    for weight, sym in enumerate(data_symbols[1:], start=1):
        total += weight * int(sym)
    return total % 103


def encode_code128_symbols(text: str, mode: EncodingMode = "B") -> Tuple[List[int], int]:
    """Encode text into full Code128 symbols [START, ..., CHECKSUM, STOP] and return (symbols, checksum)."""
    if not text:
        raise ValueError("Cannot encode empty text")

    if mode == "auto":
        mode = "C_B" if (text.isdigit() and len(text) >= 4) else "B"

    if mode == "B":
        data = [START_B] + [_char_to_code_b(ch) for ch in text]
    elif mode == "C_B":
        if not text.isdigit():
            data = [START_B] + [_char_to_code_b(ch) for ch in text]
        else:
            data = [START_C]
            i = 0
            n = len(text)
            while i + 1 < n:
                data.append(int(text[i : i + 2]))
                i += 2
            if i < n:
                data.append(CODE_B_SWITCH)
                data.append(_char_to_code_b(text[i]))
    elif mode == "B_C":
        if not text.isdigit() or len(text) < 5 or len(text) % 2 == 0:
            data = [START_B] + [_char_to_code_b(ch) for ch in text]
        else:
            data = [START_B, _char_to_code_b(text[0]), CODE_C_SWITCH]
            for i in range(1, len(text), 2):
                data.append(int(text[i : i + 2]))
    else:
        raise ValueError(f"Unsupported Code128 mode: {mode}")

    checksum = compute_checksum(data)
    return data + [checksum, STOP_CODE], checksum


def verify_symbol_sequence(symbols: Sequence[int]) -> bool:
    """Verify that symbols form a valid Code128 sequence [START_A/B/C, ..., CHECKSUM, STOP] with Mod 103."""
    if len(symbols) < 4:
        return False
    if symbols[0] not in (START_A, START_B, START_C):
        return False
    if symbols[-1] != STOP_CODE:
        return False
    # Checksum symbol must be in 0..102; interior symbols must be 0..102
    if not (0 <= symbols[-2] <= 102):
        return False
    for s in symbols[1:-2]:
        if not (0 <= s <= 102):
            return False
    expected = compute_checksum(symbols[:-2])
    return expected == int(symbols[-2])


def decode_code128_symbols(symbols: Sequence[int], require_valid: bool = False) -> Optional[str]:
    """Decode Code128 symbol sequence [START, data..., CHECKSUM, STOP] into ASCII text.

    If require_valid is True, returns None when start/stop/Mod-103 checksum check fails.
    """
    if require_valid and not verify_symbol_sequence(symbols):
        return None
    if len(symbols) < 3:
        return None

    start = int(symbols[0])
    if start == START_A:
        charset = "A"
    elif start == START_B:
        charset = "B"
    elif start == START_C:
        charset = "C"
    else:
        return None

    # Strip START from front, and STOP + CHECKSUM from back if present
    end_idx = len(symbols)
    if symbols[-1] == STOP_CODE and len(symbols) >= 4:
        end_idx = len(symbols) - 2
    elif len(symbols) >= 3:
        end_idx = len(symbols) - 1

    payload = symbols[1:end_idx]
    out: List[str] = []
    shift_next = False

    for sym in payload:
        sym = int(sym)
        if sym >= START_A:
            # Unexpected start/stop symbol in payload
            if require_valid:
                return None
            continue
        if sym == FNC1:
            continue

        active = charset
        if shift_next:
            active = "B" if charset == "A" else "A"
            shift_next = False

        if active == "C":
            if 0 <= sym <= 99:
                out.append(f"{sym:02d}")
            elif sym == CODE_B_SWITCH:
                charset = "B"
            elif sym == CODE_A_SWITCH:
                charset = "A"
            elif require_valid:
                return None
        elif active == "B":
            if 0 <= sym <= 95:
                out.append(chr(sym + 32))
            elif sym == SHIFT_AB:
                shift_next = True
            elif sym == CODE_C_SWITCH:
                charset = "C"
            elif sym == CODE_A_SWITCH:
                charset = "A"
            elif sym in (96, 97, 100):  # FNC3, FNC2, FNC4
                continue
            elif require_valid:
                return None
        else:  # active == "A"
            if 0 <= sym <= 63:
                out.append(chr(sym + 32))
            elif 64 <= sym <= 95:
                # ASCII control chars 0..31; skip for printable library barcodes
                if require_valid:
                    return None
            elif sym == SHIFT_AB:
                shift_next = True
            elif sym == CODE_C_SWITCH:
                charset = "C"
            elif sym == CODE_B_SWITCH:
                charset = "B"
            elif sym in (96, 97, 101):  # FNC3, FNC2, FNC4
                continue
            elif require_valid:
                return None

    text = "".join(out)
    return text if text else None


def symbols_to_ctc_targets(symbols: Sequence[int]) -> List[int]:
    """Convert Code128 symbols (0..106) to CTC target IDs (1..107, 0=blank)."""
    return [int(s) + 1 for s in symbols]


def ctc_ids_to_symbols(ctc_ids: Sequence[int]) -> List[int]:
    """Convert CTC class IDs (1..107) back to Code128 symbols (0..106), ignoring blank=0."""
    return [int(i) - 1 for i in ctc_ids if int(i) != CTC_BLANK_IDX]


def render_code128_image(
    text: str,
    mode: EncodingMode = "B",
    module_width: int = 3,
    bar_height: int = 80,
    quiet_zone_modules: int = 8,
    top_pad: int = 4,
    bottom_pad: int = 4,
) -> Tuple[np.ndarray, List[int], int]:
    """Render a clean grayscale Code128 barcode image (uint8: 255=white, 0=black).

    Returns:
        (gray_image, symbols, checksum)
    """
    symbols, checksum = encode_code128_symbols(text, mode=mode)

    bits: List[int] = [0] * quiet_zone_modules
    for sym in symbols:
        pattern = CODE128_PATTERNS[sym]
        is_bar = True
        for width_ch in pattern:
            bits.extend([1 if is_bar else 0] * int(width_ch))
            is_bar = not is_bar
    bits.extend([0] * quiet_zone_modules)

    row = np.repeat(np.array(bits, dtype=np.uint8), module_width)
    gray_row = (1 - row) * 255

    bars = np.tile(gray_row, (bar_height, 1))
    if top_pad > 0 or bottom_pad > 0:
        w = bars.shape[1]
        canvas = np.full((top_pad + bar_height + bottom_pad, w), 255, dtype=np.uint8)
        canvas[top_pad : top_pad + bar_height, :] = bars
        return canvas, symbols, checksum
    return bars, symbols, checksum
