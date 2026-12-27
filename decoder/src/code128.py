"""Pure-Python ISO/IEC 15417 Code128 encoder, checksum calculator, and renderer.

Supports:
- Code128B (ASCII 32..127: digits, uppercase, lowercase, hyphens, etc.)
- Code128C + Code128B auto-optimal encoding (commonly used by printers for numeric codes)
- Exact Mod 103 checksum calculation
- Clean bars-only rendering (no human-readable digits underneath, matching KAIST paper)
"""

from __future__ import annotations

from typing import List, Literal, Sequence, Tuple
import numpy as np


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

CODE_C_SWITCH = 99
CODE_B_SWITCH = 100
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


def compute_checksum(symbols: Sequence[int]) -> int:
    """Compute ISO/IEC 15417 Mod 103 checksum from [START, data_1, data_2, ...]."""
    if not symbols:
        raise ValueError("Symbol sequence cannot be empty")
    total = symbols[0]
    for weight, sym in enumerate(symbols[1:], start=1):
        total += weight * sym
    return total % 103


def encode_code128_symbols(text: str, mode: EncodingMode = "B") -> Tuple[List[int], int]:
    """Encode text into Code128 symbol values [START, ..., CHECKSUM, STOP] and return (symbols, checksum).

    Modes:
    - "B": Always Code128B (1 symbol per ASCII character).
    - "C_B": For numeric strings of length >= 4, start in Code128C for digit pairs, then switch to B for trailing odd digit.
    - "B_C": For odd-length numeric strings, start in Code128B for first digit, then switch to C for remaining digit pairs.
    - "auto": Uses "C_B" if text is all digits and len >= 4, else "B".
    """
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
    full_symbols = data + [checksum, STOP_CODE]
    return full_symbols, checksum


def valid_code128_checksums(text: str) -> set[int]:
    """Return all valid Code128 Mod 103 checksums for text across standard encoding modes."""
    checksums: set[int] = set()
    _, c_b = encode_code128_symbols(text, mode="B")
    checksums.add(c_b)
    if text.isdigit() and len(text) >= 4:
        _, c_cb = encode_code128_symbols(text, mode="C_B")
        checksums.add(c_cb)
        if len(text) % 2 == 1 and len(text) >= 5:
            _, c_bc = encode_code128_symbols(text, mode="B_C")
            checksums.add(c_bc)
    return checksums


def render_code128_image(
    text: str,
    mode: EncodingMode = "B",
    module_width: int = 3,
    bar_height: int = 90,
    quiet_zone_modules: int = 10,
    top_pad: int = 8,
    bottom_pad: int = 8,
) -> Tuple[np.ndarray, int]:
    """Render a clean grayscale (uint8, HxW) Code128 barcode image (bars only, no text).

    Returns:
        image: uint8 ndarray of shape (H, W), white background (255), black bars (0).
        checksum: exact Code128 Mod 103 checksum (0..102).
    """
    symbols, checksum = encode_code128_symbols(text, mode=mode)

    modules: List[int] = [255] * quiet_zone_modules
    for sym in symbols:
        pattern = CODE128_PATTERNS[sym]
        is_bar = True
        for width_char in pattern:
            w = int(width_char)
            val = 0 if is_bar else 255
            modules.extend([val] * w)
            is_bar = not is_bar
    modules.extend([255] * quiet_zone_modules)

    row = np.repeat(np.array(modules, dtype=np.uint8), module_width)
    bars = np.tile(row, (bar_height, 1))

    h_total = top_pad + bar_height + bottom_pad
    canvas = np.full((h_total, bars.shape[1]), 255, dtype=np.uint8)
    canvas[top_pad : top_pad + bar_height, :] = bars
    return canvas, checksum
