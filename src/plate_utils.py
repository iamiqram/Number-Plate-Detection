"""
plate_utils.py
--------------
Helpers for validating and cleaning up text against the Indian
vehicle registration plate format(s).

Standard format:   KA 01 AB 1234   ->  KA01AB1234
    - 2 letters : state/UT code (e.g. KA = Karnataka, MH = Maharashtra)
    - 1-2 digits: RTO district code
    - 1-2 letters: series
    - 4 digits  : unique number

Newer "Bharat Series" format (introduced 2021):
    22 BH 1234 AB   ->  22BH1234AB
    - 2 digits  : year of registration
    - 'BH'      : fixed Bharat series marker
    - 4 digits  : unique number
    - 1-2 letters: series
"""

import re

# Common OCR confusions -> corrected character, used only in positions
# where a LETTER is expected but a digit-like glyph was read (or vice versa).
_DIGIT_TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z"}
_LETTER_TO_DIGIT = {"O": "0", "I": "1", "S": "5", "B": "8", "Z": "2", "D": "0"}

STATE_CODES = {
    "AP": "Andhra Pradesh", "AR": "Arunachal Pradesh", "AS": "Assam",
    "BR": "Bihar", "CG": "Chhattisgarh", "GA": "Goa", "GJ": "Gujarat",
    "HR": "Haryana", "HP": "Himachal Pradesh", "JH": "Jharkhand",
    "KA": "Karnataka", "KL": "Kerala", "MP": "Madhya Pradesh",
    "MH": "Maharashtra", "MN": "Manipur", "ML": "Meghalaya", "MZ": "Mizoram",
    "NL": "Nagaland", "OD": "Odisha", "PB": "Punjab", "RJ": "Rajasthan",
    "SK": "Sikkim", "TN": "Tamil Nadu", "TS": "Telangana", "TR": "Tripura",
    "UP": "Uttar Pradesh", "UK": "Uttarakhand", "WB": "West Bengal",
    "AN": "Andaman and Nicobar", "CH": "Chandigarh",
    "DD": "Daman and Diu", "DL": "Delhi", "DN": "Dadra and Nagar Haveli",
    "JK": "Jammu and Kashmir", "LA": "Ladakh", "LD": "Lakshadweep",
    "PY": "Puducherry",
}

STANDARD_RE = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$")
BH_SERIES_RE = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")


def clean_text(raw: str) -> str:
    """Strip everything except A-Z and 0-9, uppercase it."""
    return re.sub(r"[^A-Z0-9]", "", raw.upper())


import itertools

_AMBIGUOUS = set(_DIGIT_TO_LETTER) | set(_LETTER_TO_DIGIT)
_MAX_SUBSTITUTION_SEARCH = 64  # cap combinations tried (2^n) to stay fast


def _substitution_candidates(text: str):
    """
    Yield the original string plus variants where each ambiguous character
    (O/0, I/1, S/5, B/8, Z/2, D/0) is swapped to its alternate, trying all
    combinations up to a small cap. Doesn't assume any fixed field layout,
    so it works regardless of where in the string the ambiguous char sits.
    """
    positions = [i for i, c in enumerate(text) if c in _AMBIGUOUS]
    if not positions or 2 ** len(positions) > _MAX_SUBSTITUTION_SEARCH:
        yield text
        return
    for combo in itertools.product([0, 1], repeat=len(positions)):
        chars = list(text)
        for pos, flip in zip(positions, combo):
            if flip:
                c = chars[pos]
                chars[pos] = _DIGIT_TO_LETTER.get(c) or _LETTER_TO_DIGIT.get(c) or c
        yield "".join(chars)


def _best_match(text: str, pattern: re.Pattern):
    """Try the string as-is, then with ambiguous-character substitutions."""
    for cand in _substitution_candidates(text):
        if pattern.match(cand):
            return cand
    return None


def normalize_plate(raw_text: str):
    """
    Clean raw OCR output and try to match it against known Indian plate
    formats, attempting a light auto-correction pass for common OCR
    digit/letter confusions and stray extra/missing characters.

    Returns a dict:
        {
          "raw": <original text>,
          "cleaned": <cleaned candidate text or None>,
          "valid": bool,
          "format": "standard" | "bh_series" | None,
          "state": <state name or None>
        }
    """
    cleaned = clean_text(raw_text)
    result = {"raw": raw_text, "cleaned": cleaned, "valid": False,
              "format": None, "state": None}

    # Try the cleaned text as-is, then with 1 char trimmed from either end
    # (handles a single stray/noise character OCR sometimes appends), each
    # with ambiguous-character substitution search layered on top.
    length_variants = [cleaned]
    if len(cleaned) > 7:
        length_variants += [cleaned[:-1], cleaned[1:]]

    for variant in length_variants:
        for pattern, fmt in ((STANDARD_RE, "standard"), (BH_SERIES_RE, "bh_series")):
            match = _best_match(variant, pattern)
            if match:
                result.update(cleaned=match, valid=True, format=fmt,
                               state=STATE_CODES.get(match[:2]) if fmt == "standard" else None)
                return result

    return result


def format_plate(cleaned_plate: str) -> str:
    """Add readable spacing, e.g. KA01AB1234 -> KA 01 AB 1234."""
    if BH_SERIES_RE.match(cleaned_plate):
        return f"{cleaned_plate[0:2]} {cleaned_plate[2:4]} {cleaned_plate[4:8]} {cleaned_plate[8:]}"
    m = re.match(r"^([A-Z]{2})([0-9]{1,2})([A-Z]{1,2})([0-9]{4})$", cleaned_plate)
    if m:
        return " ".join(m.groups())
    return cleaned_plate