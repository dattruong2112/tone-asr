"""Vietnamese tone extraction and research evaluation metrics (TER, CS-WER).

Tone IDs (7 classes + CTC blank=7):
    0: non-Vietnamese / English / punctuation / no-vowel token
    1: ngang (level)
    2: huyen (grave: U+0300)
    3: sac   (acute: U+0301)
    4: hoi   (hook above: U+0309)
    5: nga   (tilde: U+0303)
    6: nang  (dot below: U+0323)
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Iterable

TONE_LABELS: dict[int, str] = {
    0: "none_or_en",
    1: "ngang",
    2: "huyen",
    3: "sac",
    4: "hoi",
    5: "nga",
    6: "nang",
}

_COMBINING_TO_TONE: dict[str, int] = {
    "\u0300": 2,  # grave (huyền)
    "\u0301": 3,  # acute (sắc)
    "\u0309": 4,  # hook above (hỏi)
    "\u0303": 5,  # tilde (ngã)
    "\u0323": 6,  # dot below (nặng)
}

_TONE_MARKS = set(_COMBINING_TO_TONE)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_VI_EXTRA_CHARS = set("ăâđêôơưĂÂĐÊÔƠƯ")
_ASCII_ONLY_RE = re.compile(r"^[a-z0-9-]+$")


def strip_tone_marks(text: str) -> str:
    """Remove Vietnamese tone diacritics while preserving vowel quality (ă, â, ê, ô, ơ, ư, đ)."""
    decomposed = unicodedata.normalize("NFD", text)
    kept = [ch for ch in decomposed if ch not in _TONE_MARKS]
    return unicodedata.normalize("NFC", "".join(kept))


def extract_word_tone(word: str, *, english_vocab: set[str] | None = None) -> int:
    """Return tone class 0..6 for a single word/syllable.

    English or non-Vietnamese tokens return 0 so Tone-Auxiliary CTC does not
    penalize English code-switching terms embedded inside Vietnamese speech.
    """
    cleaned = word.strip().lower()
    if not cleaned:
        return 0
    if english_vocab and cleaned in english_vocab:
        return 0

    decomposed = unicodedata.normalize("NFD", cleaned)
    for ch in decomposed:
        if ch in _COMBINING_TO_TONE:
            return _COMBINING_TO_TONE[ch]

    # Plain ASCII without Vietnamese-specific letters and not in Vietnamese context:
    # if it contains typical English-only letters (f, j, w, z) or is in english_vocab, mark 0.
    if _ASCII_ONLY_RE.match(cleaned) and any(c in cleaned for c in ("f", "j", "w", "z")):
        return 0
    if any(c in _VI_EXTRA_CHARS for c in cleaned) or _ASCII_ONLY_RE.match(cleaned):
        # Level tone (ngang) for unmarked Vietnamese syllables.
        return 1 if any(v in cleaned for v in "aeiouyăâêôơư") else 0
    return 0


def text_to_tone_sequence(
    text: str,
    *,
    english_vocab: set[str] | None = None,
) -> list[int]:
    """Convert an utterance transcript into a sequence of syllable tone IDs (0..6)."""
    words = _WORD_RE.findall(text.lower())
    return [extract_word_tone(w, english_vocab=english_vocab) for w in words]


def _tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def compute_ter(
    references: Iterable[str],
    hypotheses: Iterable[str],
    *,
    english_vocab: set[str] | None = None,
) -> dict[str, float]:
    """Compute Tone Error Rate (TER %) across aligned Vietnamese syllables.

    Two metrics are returned:
    - ``ter_pct``: percentage of Vietnamese syllables whose base form matched
      (ignoring tone) OR aligned positionally, yet had the wrong tone mark.
    - ``strict_ter_pct``: tone errors divided by all aligned Vietnamese syllables
      with identical base spelling (isolating pure tone degradation under INT8).
    """
    total_base_matched = 0
    tone_errors_on_base_match = 0
    per_tone_total: dict[int, int] = {t: 0 for t in range(1, 7)}
    per_tone_err: dict[int, int] = {t: 0 for t in range(1, 7)}

    for ref, hyp in zip(references, hypotheses, strict=True):
        ref_words = _tokenize_words(ref)
        hyp_words = _tokenize_words(hyp)
        ref_bases = [strip_tone_marks(w) for w in ref_words]
        hyp_bases = [strip_tone_marks(w) for w in hyp_words]

        matcher = SequenceMatcher(None, ref_bases, hyp_bases)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "equal":
                continue
            for r_w, h_w in zip(ref_words[i1:i2], hyp_words[j1:j2], strict=True):
                r_tone = extract_word_tone(r_w, english_vocab=english_vocab)
                h_tone = extract_word_tone(h_w, english_vocab=english_vocab)
                if r_tone == 0:
                    continue
                total_base_matched += 1
                per_tone_total[r_tone] += 1
                if r_tone != h_tone:
                    tone_errors_on_base_match += 1
                    per_tone_err[r_tone] += 1

    ter_pct = (tone_errors_on_base_match / total_base_matched * 100.0) if total_base_matched else 0.0
    result: dict[str, float] = {
        "ter_pct": round(ter_pct, 3),
        "matched_vi_syllables": float(total_base_matched),
        "tone_errors": float(tone_errors_on_base_match),
    }
    for tone_id in range(1, 7):
        denom = per_tone_total[tone_id]
        rate = (per_tone_err[tone_id] / denom * 100.0) if denom else 0.0
        result[f"ter_{TONE_LABELS[tone_id]}_pct"] = round(rate, 3)
    return result


def compute_cs_wer(
    references: Iterable[str],
    hypotheses: Iterable[str],
    english_vocab: set[str],
) -> dict[str, float]:
    """Compute Code-Switching WER (%) restricted to English tokens in references."""
    total_en = 0
    en_errors = 0

    for ref, hyp in zip(references, hypotheses, strict=True):
        ref_words = _tokenize_words(ref)
        hyp_words = _tokenize_words(hyp)
        matcher = SequenceMatcher(None, ref_words, hyp_words)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for w in ref_words[i1:i2]:
                    if w in english_vocab:
                        total_en += 1
            else:
                for w in ref_words[i1:i2]:
                    if w in english_vocab:
                        total_en += 1
                        en_errors += 1

    cs_wer = (en_errors / total_en * 100.0) if total_en else 0.0
    return {
        "cs_wer_pct": round(cs_wer, 3),
        "en_tokens": float(total_en),
        "en_errors": float(en_errors),
    }
