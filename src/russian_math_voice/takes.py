"""Stress marks for Qwen3-TTS and the choice of the best take. The Picker needs a GPU and the `takes` extra."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ACUTE = "́"
SAMPLE_RATE = 24000
# words that models often stress wrongly without a mark
HOMOGRAPHS = {
    "уже", "грани", "делим", "смеси", "самое", "левой", "лет", "замок", "мука",
    "все", "что", "больше", "меньше", "стоит", "условия", "среди",
}


def load_marking(lexicon: Path, qwen_lexicon: Path) -> tuple[frozenset[str], tuple[str, ...]]:
    """(exact words, stems) whose stress marks survive; everything else is sent unmarked."""
    lex = yaml.safe_load(lexicon.read_text(encoding="utf-8")) or {}
    exact = {w.replace("ё", "е") for w in list(lex.get("replacements", {})) + list(lex.get("force", {}))}
    exact |= {w.replace("ё", "е") for w in HOMOGRAPHS}
    stems: list[str] = []
    if qwen_lexicon.is_file():
        q = yaml.safe_load(qwen_lexicon.read_text(encoding="utf-8")) or {}
        stems = [str(s).lower().replace("ё", "е") for s in q.get("mark_stems", [])]
        if q.get("mark_all"):
            stems = [""]    # every word keeps its mark
    return frozenset(exact), tuple(sorted(stems))


def mark(plus_text: str, exact: frozenset[str], stems: tuple[str, ...]) -> str:
    """'+' before the stressed vowel (prod format) -> U+0301 after it, kept only on chosen words."""
    text = re.sub(r"\+([ёЁ])", r"\1", plus_text)
    text = re.sub(r"\+([аеиоуыэюяАЕИОУЫЭЮЯ])", lambda m: m.group(1) + ACUTE, text).replace("+", "")

    def keep(m: re.Match[str]) -> str:
        word = m.group(0)
        plain = word.replace(ACUTE, "").lower().replace("ё", "е")
        return word if plain in exact or plain.startswith(stems) else word.replace(ACUTE, "")

    return re.sub(rf"[а-яёА-ЯЁ{ACUTE}]+", keep, text)


PICK_CER_MAX = 0.08
PICK_F0_WEIGHT = 0.004   # 10 Hz off the speaker's median costs 0.04 of cosine
_LATIN = {"a": "а", "b": "бэ", "c": "цэ", "d": "дэ", "e": "е", "f": "эф", "g": "гэ", "h": "аш",
          "i": "и", "j": "йот", "k": "ка", "l": "эль", "m": "эм", "n": "эн", "o": "о", "p": "пэ",
          "q": "ку", "r": "эр", "s": "эс", "t": "тэ", "u": "у", "v": "вэ", "w": "дубльвэ",
          "x": "икс", "y": "игрек", "z": "зэт"}


def _f0(x: np.ndarray, sr: int) -> float:
    """Median autocorrelation pitch of voiced 40 ms frames (same estimator as stage 0/2)."""
    fr, vals = int(0.04 * sr), []
    for i in range(0, len(x) - fr, fr):
        s = x[i:i + fr] - x[i:i + fr].mean()
        if np.sqrt((s ** 2).mean()) < 0.02:
            continue
        ac = np.correlate(s, s, "full")[fr - 1:]
        lo, hi = sr // 300, sr // 70
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] > 0.3 * ac[0]:
            vals.append(sr / lag)
    return float(np.median(vals)) if vals else 0.0


def _plain(text: str, language: str = "ru") -> str:
    from num2words import num2words

    t = text.lower().replace("ё", "е").replace(ACUTE, "").replace("+", "")
    t = re.sub(r"\d+", lambda m: num2words(int(m[0]), lang=language), t)
    if language == "en":
        return " ".join(re.sub(r"[^a-z ]+", " ", t).split())
    t = re.sub(r"[a-z]", lambda m: f" {_LATIN[m[0]]} ", t)
    return " ".join(re.sub(r"[^а-я ]+", " ", t).split())


def _cer(ref: str, hyp: str) -> float:
    prev = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        cur = [i]
        for j, y in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1] / max(1, len(ref))


class Picker:
    """Chooses the best of several takes: a zero-shot clone drifts to another voice on some of them.

    Takes with too many recognition errors drop out. The rest are scored by similarity to the real recordings
    of the speaker (mean ECAPA embedding) minus a penalty for the distance from the speaker's median pitch.

    Measured on 11 phrases with 6 takes each (November 2026, one Russian voice, Qwen3-TTS): a single take
    gave a pitch spread of 58 Hz and similarity down to 0.125; the best of 6 gave 27 Hz and at least 0.663."""

    def __init__(self, references: list[Path], device: str, language: str = "ru"):
        import torch
        from faster_whisper import WhisperModel
        from scipy.signal import resample_poly
        from speechbrain.inference.speaker import EncoderClassifier

        # torchaudio has no wheels for current torch: resample with scipy instead
        self._torch = torch
        self._resample = lambda x, sr: resample_poly(x, 16000 // math.gcd(sr, 16000),
                                                     sr // math.gcd(sr, 16000)).astype(np.float32)
        self.device, self.language = device, language
        self.spk = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                                  run_opts={"device": device})
        self.asr = WhisperModel("large-v3", device=device, compute_type="float16")
        clips = []
        for path in references:
            import soundfile as sf
            x, sr = sf.read(str(path), dtype="float32")
            clips.append((x if x.ndim == 1 else x.mean(1), sr))
        ref = torch.stack([self._embed(x, sr) for x, sr in clips]).mean(0)
        self.ref = ref / ref.norm()
        self.f0_target = float(np.median([_f0(x, sr) for x, sr in clips]))

    def _embed(self, x: np.ndarray, sr: int):
        t16 = self._torch.from_numpy(self._resample(x, sr))
        e = self.spk.encode_batch(t16.unsqueeze(0).to(self.device)).squeeze()
        return e / e.norm()

    def pick(self, wavs: list[np.ndarray], text: str) -> tuple[int, dict[str, Any]]:
        target = _plain(text, self.language)
        cands = []
        for k, w in enumerate(wavs):
            t16 = self._resample(w, SAMPLE_RATE)
            hyp = _plain(" ".join(s.text for s in self.asr.transcribe(t16, language=self.language, beam_size=5)[0]),
                         self.language)
            sim = float(self._embed(w, SAMPLE_RATE) @ self.ref)
            f0 = _f0(w, SAMPLE_RATE)
            cands.append({"take": k, "cer": round(_cer(target, hyp), 3), "sim": round(sim, 3),
                          "f0": round(f0), "score": round(sim - PICK_F0_WEIGHT * abs(f0 - self.f0_target), 4)})
        # letter-heavy phrases can fail CER on every take (Whisper writes «ABCD»): then keep the
        # takes close to the lowest CER and still choose among them by voice
        floor = max(PICK_CER_MAX, min(c["cer"] for c in cands) + 0.03)
        best = max((c for c in cands if c["cer"] <= floor), key=lambda c: c["score"])
        return best["take"], {"f0_target": round(self.f0_target),
                              "best": best["take"], "candidates": cands}
