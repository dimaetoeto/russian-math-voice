"""Авто-расстановка ударения «+» для F5 через ruaccent + ручные override.

ruaccent ставит «+» перед ударной гласной - родной формат F5-TTS_RUSSIAN (есть в vocab).
Заменяет ручной словарь ударений: покрывает склонения и омографы по контексту.

Фикс краша: onnx accent-модель ruaccent требует token_type_ids, а токенайзер
transformers 5.x их не шлёт -> патчим InferenceSession.run, добавляя нули. Без патча
ruaccent падает на редких словах (равновозможные и т.п.).
"""
from __future__ import annotations

import re
from typing import Mapping

import numpy as np
import onnxruntime as _ort

# --- патч: дослать token_type_ids, когда onnx-модель их требует, а во входе их нет ---
_ORIG_RUN = _ort.InferenceSession.run


def _patched_run(self, output_names, input_feed, run_options=None):
    try:
        required = {i.name for i in self.get_inputs()}
    except Exception:
        required = set()
    if "token_type_ids" in required and "input_ids" in input_feed and "token_type_ids" not in input_feed:
        input_feed = dict(input_feed)
        input_feed["token_type_ids"] = np.zeros_like(input_feed["input_ids"])
    return _ORIG_RUN(self, output_names, input_feed, run_options)


if getattr(_ort.InferenceSession.run, "__name__", "") != "_patched_run":
    _ort.InferenceSession.run = _patched_run


_ACCENTIZER = None


def load_accentizer(workdir: str | None = None, model_size: str = "turbo3.1"):
    """Ленивая загрузка ruaccent (один раз на процесс)."""
    global _ACCENTIZER
    if _ACCENTIZER is None:
        from ruaccent import RUAccent

        acc = RUAccent()
        kwargs = dict(omograph_model_size=model_size, use_dictionary=True)
        if workdir:
            kwargs["workdir"] = str(workdir)
        acc.load(**kwargs)
        _ACCENTIZER = acc
    return _ACCENTIZER


def accentize(text: str, workdir: str | None = None, model_size: str = "turbo3.1") -> str:
    """Проставить «+» автоматически по всему тексту (с учётом контекста омографов)."""
    return load_accentizer(workdir, model_size).process_all(text)


# --- ручные override: насильно заменить ударение конкретных слов (где ruaccent неправ
#     или нужна фонемная правка, напр. бета -> бэ+та). Матчим слово, допуская внутри «+». ---
def _word_pattern(plain: str) -> re.Pattern[str]:
    # допускаем «+» между буквами И опционально перед словом (его поглощаем, чтобы не
    # остался ведущий «+»). Лукбехайнд исключает «+», чтобы не начать матч в середине прогона.
    body = r"\+?".join(re.escape(ch) for ch in plain)
    return re.compile(rf"(?<![а-яёА-ЯЁ+])\+?({body})(?![а-яёА-ЯЁ])", re.IGNORECASE)


def _match_case(letters: str, target: str) -> str:
    return target[0].upper() + target[1:] if letters[:1].isupper() else target


def apply_overrides(text: str, overrides: Mapping[str, str]) -> str:
    """overrides: {плоское_слово: слово_с_нужным_+}. Заменяет даже уже ударённое слово,
    поглощая любой ведущий «+» (group(0)), регистр берём по первой БУКВЕ (group(1))."""
    for plain, target in overrides.items():
        pat = _word_pattern(plain)
        text = pat.sub(lambda m: _match_case(m.group(1), target), text)
    return text
