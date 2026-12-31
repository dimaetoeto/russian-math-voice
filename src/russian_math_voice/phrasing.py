"""Пофразный синтез: резать фразу на клаузы, синтезировать каждую отдельно (где F5
стабилен), мягко обрезать краевую тишину, склеивать через детерминированную тишину.

Лечит: (1) выпадение слов на длинных фразах - каждая клауза короткая; (2) отсутствие
логических пауз - паузы ставим сами по знакам препинания; короткие клаузы F5 тараторит
и глотает - замедляем их через speed.
"""
from __future__ import annotations

import re

import numpy as np

# Пауза ПОСЛЕ клаузы по завершающему знаку (мс).
PAUSE_MS = {",": 200, ";": 320, ":": 280, ".": 400, "!": 400, "?": 400}
DEFAULT_PAUSE = 360

# Граница клаузы: , ; : в любом месте; . ! ? только перед пробелом/концом (иначе ломает
# десятичные «2.5» и сокращения «т.е.»). Несколько знаков подряд («?!», «...») = одна граница.
_BOUND = re.compile(r"[,;:]+|[.!?]+(?=\s|$)")


MERGE_MIN_LETTERS = 9    # клаузы короче -> слить со следующей (иначе «Докажем, почему» рвано)
MERGE_LABEL_MAX = 28     # клаузу с буквой-меткой КОРОЧЕ этого склеиваем со следующей (длинный
#                          контекст спасает букву); длинную клаузу-предложение не трогаем


def _letters(s: str) -> int:
    return len(re.sub(r"[^а-яёА-ЯЁ]", "", s))


def _has_letter_label(seg: str) -> bool:
    """В клаузе есть буква-метка (короткое слово ЦЕЛИКОМ из заглавных: О, ОО, АА, +ОО)?
    Заглавную в начале предложения («Начало») не считаем - метка стоит НЕ первым словом."""
    for i, w in enumerate(seg.split()):
        core = re.sub(r"[^А-ЯЁа-яё]", "", w)
        if i > 0 and core and len(core) <= 3 and core.isupper():
            return True
    return False


def split_clauses(text: str) -> list[tuple[str, int]]:
    """[(текст_клаузы_с_завершающим_знаком, пауза_после_мс), ...]. Паузы у последней = 0.

    Очень короткие фрагменты (вводные «Докажем,», «Итак,», «То есть,») сливаются со
    следующей клаузой - иначе F5 синтезирует их отдельно с рваными паузами.
    """
    raw: list[tuple[str, int]] = []
    last = 0
    for m in _BOUND.finditer(text):
        seg = text[last:m.end()].strip()
        last = m.end()
        if seg:
            raw.append((seg, PAUSE_MS.get(seg[-1], DEFAULT_PAUSE)))
    tail = text[last:].strip()
    if tail:
        raw.append((tail, DEFAULT_PAUSE))

    # слить короткие фрагменты-связки вперёд («Докажем,», «Итак,»): иначе F5 синтезирует их
    # отдельно с рваными паузами. Буквы-метки больше НЕ изолируем - они склеены с фразой ещё
    # в expand_latin_labels (гласные заглавной = spell-mode), спец-обработки клаузы-буквы нет.
    merged: list[tuple[str, int]] = []
    carry: tuple[str, int] | None = None
    for seg, pause in raw:
        if carry is not None:
            seg = carry[0] + " " + seg
            carry = None
        if _letters(seg) < MERGE_MIN_LETTERS:
            carry = (seg, pause)
        else:
            merged.append((seg, pause))
    if carry is not None:
        if merged:
            merged[-1] = (merged[-1][0] + " " + carry[0], merged[-1][1])
        else:
            merged.append(carry)

    # клаузу с буквой-меткой склеиваем со СЛЕДУЮЩЕЙ: короткая клауза (напр. отрезанная запятой
    # «...в точке О нужно,») глотает букву; в длинном куске буква слышна (проверено ухом).
    # Запятая внутри склейки остаётся в тексте - F5 сам делает по ней паузу.
    glued: list[tuple[str, int]] = []
    skip = False
    for i in range(len(merged)):
        if skip:
            skip = False
            continue
        seg, pause = merged[i]
        if _has_letter_label(seg) and _letters(seg) < MERGE_LABEL_MAX and i + 1 < len(merged):
            nxt, npause = merged[i + 1]
            glued.append((seg + " " + nxt, npause))
            skip = True
        else:
            glued.append((seg, pause))
    merged = glued

    if merged:
        merged[-1] = (merged[-1][0], 0)
    return merged


def clause_speed(clause: str, base: float = 1.0) -> float:
    """Короткие клаузы F5 ускоряет и глотает слоги -> принудительно замедляем
    (чем короче клауза, тем сильнее)."""
    n = len(re.sub(r"[^а-яёА-ЯЁ]", "", clause))
    if n <= 1:
        return min(base, 0.5)
    if n <= 8:
        return min(base, 0.7)
    if n <= 16:
        return min(base, 0.85)
    return base


def trim_edges(a: np.ndarray, sr: int, rel_db: float = -45.0,
               guard_ms: int = 110, frame_ms: int = 10) -> np.ndarray:
    """Мягко обрезать краевую тишину, НЕ срезая тихие согласные/окончания.

    Порог ОТНОСИТЕЛЬНЫЙ (rel_db ниже пиковой энергии самого клипа), поэтому устойчив к
    масштабированию F5: при тихом референсе F5 уводит весь клип вниз (rms<target_rms),
    абсолютный порог тогда съедал бы фрикативы. Энергия по окнам (frame_ms). КОНСЕРВАТИВНО:
    rel_db=-45 режет только настоящую тишину (мягкие окончания ть/сь/х выше неё), guard_ms=110
    оставляет большой зазор - русские слова часто кончаются тихим согласным, его НЕЛЬЗЯ резать.
    """
    if a.size == 0:
        return a
    frame = max(1, int(sr * frame_ms / 1000))
    n = len(a)
    pad = (-n) % frame
    framed = np.pad(a, (0, pad)).reshape(-1, frame)
    energy = np.sqrt((framed ** 2).mean(axis=1) + 1e-12)
    if float(energy.max()) <= 0:
        return a
    thr = float(energy.max()) * (10.0 ** (rel_db / 20.0))
    above = np.where(energy > thr)[0]
    if above.size == 0:
        return a
    g = int(sr * guard_ms / 1000)
    i0 = max(0, int(above[0]) * frame - g)
    i1 = min(n, (int(above[-1]) + 1) * frame + g)
    return a[i0:i1]


def assemble(segments: list[np.ndarray], pauses: list[int], sr: int, head_ms: int = 0) -> np.ndarray:
    """Склейка сегментов с тишиной между ними; head_ms - тишина в голову клипа."""
    out: list[np.ndarray] = []
    if head_ms:
        out.append(np.zeros(int(sr * head_ms / 1000), np.float32))
    for seg, pause in zip(segments, pauses):
        out.append(seg.astype(np.float32))
        if pause:
            out.append(np.zeros(int(sr * pause / 1000), np.float32))
    return np.concatenate(out) if out else np.zeros(1, np.float32)
