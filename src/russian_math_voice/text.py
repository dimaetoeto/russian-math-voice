"""Turns a Russian maths sentence into text that a speech model reads correctly.

The order matters: dashes, Latin labels, numbers, automatic stress, lexicon, forced corrections.
Only the speech path sees the result. Subtitles keep the original text.
"""
from __future__ import annotations

import re
import sys
import unicodedata
from typing import Mapping

# Latin labels of points and segments are read the way a teacher says them: A, C, ABC.
LATIN_SPOKEN: dict[str, str] = {
    "a": "а", "b": "бэ", "c": "цэ", "d": "дэ", "e": "е", "f": "эф",
    "g": "гэ", "h": "аш", "i": "и", "j": "йот", "k": "ка", "l": "эль",
    "m": "эм", "n": "эн", "o": "о", "p": "пэ", "q": "ку", "r": "эр",
    "s": "эс", "t": "тэ", "u": "у", "v": "вэ", "w": "дубльвэ",
    "x": "икс", "y": "+игрек", "z": "зэт",
}

_LATIN_RUN = re.compile(r"[A-Za-z]+")
# Тире как разделитель (с пробелами по бокам) F5 читает рваной паузой. Запятая даёт
# естественную короткую паузу с правильной интонацией.
_DASH = re.compile(r"\s+[-–—]\s+")

# Имена латинских букв, чьё произношение - ОДНА гласная (a->а, o->о, e->е, i->и, u->у):
# в потоке речи такая буква проглатывается. Выводим её ЗАГЛАВНОЙ кириллицей -> F5 включает
# spell-mode и произносит букву чётко (подтверждено ухом: «вектор А», «точка О»). Согласные
# имена (бэ/цэ/эм...) многозвучны - слышны и строчными, а заглавными F5 читает их по ЗВУКУ
# (Б->«б», а нужно «бэ»), поэтому их НЕ трогаем.
_VOWEL_LETTER_NAMES = {"а", "е", "ё", "и", "о", "у", "ы", "э", "ю", "я"}


def _plain_letter(ch: str) -> str:
    """Имя буквы без удвоения: для qwen3 (удвоение +АА/бээ - костыль F5, Qwen читает имя целиком)."""
    return LATIN_SPOKEN.get(ch.lower(), ch.lower())


def _spoken_letter(ch: str) -> str:
    """Имя латинской буквы для озвучки. Гласные-имена УДВАИВАЕМ заглавными (a->АА, o->ОО):
    spell-mode + физическая длительность, иначе одиночную гласную F5 глотает даже в контексте
    (подтверждено ухом: одиночная А/О не слышна, удвоенная +АА/+ОО - слышна). Согласные-имена
    удваивают КОНЕЧНУЮ гласную (бэ->бээ, цэ->цээ) - тоже длительность, ruaccent ставит ударение."""
    name = LATIN_SPOKEN.get(ch.lower(), ch.lower())
    if name in _VOWEL_LETTER_NAMES:
        return (name + name).upper()
    if name and name[-1] in _VOWEL_LETTER_NAMES:
        return name + name[-1]
    return name


def expand_latin_labels(text: str, doubled: bool = True) -> str:
    """Латинские метки точек/векторов -> русские имена букв, СКЛЕЕННЫЕ с фразой.

    Изоляцию (запятые вокруг одиночной буквы) УБРАЛИ: короткий изолированный фрагмент F5
    отдаёт тишиной (подтверждено и доками F5: очень короткий ввод обрезается). Гласные-имена
    (a->А, o->О) идут заглавными (spell-mode, слышно чётко); согласные - строчным именем.
    Многобуквенная метка: имена через пробел (AB -> «А бэ»). Латиница = всегда метка,
    кириллические союзы/предлоги (и/а) это не затрагивает.
    """
    letter = _spoken_letter if doubled else _plain_letter

    def repl(match: re.Match[str]) -> str:
        run = match.group(0)
        return " ".join(letter(ch) for ch in run)

    return _LATIN_RUN.sub(repl, text)


_VOWELS_RU = "аеёиоуыэюя"


def pad_label_tail(gen_text: str) -> str:
    """F5 обрезает последнюю гласную короткой фразы, если та кончается буквой-меткой
    (одиночная «А»/«О» или короткое имя согласной «бэ/цэ/дэ»). Добавляем хвостовое
    многоточие - модель ДОГОВАРИВАЕТ гласную (tail-энергия 0.10 -> 0.75, замер letter_ab3),
    а trim_edges потом срежет добавленную тишину. Пэддинг ТОЧЕЧНЫЙ: трогаем только клаузу,
    кончающуюся меткой, остальной звук не меняем (без регрессий уже одобренного голоса)."""
    core = gen_text.strip().rstrip(".,;:!?…").rstrip()
    words = core.split()
    if not words:
        return gen_text
    last = re.sub(r"[^А-Яа-яЁё]", "", words[-1])
    risky = len(last) == 1 or (2 <= len(last) <= 3 and last[-1].lower() in _VOWELS_RU)
    return f"{core}..." if risky else gen_text


def _numbers_to_words_ru(text: str) -> str:
    """Страховка: оставшиеся цифры -> слова (в нарративе числа обычно уже словами).
    num2words даёт только именительный кардинал (род/падеж не угадывает: «2 точки» -> «два»,
    а нужно «две»), поэтому это fallback - числа лучше писать словами в спеке."""
    if not re.search(r"\d", text):
        return text
    try:
        from num2words import num2words
    except Exception:
        print(f"warning: цифры в тексте, но num2words не установлен, оставлены как есть: {text!r}",
              file=sys.stderr)
        return text
    # не трогаем точку между цифрами (десятичные) - режется отдельно; берём целочисленные прогоны
    return re.sub(r"\d+", lambda m: num2words(int(m.group(0)), lang="ru"), text)


def normalize_text(
    text: str,
    language: str,
    lexicon: Mapping[str, str],
    overrides: Mapping[str, str] | None = None,
    accent: bool = False,
    accent_workdir: str | None = None,
    accent_overrides: Mapping[str, str] | None = None,
    doubled_letters: bool = True,
) -> str:
    value = unicodedata.normalize("NFC", text)
    value = re.sub(r"\s+", " ", value).strip()
    if not value:
        raise ValueError("Text is empty after normalization")

    if language == "ru":
        value = _DASH.sub(", ", value)
        value = expand_latin_labels(value, doubled=doubled_letters)
        # чистка запятых после изоляции меток: «, ,» -> «,», «,.» -> «.», ведущая запятая
        value = re.sub(r"\s*,(\s*,)+", ",", value)
        value = re.sub(r"\s*,\s*([.!?;:])", r"\1", value)
        value = re.sub(r"^\s*,\s*", "", value)
        value = re.sub(r"\s+,", ",", value)
        # запятая СРАЗУ после одиночной метки глушит её -> убираем, чтобы за буквой шли слова
        value = re.sub(r"(,\s[а-яёА-ЯЁ])\s*,(?=\s*[а-яёА-ЯЁ])", r"\1", value)
        value = _numbers_to_words_ru(value)

        if accent:
            try:
                from . import stress as _accent
                value = _accent.accentize(value, workdir=accent_workdir)
            except Exception as exc:  # нет модели/сети - не валим синтез, идём без ударений
                print(f"warning: акцентизатор недоступен, текст без '+': {exc}", file=sys.stderr)

        # Словарь как FALLBACK-заполнение: guard (?<![\w+])...(?![\w+]) метит только слова
        # БЕЗ '+', т.е. не конфликтует с ruaccent, а лишь закрывает то, что он пропустил.
        replacements = dict(lexicon)
        if overrides:
            replacements.update(overrides)
        for source in sorted(replacements, key=len, reverse=True):
            pattern = re.compile(rf"(?<![\w+]){re.escape(source)}(?![\w+])", re.IGNORECASE)
            replacement = replacements[source]

            def replace_match(match: re.Match[str], replacement: str = replacement) -> str:
                if match.group(0)[0].isupper():
                    return replacement[0].upper() + replacement[1:]
                return replacement

            value = pattern.sub(replace_match, value)

        # Force-override: насильно правит конкретные слова даже если ruaccent их ударил.
        if accent and accent_overrides:
            from . import stress as _accent
            value = _accent.apply_overrides(value, accent_overrides)
    return value
