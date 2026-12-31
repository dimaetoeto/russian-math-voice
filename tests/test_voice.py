import numpy as np
import pytest

from russian_math_voice import assemble, normalize_text, split_clauses, trim_edges
from russian_math_voice.cli import prepare
from russian_math_voice.takes import _cer, mark


def test_labels_are_spelled_the_russian_way():
    assert normalize_text("Треугольник ABC", "ru", {}, doubled_letters=False) == "Треугольник а бэ цэ"
    assert normalize_text("точка O лежит", "ru", {}) == "точка ОО лежит"


def test_dash_numbers_and_lexicon():
    assert normalize_text("Синус - это 2", "ru", {"синус": "с+инус"}) == "С+инус, это два"


def test_empty_text_is_an_error():
    with pytest.raises(ValueError):
        normalize_text("  ", "ru", {})


def test_short_openings_join_the_next_clause_and_decimals_survive():
    clauses = split_clauses("Итак, катет равен половине гипотенузы. Ответ равен 2.5 сантиметра.")
    assert clauses[0][0].startswith("Итак, катет") and clauses[-1] == ("Ответ равен 2.5 сантиметра.", 0)


def test_trim_and_assemble():
    sr = 24000
    tone = np.sin(np.arange(sr) / 20).astype(np.float32)
    clip = np.concatenate([np.zeros(sr, np.float32), tone, np.zeros(sr, np.float32)])
    cut = trim_edges(clip, sr)
    assert sr <= len(cut) <= sr * 1.3
    assert len(assemble([tone, tone], [400, 0], sr)) == 2 * sr + int(sr * 0.4)


def test_marks_only_on_chosen_words():
    assert mark("С+инус угл+а", frozenset({"синус"}), ()) == "Си\u0301нус угла"


def test_prepare_uses_the_lexicon():
    assert "г+ип" in prepare("гипербола")["spoken"] or "гип+ербола" in prepare("гипербола")["spoken"]


def test_character_error_rate():
    assert _cer("синус", "синус") == 0 and _cer("синус", "минус") == pytest.approx(0.2)
