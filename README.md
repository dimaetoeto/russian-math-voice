# russian-math-voice

Prepares Russian maths sentences for text-to-speech, so that a cloned voice reads labels, stress and pauses correctly.

```text
$ russian-math-voice "Отрезок AB - высота, угол равен 90 градусам."
```

Speech models stumble on school maths: they skip a single letter "O", read "AB" in English, put the stress on the wrong syllable and rush through short phrases. This is the text part of the pipeline that I use to voice my maths videos. No voice recordings or models are included.

## Quick start

You need [uv](https://docs.astral.sh/uv/).

```bash
uv run russian-math-voice "Отрезок AB - высота, угол равен 90 градусам."
uv run --extra stress russian-math-voice --stress "Синус острого угла равен половине."
```

The output is the spoken text and its clauses, each with a speed and a pause. The second command downloads the stress model on the first run.

## The whole pipeline

1. **Script.** One sentence is one unit. Subtitles use the original text and never see the marks below.
2. **Text** (`text.py`). Dashes become commas, Latin labels become Russian letter names, digits become words.
3. **Stress** (`stress.py`). [ruaccent](https://github.com/Den4ikAI/ruaccent) marks every word, a lexicon of maths terms fills the gaps, and a `force` list overrides wrong marks.
4. **Clauses** (`phrasing.py`). For F5-TTS the sentence is cut at punctuation, short openings join the next clause, short clauses are slowed down, and silence is added by rule.
5. **Synthesis.** Any engine that clones a voice from a reference clip. I used F5-TTS and later Qwen3-TTS.
6. **Best take** (`takes.py`). Generate several takes, drop those with recognition errors, and choose the one closest to the real voice.
7. **Check.** [tts-extra-speech](https://github.com/dimaetoeto/tts-extra-speech) finds words that the model added on its own.

## What I learned

- F5-TTS swallows a single vowel. Doubling the letter name and keeping it inside a long phrase helped.
- Trim silence by a threshold relative to the clip. A fixed threshold cuts quiet word endings.
- Put the hash of the text rules into the cache key. Otherwise the video keeps the old sound after a fix.
- A zero-shot clone sometimes drifts to another voice. Choosing the best of 6 takes was more reliable than one take.

## Limits

- Comments in the code are mostly in Russian, like the texts it works with.
- The rules were tuned by ear for one voice. Check them on yours.
- `takes.py` needs a CUDA GPU. I use it on rented machines, and the tests here cover only its text functions.
- Digits become words in the nominative case. Write "двух точек" yourself if you need another case.
- Clone only your own voice or a voice whose owner agreed.

## Tests

`uv run pytest`

## Licence

[MIT](LICENSE). Much of the code was written by AI coding agents (Claude Code and Codex) under my direction.

## По-русски

Подготовка школьной математики к озвучке клонированным голосом: названия букв, ударения, паузы, выбор лучшего дубля. Записей голоса и моделей здесь нет.
