"""russian-math-voice "sentence" [--stress] [--qwen] [--json]"""
import argparse
import json
from pathlib import Path

import yaml

from .phrasing import clause_speed, split_clauses
from .takes import mark
from .text import normalize_text

LEXICON = Path(__file__).with_name("lexicon.yaml")


def prepare(text, stress=False, qwen=False, lexicon=LEXICON):
    """Returns the spoken text and the clauses with pauses (ms) and speed."""
    data = yaml.safe_load(Path(lexicon).read_text(encoding="utf-8")) or {}
    words, force = data.get("replacements") or {}, data.get("force") or {}
    spoken = normalize_text(text, "ru", words, accent=stress, accent_overrides=force, doubled_letters=not qwen)
    if qwen:
        spoken = mark(spoken, frozenset(), ("",))
        return {"spoken": spoken, "clauses": [{"text": spoken, "pause_ms": 0, "speed": 1.0}]}
    return {"spoken": spoken, "clauses": [{"text": c, "pause_ms": p, "speed": clause_speed(c)} for c, p in split_clauses(spoken)]}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="russian-math-voice", description="Prepares a Russian maths sentence for a speech model.")
    parser.add_argument("text")
    parser.add_argument("--stress", action="store_true", help="add stress marks with ruaccent (needs the `stress` extra, downloads a model)")
    parser.add_argument("--qwen", action="store_true", help="format for Qwen3-TTS: plain letter names, acute accents, one piece")
    parser.add_argument("--lexicon", default=LEXICON, help="your own YAML with `replacements` and `force`")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = prepare(args.text, args.stress, args.qwen, args.lexicon)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print(result["spoken"])
    for c in result["clauses"]:
        print(f"  speed {c['speed']:.2f}  pause {c['pause_ms']:>3} ms  {c['text']}")


if __name__ == "__main__":
    main()
