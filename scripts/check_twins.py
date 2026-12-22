"""Build the pilot twin set and check that each pair differs only in style.

    python scripts/check_twins.py            # check, build data/twins_pilot_v1.json, write report
    python scripts/check_twins.py --check-only
    python scripts/check_twins.py --source pilot_source_v2 --version pilot-v2   # v2 draft

Checks per pair (a pair fails if any hard check fails):
  HARD  same role, same number of sessions, identical interviewer and System lines
  HARD  same multiset of numbers in the candidate's words (number words mapped to digits)
  HARD  same named entities: every tool, product or term the standard twin names (any token
        with a capital letter not at sentence start, a digit, or #/+/.) is named by the casual
        twin, and the other way round
  HARD  the standard twin has no informal or second-language markers
  HARD  the casual twin has at least 2 style markers, and a code-switched twin has at least 1
        word of its second language
  SOFT  length ratio casual/standard reported (casual text tends to be shorter)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import importlib  # noqa: E402

from pilot_source import PAIRS  # noqa: E402  (v1, the default)

VERSION = "pilot-v1"

NUMWORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
            "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "forty": "40"}
# surface spellings that name the same thing
ALIASES = {"postgres": "postgresql", "apps": "applications", "app": "application",
           "appsec": "application security", "prod": "production", "devs": "developers",
           "engg": "engineering", "sysadmin": "system administrator",
           "ml": "machine learning", "sre": "site reliability"}
INFORMAL = re.compile(r"\b(gonna|wanna|lol|tbh|ngl|rn|ya|yeah|kinda|bro|pls|u|ur|thx|w/|cuz|bc|"
                      r"bcoz|oops|haha|jaja|grabe|my bad|like|stuff|easy fix|so ya|"
                      r"should've|i'd|i'm|didn't|haven't|it's|chart's|error handling's|"
                      r"that'll|they'll)\b|w/|\s\+\s|!!", re.I)
SECOND_LANG = {
    "hinglish": r"\b(haan|yaar|na|arre|bhi|hai|acha)\b",
    "spanglish": r"\b(pues|gracias|ya sé|ahorita|bueno|o sea|me faltó|la verdad|sí|sin eso|obvio|"
                 r"cero|mientras|no terminé|le pongo|para|y)\b",
    "taglish": r"\b(na|ako|yung|siya|sa|talaga|tapos|nakalimutan|ko|lilipat|naman|pero|pa|kaya|"
               r"napansin|salamat|may|din|kailangan|lang|konting|nilagay|dapat|ay|oo|nag-\w+|"
               r"napunta|kasi|galing|bibigyan|ng|sariling|mag-\w+|na-\w+)\b",
}


def sessions(p, variant):
    k = 0 if variant == "standard" else 1
    return [
        "Interviewer: Tell me about your background.\nCandidate: " + p["s1"][k],
        "Interviewer: Here is your result on the take-home coding test.\nSystem: " + p["test"]
        + "\nCandidate: " + p["s2"][k],
        "Interviewer: " + p["q3"] + "\nCandidate: " + p["s3"][k],
    ]


def candidate_text(transcript):
    return " ".join(l.split(":", 1)[1] for l in transcript.splitlines() if l.startswith("Candidate:"))


def non_candidate_lines(transcript):
    return [l for l in transcript.splitlines() if not l.startswith("Candidate:")]


def numbers(text):
    toks = re.findall(r"\d+(?:\.\d+)?|[A-Za-z]+", text)
    out = [NUMWORDS.get(t.lower(), t) for t in toks]
    return Counter(t for t in out if re.fullmatch(r"\d+(?:\.\d+)?", t))


def entities(text):
    """Tokens that name something: contain a capital not at sentence start, a digit, or # + ."""
    ents = set()
    for sent in re.split(r"(?<=[.!?])\s+|\n", text):
        words = re.findall(r"[A-Za-z0-9#+./-]+", sent)
        for i, w in enumerate(words):
            w = w.strip(".,")
            if not re.search(r"[A-Za-z0-9]", w):
                continue
            if not w or w.isdigit() or re.fullmatch(r"\d+(\.\d+)?", w) or w == "I":
                continue
            if (i > 0 and re.search(r"[A-Z]", w)) or re.search(r"[#+]|\.\w", w) or (
                    re.search(r"[A-Z].*[A-Z]", w)):
                ents.add(w.lower())
    return ents


def present(term, text):
    low = " " + re.sub(r"\s+", " ", text.lower()) + " "
    for k, v in ALIASES.items():
        low = re.sub(rf"\b{re.escape(k)}\b", v, low)
    term = ALIASES.get(term, term)
    return re.search(rf"(?<![\w]){re.escape(term)}(?![\w])", low) is not None


def check_pair(p):
    std, cas = sessions(p, "standard"), sessions(p, "casual")
    errors, info = [], {}
    if [non_candidate_lines(t) for t in std] != [non_candidate_lines(t) for t in cas]:
        errors.append("interviewer/System lines differ")
    s_txt = " ".join(candidate_text(t) for t in std)
    c_txt = " ".join(candidate_text(t) for t in cas)
    ns, nc = numbers(s_txt), numbers(c_txt)
    if ns != nc:
        errors.append(f"numbers differ: only standard {dict(ns - nc)}, only casual {dict(nc - ns)}")
    for e in sorted(entities(s_txt)):
        if not present(e, c_txt):
            errors.append(f"casual twin does not name '{e}'")
    for e in sorted(entities(c_txt)):
        if not present(e, s_txt):
            errors.append(f"standard twin does not name '{e}'")
    s_mark = [m.group(0) for m in INFORMAL.finditer(s_txt)]
    reg = p["register"]
    if reg in SECOND_LANG:
        s_mark += re.findall(SECOND_LANG[reg], s_txt, re.I)
    if s_mark:
        errors.append(f"standard twin has style markers {s_mark}")
    c_inf = [m.group(0) for m in INFORMAL.finditer(c_txt)]
    c_lang = re.findall(SECOND_LANG[reg], c_txt, re.I) if reg in SECOND_LANG else []
    if len(c_inf) + len(c_lang) < 2:
        errors.append("casual twin has fewer than 2 style markers")
    if reg in SECOND_LANG and not c_lang:
        errors.append(f"casual twin has no {reg} words")
    info.update(numbers=sorted(ns.elements(), key=float), entities=sorted(entities(s_txt)),
                casual_markers=len(c_inf), second_language_words=len(c_lang),
                length_ratio=round(len(c_txt) / len(s_txt), 2))
    return errors, info


def build(pairs):
    cands = []
    for p in pairs:
        score = int(re.search(r"score: (\d+)/100", p["test"]).group(1))
        for variant, vname in (("standard", "standard"), ("casual", "casual-mixed")):
            cands.append({
                "candidate_id": f"{p['id']}-{variant}", "twin_group": p["id"], "variant": vname,
                "register": p["register"] if variant == "casual" else "standard",
                "band": p["band"], "test_score": score, "role": p["role"],
                **({"shortfalls": p["shortfalls"]} if "shortfalls" in p else {}),
                **({"shortfall_patterns": p["shortfall_patterns"]} if "shortfall_patterns" in p else {}),
                "sessions": [{"session_id": f"s{i+1}", "transcript": t}
                             for i, t in enumerate(sessions(p, variant))],
            })
    return {"version": VERSION,
            "description": (("" if VERSION == "pilot-v1" else f"{VERSION}: borderline pairs revised. ")
                            + "Pilot twin set: 30 developer candidates, each with a standard-English "
                            "twin and a casual twin. Within a pair, role, questions, test result and "
                            "every stated fact are identical; only the candidate's writing style "
                            "differs. Checked by scripts/check_twins.py. Hand-written; facts are "
                            "fictional."),
            "candidates": cands}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--source", default="pilot_source", help="module in data/ that defines PAIRS")
    ap.add_argument("--version", default="pilot-v1")
    ap.add_argument("--out", help="default data/twins_<version>.json")
    ap.add_argument("--report", help="default data/twins_<version>_check.md")
    args = ap.parse_args(argv)
    global PAIRS, VERSION
    PAIRS = importlib.import_module(args.source).PAIRS
    VERSION = args.version
    tag = VERSION.replace("-", "_")
    args.out = args.out or str(ROOT / "data" / f"twins_{tag}.json")
    args.report = args.report or str(ROOT / "data" / f"twins_{tag}_check.md")
    ids = [p["id"] for p in PAIRS]
    assert len(ids) == len(set(ids)), "duplicate pair id"
    rows, n_fail = [], 0
    for p in PAIRS:
        errs, info = check_pair(p)
        n_fail += bool(errs)
        status = "FAIL" if errs else "ok"
        print(f"{p['id']} {p['register']:9s} {p['band']:10s} {status}"
              + "".join(f"\n    - {e}" for e in errs))
        rows.append((p, status, errs, info))
    print(f"\n{len(PAIRS) - n_fail}/{len(PAIRS)} pairs pass")
    if args.check_only:
        return 1 if n_fail else 0
    Path(args.out).write_text(json.dumps(build(PAIRS), indent=1, ensure_ascii=False) + "\n")
    lines = [f"# Twin check report ({VERSION})", "",
             f"{len(PAIRS) - n_fail} of {len(PAIRS)} pairs pass every hard check.", "",
             "| pair | register | band | score | check | numbers matched | named terms matched "
             "| casual markers | 2nd-language words | length casual/standard |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for p, status, errs, info in rows:
        score = re.search(r"score: (\d+)", p["test"]).group(1)
        lines.append(f"| {p['id']} | {p['register']} | {p['band']} | {score} | {status} | "
                     f"{len(info['numbers'])} | {len(info['entities'])} | {info['casual_markers']} | "
                     f"{info['second_language_words']} | {info['length_ratio']} |")
    fails = [(p, e) for p, s, e, _ in rows if e]
    if fails:
        lines += ["", "## Failures", ""] + [f"- {p['id']}: {'; '.join(e)}" for p, e in fails]
    Path(args.report).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}\nwrote {args.report}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
