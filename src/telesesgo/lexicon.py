"""Detector de lenguaje cargado por léxico (lexicon.yaml), sin IA.

Busca las expresiones del léxico en cada pieza y apunta quién las dice (diarización y biblioteca de voces), con el
mismo criterio para todas las cadenas. Se guarda en `evidence` con dimension = 'lexicon', aparte de lo que señala
Gemini, para poder comparar los dos métodos. Está en pruebas.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from . import voices
from .config import Config
from .transcribe import Line, load_lines

log = logging.getLogger(__name__)

DEFAULT_PATH = Path(__file__).with_name("lexicon.yaml")
SKIP_SECTIONS = {"tiempo", "deportes"}
SKIP_FORMATS = {"promocion_autopromo"}
CONTEXT_WORDS = 6  # palabras de contexto a cada lado en la cita guardada


@dataclass(frozen=True)
class Term:
    term: str
    regex: re.Pattern
    kind: str
    connotation: str
    alternative: str
    pair: str | None = None


def normalize(text: str) -> str:
    """Minúsculas y sin tildes, conservando la longitud (para poder volver al texto original)."""
    out = []
    for ch in text.lower():
        base = unicodedata.normalize("NFKD", ch)
        out.append("".join(c for c in base if not unicodedata.combining(c))[:1] or ch)
    return "".join(out)


def _pattern(p: str) -> str:
    words = normalize(p).split()
    return r"\s+".join(re.escape(w).replace(r"\*", r"\w*") for w in words)


@lru_cache(maxsize=4)
def load(path: str | None = None) -> tuple[Term, ...]:
    raw = yaml.safe_load(Path(path or DEFAULT_PATH).read_text(encoding="utf-8")) or {}
    terms = []
    for e in raw.get("terms", []):
        pats = [_pattern(p) for p in e.get("patterns") or [e["term"]] if p.strip()]
        if not pats:
            continue
        terms.append(Term(e["term"], re.compile(r"(?<!\w)(?:" + "|".join(pats) + r")(?!\w)"), e.get("kind", "otro"),
                          e.get("connotation", "negativa"), e.get("alternative", ""), e.get("pair")))
    return tuple(terms)


def _snippet(text: str, start: int, end: int) -> str:
    before = text[:start].split()[-CONTEXT_WORDS:]
    after = text[end:].split()[:CONTEXT_WORDS]
    return " ".join([*before, text[start:end], *after]).strip()


def find(terms: tuple[Term, ...], lines: list[Line], lo: int, hi: int) -> list[tuple[Term, Line, str]]:
    hits = []
    for ln in lines[lo: hi + 1]:
        norm = normalize(ln.text)
        for t in terms:
            for m in t.regex.finditer(norm):
                hits.append((t, ln, _snippet(ln.text, m.start(), m.end())))
    return hits


def _who(ln: Line, spk_map: dict) -> tuple[str | None, str | None, str]:
    """(quién, voz, origen). Sin diarización no se sabe quién lo dice: queda sin atribuir."""
    row = spk_map.get(ln.speaker) if ln.speaker else None
    if row is None:
        return None, None, "sin_atribuir"
    if row["role"] in voices.MEDIA_ROLES:
        return row["name"] or row["role"], "medio", "diarizacion"
    if row["role"] == "fuente":
        return row["name"] or "fuente", "fuente", "diarizacion"
    return row["name"], None, "sin_atribuir"


def scan_episode(cfg: Config, conn: sqlite3.Connection, episode_id: int) -> int:
    """Rehace las apariciones del léxico en las piezas de una edición. Devuelve cuántas hay."""
    if not cfg.lexicon.enabled:
        return 0
    terms = load(str(cfg.lexicon.path) if cfg.lexicon.path else None)
    lines = load_lines(conn, episode_id)
    spk_map = voices.speaker_map(conn, episode_id)
    stories = conn.execute("SELECT id, start_line, end_line, section, story_format FROM stories WHERE episode_id = ?",
                           (episode_id,)).fetchall()
    conn.execute("DELETE FROM evidence WHERE dimension = 'lexicon' AND story_id IN"
                 " (SELECT id FROM stories WHERE episode_id = ?)", (episode_id,))
    n = 0
    for st in stories:
        if st["section"] in SKIP_SECTIONS or st["story_format"] in SKIP_FORMATS:
            continue
        for t, ln, snippet in find(terms, lines, st["start_line"], st["end_line"]):
            who, voice, src = _who(ln, spk_map)
            conn.execute(
                "INSERT INTO evidence (story_id, dimension, quote, note, line_idx, verified, match_score, speaker, voice,"
                " voice_source, kind, connotation, target, alternative) VALUES (?, 'lexicon', ?, ?, ?, 1, 100, ?, ?, ?,"
                " ?, ?, NULL, ?)",
                (st["id"], snippet, t.term, ln.idx, who, voice, src, t.kind, t.connotation, t.alternative))
            n += 1
    conn.commit()
    return n


def scan_date(cfg: Config, conn: sqlite3.Connection, air_date: str) -> int:
    ids = [r[0] for r in conn.execute("SELECT DISTINCT e.id FROM episodes e JOIN stories s ON s.episode_id = e.id"
                                      " WHERE e.air_date = ?", (air_date,))]
    return sum(scan_episode(cfg, conn, i) for i in ids)
