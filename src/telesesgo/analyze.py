"""Segmentación en piezas, análisis de sesgo por pieza y cruce entre cadenas."""

from __future__ import annotations

import logging
import re
import sqlite3
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from rapidfuzz import fuzz

from . import context, db, lexicon, prompts, voices
from .config import Config
from .llm import ContextCache, Llm, LlmError
from .schemas import BatchAnalysis, EventMatching, Segmentation, Story, StoryAnalysis
from .transcribe import Line, load_lines

log = logging.getLogger(__name__)

SKIP_SECTIONS = {"tiempo", "deportes"}
SKIP_FORMATS = {"sumario_titulares", "promocion_autopromo"}
QUOTE_MATCH_THRESHOLD = 88


# --- Segmentación ------------------------------------------------------------

def normalize_stories(stories: list[Story], n_lines: int) -> list[Story]:
    """Ordena, recorta a rango válido y elimina solapes de la segmentación del LLM."""
    out: list[Story] = []
    last_end = -1
    for st in sorted(stories, key=lambda s: s.start_line):
        start = max(st.start_line, last_end + 1, 0)
        end = min(st.end_line, n_lines - 1)
        if end < start:
            continue
        out.append(st.model_copy(update={"start_line": start, "end_line": end}))
        last_end = end
    return out


def segment_episode(cfg: Config, conn: sqlite3.Connection, llm: Llm, ep: sqlite3.Row) -> int:
    lines = load_lines(conn, ep["id"])
    if not lines:
        raise LlmError("Transcripción vacía")
    system = prompts.SEGMENT_SYSTEM.format(political_context=context.get(cfg, conn, ep["air_date"], llm))
    legend = voices.legend(conn, ep["id"])
    # Sin nombre de cadena ni de programa: el modelo no debe arrastrar ideas previas sobre el medio.
    content = [{"type": "text", "text": f"Informativo de televisión — emisión del {ep['air_date']}\n\n"
                                        + prompts.render_transcript(lines, legend)}]
    seg, msg = llm.structured(system=system, content=content, output=Segmentation, max_tokens=16000,
                              stage="segment")
    db.log_usage(conn, ep["id"], "segment", msg.model, msg.usage, msg.stop_reason)
    if legend and seg.speakers:  # quién es cada voz, y aprender las voces con nombre para próximos episodios
        voices.apply_llm_ids(conn, ep["id"], seg.speakers)
        voices.learn(cfg, conn, ep["id"], ep["channel"])
    try:  # la copia legible de la transcripción, con los nombres que acaba de poner Gemini
        from .transcribe import export_json
        export_json(cfg, conn, ep["id"])
    except Exception:
        log.exception("No se pudo actualizar el JSON de la transcripción %s", ep["id"])

    stories = normalize_stories(seg.stories, len(lines))
    conn.execute("DELETE FROM stories WHERE episode_id = ?", (ep["id"],))
    for ord_, st in enumerate(stories, start=1):
        start_s, end_s = lines[st.start_line].start, lines[st.end_line].end
        conn.execute(
            "INSERT INTO stories (episode_id, ord, start_line, end_line, start_s, end_s, duration_s, headline, summary,"
            " section, story_format, tags, is_political) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ep["id"], ord_, st.start_line, st.end_line, start_s, end_s, end_s - start_s, st.headline, st.summary,
             st.section, st.story_format, db.dumps(st.tags), int(st.is_political)),
        )
    conn.commit()
    try:  # detector de léxico (sin IA): no debe impedir el análisis si falla
        lexicon.scan_episode(cfg, conn, ep["id"])
    except Exception:
        log.exception("Léxico: fallo en el episodio %s", ep["id"])
    db.set_status(conn, ep["id"], "segmented")
    log.info("Segmentado %s: %d piezas", ep["id"], len(stories))
    return len(stories)


# --- Verificación de citas y exposición ------------------------------------

def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def verify_quote(quote: str, lines: list[Line], line_idx: int | None, lo: int, hi: int) -> tuple[bool, float]:
    """Comprueba que la cita aparece (con tolerancia) cerca de la línea indicada o dentro de la pieza."""
    q = _norm(quote)
    if not q:
        return False, 0.0
    windows = []
    if line_idx is not None and 0 <= line_idx < len(lines):
        windows.append(lines[max(0, line_idx - 1): line_idx + 2])
    windows.append(lines[lo: hi + 1])
    best = 0.0
    for w in windows:
        best = max(best, fuzz.partial_ratio(q, _norm(" ".join(l.text for l in w))))
        if best >= QUOTE_MATCH_THRESHOLD:
            break
    return best >= QUOTE_MATCH_THRESHOLD, round(best, 1)


def locate_line(quote: str, lines: list[Line], hint: int | None, lo: int, hi: int) -> int | None:
    """Línea de la pieza donde está la cita (la indicada por el modelo si encaja, si no la que mejor encaja)."""
    q = _norm(quote)
    if not q:
        return None
    best, best_idx = 0.0, None
    order = ([hint] if hint is not None and lo <= hint <= hi else []) + list(range(lo, hi + 1))
    for i in order:
        if not 0 <= i < len(lines):
            continue
        score = fuzz.partial_ratio(q, _norm(lines[i].text))
        if score > best + 0.5:
            best, best_idx = score, i
        if i == hint and score >= QUOTE_MATCH_THRESHOLD:
            return i
    return best_idx if best >= 70 else None


def attribute(quote: str, line: int | None, llm_speaker: str, llm_voice: str, lines: list[Line], lo: int, hi: int,
              spk_map: dict, actors) -> tuple[str, str, str]:
    """Quién dice la cita y con qué voz (medio | fuente), y de dónde sale la atribución.

    1. Diarización: el rol del hablante de esa línea (presentador/reportero = medio; fuente = fuente).
    2. Actores: si la línea está entre las voice_lines de un actor que habla con voz propia, es una fuente.
    3. Si no, lo que dijo el modelo.
    """
    idx = locate_line(quote, lines, line, lo, hi)
    if idx is not None and lines[idx].speaker and lines[idx].speaker in spk_map:
        row = spk_map[lines[idx].speaker]
        if row["role"] in voices.MEDIA_ROLES:
            return row["name"] or row["role"], "medio", "diarizacion"
        if row["role"] == "fuente":
            return row["name"] or llm_speaker or "fuente", "fuente", "diarizacion"
    if idx is not None:
        for act in actors:
            if act.speaks_on_air and idx in act.voice_lines:
                return act.name, "fuente", "actores"
    return llm_speaker, llm_voice, "llm"


def line_seconds(lines: list[Line], idxs: list[int], lo: int, hi: int) -> float:
    return round(sum(lines[i].end - lines[i].start for i in set(idxs) if lo <= i <= hi), 2)


# --- Análisis por lotes -------------------------------------------------------
#
# Cada petición lleva varias piezas: las que cuentan un mismo acontecimiento en distintos informativos (el cruce
# se hace antes del análisis) y, el resto, piezas seguidas de una misma edición. Con unas 20 piezas políticas por
# edición, se pasa de una petición por pieza a unas 4-5 por edición, y la misma noticia de todas las cadenas la
# puntúa el mismo modelo en la misma petición.

def _story_excerpt(lines: list[Line], start_line: int, end_line: int) -> str:
    """Transcripción de la pieza y hasta tres líneas a cada lado, conservando los índices originales."""
    lo, hi = max(0, start_line - 3), min(len(lines), end_line + 4)
    return prompts.render_transcript(lines[lo:hi])


def _excerpt_lines(st) -> int:
    return st["end_line"] - st["start_line"] + 7


@dataclass
class Unit:
    """Una petición de análisis: una o varias piezas."""
    stories: list[sqlite3.Row]
    event_label: str | None = None  # si las piezas son el mismo acontecimiento en varios programas
    episode_id: int | None = None   # si todas son de la misma edición (lleva el índice de esa edición)


def _chunks(rows: list[sqlite3.Row], max_pieces: int, max_lines: int) -> list[list[sqlite3.Row]]:
    out, cur, size = [], [], 0
    for r in rows:
        n = _excerpt_lines(r)
        if cur and (len(cur) >= max_pieces or size + n > max_lines):
            out.append(cur)
            cur, size = [], 0
        cur.append(r)
        size += n
    if cur:
        out.append(cur)
    return out


def plan_units(cfg: Config, conn: sqlite3.Connection, todo: list[sqlite3.Row]) -> list[Unit]:
    """Agrupa las piezas pendientes en peticiones: primero por acontecimiento común, luego por edición."""
    c = cfg.llm
    max_pieces, max_lines = max(1, c.batch_max_pieces), max(1, c.batch_max_lines)
    by_event: dict[int, list] = defaultdict(list)
    rest: list[sqlite3.Row] = []
    for r in todo:
        if c.batch_by_event and r["event_id"] is not None:
            by_event[r["event_id"]].append(r)
        else:
            rest.append(r)
    labels = {}
    if by_event:
        marks = ",".join("?" * len(by_event))
        labels = dict(conn.execute(f"SELECT id, label FROM events WHERE id IN ({marks})", list(by_event)).fetchall())
    units: list[Unit] = []
    for ev_id, rows in by_event.items():
        if len({r["episode_id"] for r in rows}) < 2:  # un solo programa pendiente: va con su edición
            rest.extend(rows)
            continue
        rows = sorted(rows, key=lambda r: (r["episode_id"], r["ord"]))
        for chunk in _chunks(rows, max_pieces, max_lines):
            units.append(Unit(chunk, event_label=labels.get(ev_id)))
    by_ep: dict[int, list] = defaultdict(list)
    for r in rest:
        by_ep[r["episode_id"]].append(r)
    for ep_id, rows in by_ep.items():
        for chunk in _chunks(sorted(rows, key=lambda r: r["ord"]), max_pieces, max_lines):
            units.append(Unit(chunk, episode_id=ep_id))
    return units


def _legend_for(legend: str, lines: list[Line]) -> str:
    """Solo las voces que aparecen en este fragmento (para no repetir la leyenda entera en cada pieza)."""
    if not legend:
        return ""
    labels = {voices.short_label(ln.speaker) for ln in lines if ln.speaker}
    rows = legend.splitlines()
    keep = [r for r in rows[1:] if r.startswith("- ") and r[2:].split(":", 1)[0] in labels]
    return "\n".join([rows[0], *keep]) if keep else ""


def program_codes(conn: sqlite3.Connection, air_date: str) -> dict[str, str]:
    """Código anónimo (P1, P2…) de cada programa de la fecha; el mismo en el cruce y en el análisis."""
    rows = conn.execute("SELECT DISTINCT program, channel FROM episodes WHERE air_date = ? ORDER BY channel, program",
                        (air_date,)).fetchall()
    return {r["program"]: f"P{i}" for i, r in enumerate(rows, start=1)}


class _Material:
    """Transcripciones, leyendas de voces y programas de las ediciones implicadas (cargadas una vez)."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self._lines: dict[int, list[Line]] = {}
        self._legend: dict[int, str] = {}
        self._episodes: dict[int, sqlite3.Row] = {}
        self._codes: dict[str, dict[str, str]] = {}

    def lines(self, ep_id: int) -> list[Line]:
        if ep_id not in self._lines:
            self._lines[ep_id] = load_lines(self.conn, ep_id)
        return self._lines[ep_id]

    def legend(self, ep_id: int) -> str:
        if ep_id not in self._legend:
            self._legend[ep_id] = voices.legend(self.conn, ep_id)
        return self._legend[ep_id]

    def episode(self, ep_id: int) -> sqlite3.Row:
        if ep_id not in self._episodes:
            self._episodes[ep_id] = self.conn.execute("SELECT * FROM episodes WHERE id = ?", (ep_id,)).fetchone()
        return self._episodes[ep_id]

    def code(self, ep_id: int) -> str:
        ep = self.episode(ep_id)
        if ep["air_date"] not in self._codes:
            self._codes[ep["air_date"]] = program_codes(self.conn, ep["air_date"])
        return self._codes[ep["air_date"]].get(ep["program"], "P?")

    def outline(self, ep_id: int) -> str:
        rows = self.conn.execute("SELECT ord, section, headline, summary FROM stories WHERE episode_id = ? ORDER BY ord",
                                 (ep_id,)).fetchall()
        legend = self.legend(ep_id)
        return ("Índice de piezas de la edición (solo contexto; no usar como evidencia):\n"
                + "\n".join(f"{r['ord']}. [{r['section']}] {r['headline']} — {r['summary'] or ''}" for r in rows)
                + (f"\n\n{legend}" if legend else ""))


def unit_task(unit: Unit, mat: _Material, air_date: str) -> str:
    event = unit.event_label is not None
    note = ""
    if event:
        note = prompts.ANALYSIS_EVENT_NOTE.format(label=unit.event_label or "sin etiqueta",
                                                  programs=len({s["episode_id"] for s in unit.stories}))
    parts = [prompts.ANALYSIS_BATCH_TASK.format(air_date=air_date, n=len(unit.stories), event_note=note)]
    for n, st in enumerate(unit.stories, start=1):
        lines = mat.lines(st["episode_id"])
        lo, hi = max(0, st["start_line"] - 3), min(len(lines), st["end_line"] + 4)
        # La edición entera ya lleva su leyenda en el índice; en los lotes por acontecimiento va con cada pieza.
        legend = _legend_for(mat.legend(st["episode_id"]), lines[lo:hi]) if event else ""
        parts.append(prompts.ANALYSIS_PIECE.format(
            n=n, program=f" · Programa {mat.code(st['episode_id'])}" if event else "",
            start_line=st["start_line"], end_line=st["end_line"], headline=st["headline"], section=st["section"],
            story_format=st["story_format"], legend=legend, transcript=prompts.render_transcript(lines[lo:hi])))
    return "\n".join(parts)


def _call_unit(llm: Llm, system: str, cached: ContextCache | None, unit: Unit, task: str):
    max_tokens = min(64000, 12000 * len(unit.stories))
    return llm.structured(system=system, content=[{"type": "text", "text": task}], output=BatchAnalysis,
                          max_tokens=max_tokens, cached_context=cached, stage="analyze")


# --- Reglas aplicadas en código (iguales para todas las cadenas) -----------------

@dataclass
class _Checked:
    quote: str
    note: str
    line: int | None
    verified: bool
    score: float
    speaker: str
    voice: str
    source: str


GOV_BLOCS = {"gobierno", "partido_gobierno", "socio_gobierno"}
OPP_BLOCS = {"oposicion"}
TONE_BLOCS = {"tone_government": GOV_BLOCS, "tone_opposition": OPP_BLOCS}


def target_bloc(target: str | None, actors) -> str | None:
    """'tone_government' | 'tone_opposition' | None: a qué bloque se dirige una expresión, según el bloque que el propio
    modelo dio a los actores de la pieza (que sale del contexto político de la fecha)."""
    t = _norm(target or "")
    if not t:
        return None
    for act in actors:
        name = _norm(act.name)
        if name and (name == t or name in t or t in name):
            for key, blocs in TONE_BLOCS.items():
                if act.bloc in blocs:
                    return key
            return None
    if "gobierno" in t and not any(w in t for w in ("autonom", "regional", "comunidad", "junta", "generalitat", "xunta")):
        return "tone_government"
    if "oposicion" in t:
        return "tone_opposition"
    return None


def _rule_scores(a: StoryAnalysis, checked: dict[str, list[_Checked]],
                 loaded: dict[str, list[tuple[_Checked, str]]] | None = None) -> tuple[dict[str, int | None], list[str]]:
    """Puntuaciones tras aplicar las reglas de evidencia, iguales para todos los bloques:
    - sin ninguna cita verificada, una puntuación distinta de 0 pasa a 0;
    - la orientación ideológica necesita una cita verificada con la voz del propio informativo;
    - un ±2 en tono necesita una cita verificada del informativo; si solo hay citas de fuentes, se queda en ±1
      (la selección de fuentes puede inclinar una pieza, pero no tanto como la voz propia);
    - lenguaje cargado verificado del propio informativo hacia un bloque, todo con la misma connotación, y tono 0
      hacia ese bloque: el tono pasa a ±1 (el modelo vio el tratamiento pero no lo llevó a la nota). Las expresiones
      cargadas del medio cuentan también como evidencia del tono."""
    loaded = loaded or {}
    out, notes = {}, []
    for key, dim, label in (("tone_government", a.tone_government, "tono hacia el Gobierno"),
                            ("tone_opposition", a.tone_opposition, "tono hacia la oposición"),
                            ("lean", a.ideological_lean, "orientación")):
        score = dim.score
        terms = loaded.get(key, [])
        if score not in (None, 0):
            ok = [c for c in checked[key] if c.verified] + [c for c, _ in terms]
            media = [c for c in ok if c.voice == "medio"]
            if not ok:
                notes.append(f"{label}: {score:+d} → 0 (ninguna cita verificada)")
                score = 0
            elif key == "lean" and not media:
                notes.append(f"{label}: {score:+d} → 0 (sin cita verificada del propio informativo)")
                score = 0
            elif abs(score) == 2 and not media:
                new = 1 if score > 0 else -1
                notes.append(f"{label}: {score:+d} → {new:+d} (solo citas de fuentes)")
                score = new
        elif terms and len({conn_ for _, conn_ in terms}) == 1:
            new = -1 if terms[0][1] == "negativa" else 1
            notes.append(f"{label}: {score if score is not None else 'null'} → {new:+d} (lenguaje cargado del informativo: "
                         + ", ".join(f"«{c.quote}»" for c, _ in terms[:3]) + ")")
            score = new
        out[key] = score
    return out, notes


def store_analysis(cfg: Config, conn: sqlite3.Connection, story: sqlite3.Row, lines: list[Line],
                   a: StoryAnalysis, model: str) -> None:
    lo, hi = story["start_line"], story["end_line"]
    sid = story["id"]
    conn.execute("DELETE FROM evidence WHERE story_id = ? AND dimension != 'lexicon'", (sid,))
    conn.execute("DELETE FROM story_actors WHERE story_id = ?", (sid,))
    spk_map = voices.speaker_map(conn, story["episode_id"])

    def check(quote: str, note: str, line, speaker: str, voice: str) -> _Checked:
        ok, score = verify_quote(quote, lines, line, lo, hi)
        who, how, src = attribute(quote, line, speaker, voice, lines, lo, hi, spk_map, a.actors)
        return _Checked(quote, note, line, ok, score, who, how, src)

    def insert(dimension: str, c: _Checked, **extra) -> None:
        conn.execute(
            "INSERT INTO evidence (story_id, dimension, quote, note, line_idx, verified, match_score, speaker, voice,"
            " voice_source, kind, connotation, target, alternative) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (sid, dimension, c.quote, c.note, c.line, int(c.verified), c.score, c.speaker, c.voice, c.source,
             extra.get("kind"), extra.get("connotation"), extra.get("target"), extra.get("alternative")),
        )

    checked: dict[str, list[_Checked]] = {}
    for dim, quotes in (("lean", a.ideological_lean.evidence), ("tone_government", a.tone_government.evidence),
                        ("tone_opposition", a.tone_opposition.evidence), ("frame", a.frame_evidence)):
        checked[dim] = [check(q.quote, q.note, q.line, q.speaker, q.voice) for q in quotes]
        for c in checked[dim]:
            insert(dim, c)
    rule_notes: list[str] = []
    dropped = 0
    loaded: dict[str, list[tuple[_Checked, str]]] = defaultdict(list)
    for t in a.loaded_language:
        if not (t.neutral_alternative or "").strip():  # sin alternativa neutra no hay lenguaje cargado
            dropped += 1
            continue
        c = check(t.quote, t.explanation, t.line, t.speaker, t.voice)
        insert("loaded_language", c, kind=t.kind, connotation=t.connotation, target=t.target,
               alternative=t.neutral_alternative)
        key = target_bloc(t.target, a.actors)
        if key and c.verified and c.voice == "medio":
            loaded[key].append((c, t.connotation))
    if dropped:
        rule_notes.append(f"lenguaje cargado: {dropped} expresión(es) sin alternativa neutra descartada(s)")
    scores, score_notes = _rule_scores(a, checked, loaded)
    rule_notes = score_notes + rule_notes

    media_editorial = 0
    for q in a.editorializing_evidence:
        c = check(q.quote, q.note, q.line, q.speaker, q.voice)
        insert("editorializing", c, kind=q.kind)
        media_editorial += c.voice == "medio" and c.verified
    # Opinión propia solo con una cita verificada en voz del medio: que opine una fuente no es editorializar.
    editorializing = a.editorializing and media_editorial > 0
    if a.editorializing and not editorializing:
        rule_notes.append("opinión propia → no (ninguna cita verificada del propio informativo)")
    if rule_notes:
        log.info("Pieza %s, reglas de evidencia: %s", sid, "; ".join(rule_notes))

    seen: set[int] = set()
    for act in a.actors:
        actor_id = db.upsert_actor(conn, act.name.strip(), act.kind, act.affiliation, act.bloc)
        if actor_id in seen:  # el LLM puede repetir un actor; nos quedamos con la primera aparición
            continue
        seen.add(actor_id)
        conn.execute(
            "INSERT INTO story_actors (story_id, actor_id, role, bloc, speaks_on_air, voice_seconds, mention_seconds,"
            " mention_count, tone, tone_rationale) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (sid, actor_id, act.role, act.bloc, int(act.speaks_on_air), line_seconds(lines, act.voice_lines, lo, hi),
             line_seconds(lines, act.mention_lines, lo, hi),
             len({i for i in act.mention_lines if lo <= i <= hi}), act.tone, act.tone_rationale),
        )

    conf = {"baja": 0.33, "media": 0.66, "alta": 1.0}[a.lean_confidence]
    conn.execute(
        "UPDATE stories SET ideological_lean = ?, lean_confidence = ?, tone_government = ?, tone_opposition = ?,"
        " primary_frame = ?, source_balance = ?, editorializing = ?, analysis_json = ?, analysis_model = ?,"
        " prompt_version = ?, rule_notes = ? WHERE id = ?",
        (scores["lean"], conf, scores["tone_government"], scores["tone_opposition"], a.primary_frame,
         a.source_balance, int(editorializing), a.model_dump_json(), model, cfg.llm.prompt_version,
         db.dumps(rule_notes) if rule_notes else None, sid),
    )
    conn.commit()


def needs_analysis(cfg: Config, r: sqlite3.Row) -> bool:
    """Piezas que reciben análisis detallado (sumarios, promociones, tiempo y deportes nunca)."""
    if r["section"] in SKIP_SECTIONS or r["story_format"] in SKIP_FORMATS:
        return False
    return cfg.llm.analyze_non_political or bool(r["is_political"])


def pending_stories(cfg: Config, conn: sqlite3.Connection, episode_ids: list[int], force: bool = False) -> list[sqlite3.Row]:
    if not episode_ids:
        return []
    marks = ",".join("?" * len(episode_ids))
    rows = conn.execute(f"SELECT * FROM stories WHERE episode_id IN ({marks}) ORDER BY episode_id, ord",
                        episode_ids).fetchall()
    return [r for r in rows if needs_analysis(cfg, r)
            and (force or r["analysis_json"] is None or r["prompt_version"] != cfg.llm.prompt_version)]


def analyze_stories(cfg: Config, conn: sqlite3.Connection, llm: Llm, todo: list[sqlite3.Row],
                    on_progress=None) -> tuple[set[int], set[int]]:
    """Analiza esas piezas por lotes. Devuelve (ids analizados, ids fallidos). Las de un lote que falla o que el
    modelo no devuelve se reintentan una a una."""
    if not todo:
        return set(), set()
    mat = _Material(conn)
    dates = {mat.episode(r["episode_id"])["air_date"] for r in todo}
    systems = {d: prompts.ANALYSIS_SYSTEM.format(political_context=context.get(cfg, conn, d, llm)) for d in dates}
    caches: dict[int, ContextCache] = {}

    def cache_for(unit: Unit) -> ContextCache | None:
        if unit.episode_id is None:
            return None
        if unit.episode_id not in caches:  # instrucciones + índice de la edición, comunes a sus lotes
            ep = mat.episode(unit.episode_id)
            caches[unit.episode_id] = llm.cache_context(system=systems[ep["air_date"]], content=[{
                "type": "text", "text": mat.outline(unit.episode_id)}])
        return caches[unit.episode_id]

    done, failed = set(), set()
    total = len(todo)

    def progress():
        if on_progress:
            on_progress(len(done) + len(failed), total)

    def run(units: list[Unit], retry: bool) -> list[Unit]:
        """Lanza las peticiones; devuelve las piezas que hay que repetir una a una."""
        again: list[Unit] = []
        jobs = []
        for u in units:
            air_date = mat.episode(u.stories[0]["episode_id"])["air_date"]
            jobs.append((u, systems[air_date], cache_for(u), unit_task(u, mat, air_date)))
        with ThreadPoolExecutor(max_workers=max(1, cfg.llm.max_workers)) as pool:
            futures = {pool.submit(_call_unit, llm, system, cached, u, task): u for u, system, cached, task in jobs}
            for fut in as_completed(futures):
                u = futures[fut]
                ep_of = {s["id"]: s["episode_id"] for s in u.stories}
                try:
                    result, msg = fut.result()
                except LlmError as exc:
                    if len(u.stories) > 1 and not retry:
                        log.warning("Lote de %d piezas fallido (%s); se repiten una a una", len(u.stories), exc)
                        again.extend(Unit([s], episode_id=s["episode_id"]) for s in u.stories)
                    else:
                        for s in u.stories:
                            log.error("Pieza %s: %s", s["id"], exc)
                            failed.add(s["id"])
                        progress()
                    continue
                db.log_usage(conn, ep_of[u.stories[0]["id"]], "analyze", msg.model, msg.usage, msg.stop_reason)
                got: dict[int, StoryAnalysis] = {}
                for item in result.analyses:
                    if 1 <= item.piece <= len(u.stories) and item.piece not in got:
                        got[item.piece] = item.analysis
                if len(u.stories) == 1 and not got and len(result.analyses) == 1:
                    got[1] = result.analyses[0].analysis  # una sola pieza con un número mal puesto
                for n, st in enumerate(u.stories, start=1):
                    if n in got:
                        store_analysis(cfg, conn, st, mat.lines(st["episode_id"]), got[n], msg.model)
                        done.add(st["id"])
                    elif retry or len(u.stories) == 1:
                        log.error("Pieza %s: el modelo no devolvió su análisis", st["id"])
                        failed.add(st["id"])
                    else:
                        again.append(Unit([st], episode_id=st["episode_id"]))
                progress()
        return again

    try:
        units = plan_units(cfg, conn, todo)
        log.info("Análisis: %d piezas en %d peticiones (%d por acontecimiento común)", total, len(units),
                 sum(u.event_label is not None for u in units))
        again = run(units, retry=False)
        if again:
            log.info("Se repiten %d piezas una a una", len(again))
            run(again, retry=True)
    finally:
        for c in caches.values():
            c.close()
    return done, failed


def _finish_episodes(conn: sqlite3.Connection, episode_ids: list[int], todo: list[sqlite3.Row], failed: set[int]) -> None:
    for ep_id in episode_ids:
        n_failed = sum(1 for r in todo if r["episode_id"] == ep_id and r["id"] in failed)
        if n_failed:
            db.set_status(conn, ep_id, "segmented", error=f"{n_failed} piezas sin analizar")
        else:
            db.set_status(conn, ep_id, "analyzed")


def analyze_episodes(cfg: Config, conn: sqlite3.Connection, llm: Llm, episode_ids: list[int], force: bool = False,
                     on_progress=None) -> int:
    """Analiza las piezas pendientes de esas ediciones (agrupando la misma noticia de distintas ediciones si ya
    se ha hecho el cruce). `on_progress(hechas, total)` se llama tras cada petición."""
    todo = pending_stories(cfg, conn, episode_ids, force)
    done, failed = analyze_stories(cfg, conn, llm, todo, on_progress)
    _finish_episodes(conn, episode_ids, todo, failed)
    log.info("Analizadas %d/%d piezas de %d ediciones", len(done), len(todo), len(episode_ids))
    return len(done)


def analyze_episode(cfg: Config, conn: sqlite3.Connection, llm: Llm, ep: sqlite3.Row, force: bool = False,
                    on_progress=None) -> int:
    return analyze_episodes(cfg, conn, llm, [ep["id"]], force, on_progress)


# --- Cruce entre cadenas -----------------------------------------------------

def match_events(cfg: Config, conn: sqlite3.Connection, llm: Llm, air_date: str) -> int:
    rows = conn.execute(
        "SELECT s.id, e.channel, e.program, s.section, s.headline, s.summary FROM stories s"
        " JOIN episodes e ON e.id = s.episode_id WHERE e.air_date = ? AND s.story_format NOT IN ('sumario_titulares', 'promocion_autopromo')"
        " AND s.section != 'tiempo' ORDER BY e.channel, s.ord",
        (air_date,),
    ).fetchall()
    if len({r["program"] for r in rows}) < 2:
        log.info("%s: menos de dos programas con piezas; no hay nada que cruzar", air_date)
        return 0
    # Programas anonimizados: para agrupar noticias basta con saber si dos piezas son de programas distintos.
    codes = program_codes(conn, air_date)
    listing = "\n".join(f"{r['id']} | {codes[r['program']]} | {r['section']} | {r['headline']} | {r['summary']}" for r in rows)
    result, msg = llm.structured(system=prompts.MATCH_SYSTEM, content=[{"type": "text", "text": f"Fecha: {air_date}\n\n{listing}"}],
                                 output=EventMatching, max_tokens=16000, stage="match")
    db.log_usage(conn, None, "match", msg.model, msg.usage, msg.stop_reason)

    valid = {r["id"] for r in rows}
    old = [r["id"] for r in conn.execute("SELECT id FROM events WHERE air_date = ?", (air_date,))]
    if old:
        marks = ",".join("?" * len(old))
        conn.execute(f"UPDATE stories SET event_id = NULL WHERE event_id IN ({marks})", old)
        conn.execute(f"DELETE FROM events WHERE id IN ({marks})", old)
    assigned: set[int] = set()
    n = 0
    for ev in result.events:
        ids = [i for i in dict.fromkeys(ev.story_ids) if i in valid and i not in assigned]
        if len(ids) < 2:
            continue
        cur = conn.execute("INSERT INTO events (air_date, label, section) VALUES (?, ?, ?)", (air_date, ev.label, ev.section))
        conn.executemany("UPDATE stories SET event_id = ? WHERE id = ?", [(cur.lastrowid, i) for i in ids])
        assigned.update(ids)
        n += 1
    conn.commit()
    log.info("%s: %d acontecimientos comunes", air_date, n)
    return n
