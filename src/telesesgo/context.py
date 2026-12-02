"""Contexto político de cada fecha, generado por Gemini con la búsqueda de Google.

Los prompts necesitan saber quién es Gobierno, socio u oposición y qué cargo tiene cada persona, y eso cambia con
el tiempo. En lugar de mantenerlo a mano en config.yaml, se pide a Gemini una ficha factual de la fecha de emisión,
buscando en Google lo vigente ese día. Se guarda en la tabla political_contexts y en data/context/<fecha>.md (para
revisarla) y se reutiliza en todas las etapas de esa fecha.

Orden de preferencia:
1. Gemini con búsqueda de Google (`llm.political_context_search`; requiere facturación, desactivada por defecto).
2. Wikipedia (gratis): Gemini elige qué artículos leer a partir de los titulares del día; se descargan en su versión
   de esa fecha (wiki.py) y Gemini redacta la ficha con ellos y con los titulares. Dos peticiones por fecha.
3. Gemini solo con los titulares de los informativos transcritos de ese día y su conocimiento.
4. La ficha válida más reciente de los 21 días anteriores.
5. El texto de `political_context` en config.yaml, si lo hay. `political_context` también se puede usar como nota
manual: se añade al final del contexto generado.

La ficha no incluye nada sobre las cadenas (propiedad, grupo, orientación): el análisis es ciego.
"""

from __future__ import annotations

import json
import re
import logging
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from . import db, prompts
from .config import Config
from .schemas import PoliticalContext

log = logging.getLogger(__name__)

_lock = threading.Lock()  # los hilos de cada episodio no deben generar el mismo contexto a la vez

_search_unavailable = False  # si la búsqueda falla (p. ej. sin cuota), no se reintenta en esta ejecución

METHOD_LABEL = {"busqueda": "Gemini con búsqueda de Google",
                "wikipedia": "Gemini a partir de Wikipedia (versión de esa fecha) y los titulares del día",
                "titulares": "Gemini a partir de los titulares del día (sin búsqueda)",
                "sin_busqueda": "Gemini sin búsqueda (puede estar desfasado)", "manual": "config.yaml (manual)"}
HEADLINE_LINES = 60     # primeras líneas de cada informativo: sumario y primeras noticias
MAX_PREVIOUS_DAYS = 21  # antigüedad máxima de una ficha anterior reutilizable
MAX_WIKI_PAGES = 12
# Artículos que nunca se leen: el análisis es ciego y la ficha no debe decir nada de los medios.
MEDIA_WORDS = ("televisión", "television", "rtve", "atresmedia", "antena 3", "lasexta", "la sexta", "mediaset",
               "telecinco", "cuatro (canal", "telediario", "noticias", "periódico", "periodista", "cadena", "radio")


def context_file(cfg: Config, date: str) -> Path:
    return cfg.data_dir / "context" / f"{date}.md"


_UNKNOWN = {"", "unconfirmed", "desconocido", "sin confirmar", "no confirmado", "n/a", "null"}


def _known(text: str | None) -> bool:
    return (text or "").strip().lower() not in _UNKNOWN


def render(ctx: PoliticalContext) -> str:
    """Texto compacto que se inyecta en los prompts."""
    regions = [r for r in ctx.regional_governments if _known(r.president)]
    unconfirmed = list(ctx.unconfirmed) + [f"Gobierno de {r.community}" for r in ctx.regional_governments
                                           if not _known(r.president)]
    out = [f"Situación política de España a {ctx.reference_date} (ficha factual generada automáticamente):",
           f"- Gobierno de España: {ctx.national_government}"]
    if ctx.government_parties:
        out.append(f"- Partidos del Gobierno: {', '.join(ctx.government_parties)}")
    if ctx.parliamentary_partners:
        out.append(f"- Apoyos parlamentarios habituales del Gobierno: {', '.join(ctx.parliamentary_partners)}")
    if ctx.opposition_parties:
        out.append(f"- Oposición estatal: {', '.join(ctx.opposition_parties)}")
    if ctx.key_figures:
        out.append("- Cargos: " + "; ".join(f"{f.name} ({f.role}{', ' + f.party if f.party else ''})" for f in ctx.key_figures))
    if regions:
        out.append("- Gobiernos autonómicos: " + "; ".join(
            f"{r.community}: {r.president} ({', '.join(p for p in r.parties if _known(p)) or 'sin confirmar'})"
            for r in regions))
    if ctx.current_affairs:
        out.append("- Actualidad política:")
        out += [f"  · {a}" for a in ctx.current_affairs]
    if ctx.classification_notes:
        out.append("- Notas para clasificar actores:")
        out += [f"  · {n}" for n in ctx.classification_notes]
    if unconfirmed:
        out.append("- Sin confirmar (no lo des por cierto): " + "; ".join(unconfirmed))
    out.append("- Esta ficha describe cargos y hechos institucionales; no dice nada sobre las cadenas de televisión ni "
               "presupone que ninguna tenga una orientación política.")
    out.append("- Si una pieza contradice esta ficha en un cargo o una alianza, prevalece lo que diga la pieza.")
    return "\n".join(out)


def _stored(conn: sqlite3.Connection, date: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM political_contexts WHERE air_date = ?", (date,)).fetchone()


def _with_manual(cfg: Config, text: str, method: str) -> str:
    extra = (cfg.political_context or "").strip()
    if extra and method != "manual":
        text += "\nNotas manuales (config.yaml):\n" + extra
    return text


def _headlines(conn: sqlite3.Connection, date: str) -> str:
    """Comienzo de cada informativo transcrito de esa fecha, sin decir de qué cadena es."""
    blocks = []
    eps = conn.execute("SELECT id FROM episodes WHERE air_date = ? ORDER BY aired_at, id", (date,)).fetchall()
    for i, ep in enumerate(eps, start=1):
        rows = conn.execute("SELECT text FROM transcript_lines WHERE episode_id = ? ORDER BY idx LIMIT ?",
                            (ep["id"], HEADLINE_LINES)).fetchall()
        if rows:
            blocks.append(f"--- Informativo {i} ---\n" + " ".join(r["text"].strip() for r in rows))
    return "\n\n".join(blocks)


def _is_media(title: str, cfg: Config) -> bool:
    t = title.lower()
    names = {s.channel.lower() for s in cfg.sources} | {s.program.lower() for s in cfg.sources}
    return any(w in t for w in MEDIA_WORDS) or any(n and n in t for n in names)


def _wikipedia(cfg: Config, conn: sqlite3.Connection, llm, date: str, headlines: str) -> tuple[str, list[dict]]:
    """Gemini propone artículos; se descargan en su versión de esa fecha. Devuelve (texto, fuentes)."""
    from . import wiki
    from .llm import LlmError
    from .schemas import WikipediaTitles

    titles: list[str] = []
    try:
        res, msg = llm.structured(system=prompts.CONTEXT_SYSTEM, output=WikipediaTitles, max_tokens=2000, stage="context",
                                  content=[{"type": "text", "text": prompts.CONTEXT_WIKI_TITLES_TASK.format(
                                      date=date, headlines=headlines or "(no hay titulares transcritos)")}])
        db.log_usage(conn, None, "context", msg.model, msg.usage, msg.stop_reason)
        titles = res.titles
    except LlmError as exc:
        log.warning("Contexto político de %s: Gemini no propuso artículos (%s); se usan los básicos", date, exc)
    # Siempre: quién preside, las generales del año y la lista de presidentes autonómicos (solo esa sección).
    base = {"Presidente del Gobierno de España": None, f"Elecciones generales de España de {date[:4]}": None,
            "Comunidad autónoma": ("presidentes de las comunidades",)}
    titles = [t for t in dict.fromkeys([*base, *titles]) if t.strip() and not _is_media(t, cfg)][:MAX_WIKI_PAGES]

    blocks, sources, seen = [], [], set()
    for title in titles:
        try:
            page = (wiki.page_at(title, date, only_sections=base[title], max_chars=12000) if base.get(title)
                    else wiki.page_at(title, date))
        except Exception as exc:  # red, Wikipedia caída...: se sigue con los demás
            log.warning("Wikipedia «%s»: %s", title, exc)
            continue
        if page is None or page.revid in seen or _is_media(page.title, cfg):
            continue
        seen.add(page.revid)
        blocks.append(f"--- {page.title} (versión del {page.timestamp[:10]}) ---\n{page.text}")
        sources.append({"title": f"Wikipedia: {page.title} ({page.timestamp[:10]})", "url": page.url})
    log.info("Contexto político de %s: %d artículos de Wikipedia", date, len(blocks))
    return "\n\n".join(blocks), sources


def _party_key(name: str) -> str:
    """«EH Bildu (Oskar Matute)» → «eh bildu»; sirve para comparar listas de partidos."""
    return re.sub(r"\s*\(.*?\)\s*", " ", name).strip().lower()


def tidy(ctx: PoliticalContext) -> PoliticalContext:
    """Un partido del Gobierno o de sus apoyos no puede estar también en la oposición (el modelo a veces copia la lista
    de candidaturas). Se deja constancia en las notas."""
    inside = {_party_key(p) for p in ctx.government_parties + ctx.parliamentary_partners}
    keep, moved = [], []
    for p in ctx.opposition_parties:
        (moved if _party_key(p) in inside else keep).append(p)
    if not moved:
        return ctx
    notes = ctx.classification_notes + [
        "Quitados de la oposición por figurar en el Gobierno o entre sus apoyos: " + ", ".join(moved)]
    return ctx.model_copy(update={"opposition_parties": keep, "classification_notes": notes})


def _usable(ctx: PoliticalContext) -> bool:
    """Descarta fichas vacías (p. ej. «la fecha es futura, no hay datos»)."""
    return bool(ctx.government_parties) and bool(ctx.opposition_parties)


def generate(cfg: Config, conn: sqlite3.Connection, llm, date: str) -> sqlite3.Row | None:
    """Pide la ficha a Gemini (con búsqueda y, si falla, a partir de los titulares del día) y la guarda."""
    global _search_unavailable
    from .llm import LlmError

    attempts = []
    # La búsqueda con salida JSON requiere Gemini 3 o posterior (Gemma y Gemini 2.x no la combinan).
    search_models = [m for m in llm.models_for("context") if m.startswith("gemini-") and not m.startswith("gemini-2")]
    if cfg.llm.political_context_search and search_models and not _search_unavailable:
        attempts.append(("busqueda", prompts.CONTEXT_TASK.format(date=date), True, search_models))
    headlines = _headlines(conn, date)
    if cfg.llm.political_context_wikipedia:
        attempts.append(("wikipedia", None, False, None))  # el texto se prepara solo si hace falta
    if headlines:
        attempts.append(("titulares", prompts.CONTEXT_TASK_HEADLINES.format(date=date, headlines=headlines), False, None))
    for method, task, search, models in attempts:
        wiki_sources: list[dict] = []
        if method == "wikipedia":
            wikipedia, wiki_sources = _wikipedia(cfg, conn, llm, date, headlines)
            if not wikipedia:
                continue
            task = prompts.CONTEXT_TASK_WIKI.format(date=date, wikipedia=wikipedia,
                                                    headlines=headlines or "(no hay titulares transcritos)")
        try:
            ctx, msg = llm.structured(system=prompts.CONTEXT_SYSTEM, content=[{"type": "text", "text": task}],
                                      output=PoliticalContext, max_tokens=12000, stage="context", search=search,
                                      models=models, fail_fast=search)
        except LlmError as exc:
            log.warning("Contexto político de %s (%s): %s", date, method, exc)
            if search:
                _search_unavailable = True
            continue
        db.log_usage(conn, None, "context", msg.model, msg.usage, msg.stop_reason)
        ctx = tidy(ctx)
        if not _usable(ctx):
            log.warning("Contexto político de %s (%s): ficha sin Gobierno u oposición; se descarta", date, method)
            continue
        sources = (getattr(msg, "sources", None) or []) + wiki_sources
        text = render(ctx)
        if method == "titulares":
            text = ("AVISO: ficha generada sin búsqueda, a partir de los titulares del día y del conocimiento del modelo; "
                    "lo marcado como sin confirmar puede estar desfasado.\n" + text)
        conn.execute(
            "INSERT OR REPLACE INTO political_contexts (air_date, text, data_json, method, model, sources_json, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (date, text, ctx.model_dump_json(), method, msg.model, json.dumps(sources, ensure_ascii=False),
             datetime.now().isoformat(timespec="seconds")))
        conn.commit()
        _write_file(cfg, date, text, method, msg.model, sources)
        log.info("Contexto político de %s generado (%s, %s, %d fuentes)", date, method, msg.model, len(sources))
        return _stored(conn, date)
    return None


def _previous(conn: sqlite3.Connection, date: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM political_contexts WHERE air_date < ? AND air_date >= date(?, ?)"
        " AND method IN ('busqueda', 'wikipedia', 'titulares')"
        " ORDER BY air_date DESC LIMIT 1", (date, date, f"-{MAX_PREVIOUS_DAYS} day")).fetchone()


def _write_file(cfg: Config, date: str, text: str, method: str, model: str, sources: list[dict]) -> None:
    path = context_file(cfg, date)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Contexto político · {date}", "", f"*{METHOD_LABEL.get(method, method)} · {model}*", "", "```", text, "```"]
    if sources:
        lines += ["", "## Fuentes consultadas", ""] + [f"- [{s['title']}]({s['url']})" for s in sources]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def get(cfg: Config, conn: sqlite3.Connection, date: str, llm=None, *, refresh: bool = False) -> str:
    """Contexto político para los prompts de esa fecha. Lo genera si falta y hay `llm`."""
    if not cfg.llm.auto_political_context:
        return (cfg.political_context or "").strip()
    row = None if refresh else _stored(conn, date)
    if row is None and llm is not None:
        with _lock:
            row = None if refresh else _stored(conn, date)  # otro hilo pudo generarlo mientras se esperaba
            if row is None:
                row = generate(cfg, conn, llm, date)
    if row is not None:
        return _with_manual(cfg, row["text"], row["method"])
    prev = _previous(conn, date)
    if prev is not None:
        log.warning("Contexto político de %s: no se pudo generar; se reutiliza el del %s", date, prev["air_date"])
        return _with_manual(cfg, f"AVISO: ficha del {prev['air_date']}, reutilizada para el {date}.\n" + prev["text"],
                            prev["method"])
    if (cfg.political_context or "").strip():
        log.warning("Contexto político de %s: no se pudo generar; se usa el de config.yaml", date)
        return cfg.political_context.strip()
    log.warning("Contexto político de %s: no disponible; los prompts van sin él", date)
    return ""


def info(conn: sqlite3.Connection, date: str) -> sqlite3.Row | None:
    """Fila guardada (para el informe), o None."""
    return _stored(conn, date)
