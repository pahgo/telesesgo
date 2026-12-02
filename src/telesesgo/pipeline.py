"""`telesesgo run`: el pipeline completo de un día (y una franja) con progreso legible.

Orden y solapes:
  1. Busca las ediciones del día en cada fuente.
  2. Descarga en paralelo (a una carpeta temporal del disco local) y la GPU transcribe cada episodio
     en cuanto termina su descarga.
  3. En cuanto un episodio está transcrito, Gemini lo segmenta en otro hilo, mientras la GPU sigue con
     el siguiente.
  4. Cruza la misma noticia entre cadenas (con todas las ediciones segmentadas).
  5. Analiza por lotes: la misma noticia de todas las cadenas en una petición y el resto en grupos de
     piezas seguidas de cada edición. Después, observaciones e informe HTML.
"""

from __future__ import annotations

import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

from . import db
from .config import Config
from .sources import MADRID

EDITION_ALIASES = {
    "mediodia": "mediodia", "mediodía": "mediodia", "mañana": "mediodia", "manana": "mediodia", "tarde": "mediodia",
    "14h": "mediodia", "15h": "mediodia", "td1": "mediodia",
    "noche": "noche", "20h": "noche", "21h": "noche", "td2": "noche",
}
FULL_DAY = {"dia", "día", "completo", "todo", "todas", "ambas", "all"}
EDITION_LABEL = {"mediodia": "mediodía", "noche": "noche"}


def parse_edition(text: str | None) -> set[str] | None:
    """None = día completo."""
    if text is None or text.strip().lower() in FULL_DAY:
        return None
    key = text.strip().lower()
    if key not in EDITION_ALIASES:
        raise ValueError(f"Edición no reconocida: {text!r}. Usa mañana/mediodía, noche o día.")
    return {EDITION_ALIASES[key]}


def parse_date(text: str | None, today: date | None = None) -> date:
    """None o 'ayer' = ayer (hora de Madrid). Acepta YYYY-MM-DD, DD/MM/YYYY, DD-MM-YYYY, 'hoy' y 'anteayer'."""
    today = today or datetime.now(MADRID).date()
    if text is None:
        return today - timedelta(days=1)
    t = text.strip().lower()
    rel = {"hoy": 0, "ayer": 1, "anteayer": 2}
    if t in rel:
        return today - timedelta(days=rel[t])
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", t):
        return date.fromisoformat(t)
    m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{2}|\d{4})", t)
    if m:
        d, mth, y = map(int, m.groups())
        return date(y + 2000 if y < 100 else y, mth, d)
    raise ValueError(f"Fecha no reconocida: {text!r}. Usa AAAA-MM-DD (p. ej. 2026-11-16), DD/MM/AAAA, hoy o ayer.")


def resolve_args(first: str | None, second: str | None) -> tuple[date, set[str] | None]:
    """Los dos argumentos posicionales en cualquier orden: `run 2026-11-16 noche`, `run noche`, `run`."""
    day_txt, ed_txt = first, second
    if first is not None and second is None:
        try:
            parse_edition(first)
            day_txt, ed_txt = None, first
        except ValueError:
            pass
    elif first is not None and second is not None:
        try:
            parse_edition(first)
            day_txt, ed_txt = second, first
        except ValueError:
            pass
    return parse_date(day_txt), parse_edition(ed_txt)


class Progress:
    """Salida de progreso legible y segura entre hilos."""

    def __init__(self, stream=None):
        self.stream = stream or sys.stdout
        self.t0 = time.monotonic()
        self.lock = threading.Lock()

    def _clock(self) -> str:
        m, s = divmod(int(time.monotonic() - self.t0), 60)
        return f"{m:02d}:{s:02d}"

    def say(self, msg: str, mark: str = " ") -> None:
        with self.lock:
            print(f"[{self._clock()}] {mark} {msg}", file=self.stream, flush=True)

    def phase(self, msg: str) -> None:
        with self.lock:
            print(f"\n[{self._clock()}] == {msg}", file=self.stream, flush=True)

    def ok(self, msg): self.say(msg, "✓")
    def fail(self, msg): self.say(msg, "✗")
    def warn(self, msg): self.say(msg, "!")


def _name(ep) -> str:
    return f"{ep['program']} ({ep['channel']}, id {ep['id']})"


def _hint(error: str | None) -> str:
    if not error:
        return ""
    if "registered users" in error or "--cookies" in error:
        return " → Atresplayer exige iniciar sesión para esta edición (ver cookies_file en la guía del README)"
    if "GEMINI_API_KEY" in error:
        return " → falta la clave de Gemini en .env"
    return f" → {error.splitlines()[0][:160]}"


def _row(conn, ep_id):
    return conn.execute("SELECT * FROM episodes WHERE id = ?", (ep_id,)).fetchone()


def _llm_episode(cfg: Config, llm, ep_id: int, p: Progress) -> None:
    """Segmenta un episodio en su propio hilo (con su propia conexión SQLite). El análisis va después del cruce."""
    from .analyze import needs_analysis, segment_episode
    from .cli import _step

    conn = db.connect(cfg.db_path)
    try:
        ep = _row(conn, ep_id)
        name = _name(ep)
        if ep["status"] == "transcribed":
            if cfg.llm.auto_political_context:
                from . import context
                if context.info(conn, ep["air_date"]) is None:
                    context.get(cfg, conn, ep["air_date"], llm)
                    row = context.info(conn, ep["air_date"])
                    if row is None:
                        p.warn("Contexto político: no se pudo generar (se usa una ficha anterior o la de config.yaml)")
                    else:
                        (p.ok if row["method"] == "busqueda" else p.warn)(
                            f"Contexto político: {context.METHOD_LABEL.get(row['method'], row['method'])}"
                            f" → {context.context_file(cfg, ep['air_date'])}")
            p.say(f"Gemini segmenta {name}…")
            if not _step(conn, ep, "segment", lambda: segment_episode(cfg, conn, llm, ep)):
                p.fail(f"Segmentación de {name}{_hint(_row(conn, ep_id)['error'])}")
                return
        ep = _row(conn, ep_id)
        if ep["status"] == "segmented":
            rows = conn.execute("SELECT * FROM stories WHERE episode_id = ?", (ep_id,)).fetchall()
            p.ok(f"Segmentado {name}: {len(rows)} piezas, {sum(needs_analysis(cfg, r) for r in rows)} políticas a analizar")
    finally:
        conn.close()


def reset_analysis(conn: sqlite3.Connection, ids: list[int]) -> int:
    """Borra segmentación y análisis (y los cruces del día) de esos episodios y los deja como transcritos."""
    if not ids:
        return 0
    m = ",".join("?" * len(ids))
    days = [r[0] for r in conn.execute(f"SELECT DISTINCT air_date FROM episodes WHERE id IN ({m})", ids)]
    with conn:
        conn.execute(f"DELETE FROM evidence WHERE story_id IN (SELECT id FROM stories WHERE episode_id IN ({m}))", ids)
        conn.execute(f"DELETE FROM story_actors WHERE story_id IN (SELECT id FROM stories WHERE episode_id IN ({m}))", ids)
        conn.execute(f"DELETE FROM stories WHERE episode_id IN ({m})", ids)
        for d in days:
            conn.execute("UPDATE stories SET event_id = NULL WHERE event_id IN (SELECT id FROM events WHERE air_date = ?)", (d,))
            conn.execute("DELETE FROM events WHERE air_date = ?", (d,))
        n = conn.execute(f"UPDATE episodes SET status = 'transcribed', error = NULL WHERE id IN ({m})"
                         " AND status IN ('segmented', 'analyzed')", ids).rowcount
    return n


def run_day(cfg: Config, conn: sqlite3.Connection, day: date, editions: set[str] | None, *,
            use_llm: bool = True, redo: bool = False, p: Progress | None = None) -> int:
    """Devuelve 0 si todo fue bien, 1 si hubo fallos o no había nada que procesar."""
    from .cli import _download_and_transcribe, write_reports
    from .ingest import discover_date

    p = p or Progress()
    run_started = datetime.now(MADRID).isoformat(timespec="seconds")
    label = " y ".join(EDITION_LABEL[e] for e in sorted(editions)) if editions else "día completo"
    print(f"telesesgo · {day.isoformat()} · {label}", flush=True)

    # 0. Cliente de Gemini antes de descargar nada: si falta la clave, se avisa ya.
    llm = None
    if use_llm:
        from .llm import Llm, LlmError
        try:
            llm = Llm(cfg.llm)
            llm.seed_quota(conn)
        except LlmError as exc:
            p.warn(f"{exc}. Se descargará y transcribirá, pero no se analizará.")

    # 1. Descubrimiento
    p.phase("1/6 Buscando ediciones")

    def on_source(src, n, err):
        if err:
            p.fail(f"{src.program}: no se pudo consultar ({err[:120]})")
        elif n:
            p.ok(f"{src.program}: encontrada")
        else:
            p.warn(f"{src.program}: no hay edición de ese día en la web de la cadena")

    ids = discover_date(cfg, conn, day, editions, on_source)
    if not ids:
        p.fail("No hay ninguna edición que procesar.")
        return 1
    if redo:
        n = reset_analysis(conn, ids)
        p.say(f"--rehacer: borrado el análisis de {n} ediciones (se conservan audio y transcripción)")

    # 1b. Contexto político de la fecha (Gemini). Si falta, se genera con la primera segmentación, cuando ya hay
    # titulares transcritos por si la búsqueda de Google no está disponible.
    if llm and cfg.llm.auto_political_context:
        from . import context
        if redo:
            conn.execute("DELETE FROM political_contexts WHERE air_date = ?", (day.isoformat(),))
            conn.commit()
        row = context.info(conn, day.isoformat())
        if row is not None:
            p.ok(f"Contexto político: ya estaba ({context.METHOD_LABEL.get(row['method'], row['method'])})")
        else:
            p.say("Contexto político: Gemini lo preparará antes de segmentar la primera edición")

    # 2-3. Descarga + transcripción (GPU) con el análisis (Gemini) solapado
    p.phase(f"2/6 Descarga, transcripción{' y segmentación' if llm else ''} de {len(ids)} ediciones")
    for ep_id in ids:
        ep = _row(conn, ep_id)
        if ep["status"] == "analyzed":
            p.ok(f"{_name(ep)}: ya estaba analizada")
        elif ep["status"] != "discovered":
            p.say(f"{_name(ep)}: ya en estado «{ep['status']}», se continúa desde ahí")

    # Un hilo por episodio: cuántas peticiones van a la vez y con qué modelo lo deciden la cola con prioridad
    # (la segmentación pasa delante del análisis) y el router de cuotas de `Llm`.
    pool = ThreadPoolExecutor(max_workers=max(2, len(ids)), thread_name_prefix="llm") if llm else None
    futures = []
    submitted: set[int] = set()

    def submit(ep_id: int) -> None:
        if pool and ep_id not in submitted:
            submitted.add(ep_id)
            futures.append(pool.submit(_llm_episode, cfg, llm, ep_id, p))

    from .cli import diarize_one

    def pending_transcribed():
        """Lo que ya estaba transcrito: diarizar si falta y pasarlo a Gemini (mientras se descarga lo demás)."""
        for ep_id in ids:
            if _row(conn, ep_id)["status"] in ("transcribed", "segmented"):
                diarize_one(cfg, conn, ep_id, p)
                submit(ep_id)

    try:
        _download_and_transcribe(cfg, conn, ids, transcribe=True, on_transcribed=submit, progress=p,
                                 while_downloading=pending_transcribed)
        for f in futures:
            f.result()
    finally:
        if pool:
            pool.shutdown(wait=True)

    # 4. Cruce: antes del análisis, para analizar juntas las versiones de la misma noticia
    p.phase("3/6 Cruce entre cadenas")
    day_s = day.isoformat()
    segmented = conn.execute(
        "SELECT count(DISTINCT program) FROM episodes WHERE air_date = ? AND status IN ('segmented', 'analyzed')", (day_s,)
    ).fetchone()[0]
    if not llm:
        p.warn("Sin Gemini: no se cruza.")
    elif segmented < 2:
        p.warn(f"Solo hay {segmented} programa(s) segmentado(s) ese día: no hay nada que cruzar.")
    else:
        from .analyze import match_events
        t0, started, ok = time.monotonic(), datetime.now(MADRID).isoformat(timespec="seconds"), False
        try:
            n = match_events(cfg, conn, llm, day_s)
            ok = True
            p.ok(f"{n} noticias comunes entre {segmented} programas")
        except Exception as exc:
            p.fail(f"Cruce: {exc} (se analiza cada edición por separado)")
        db.log_timing(conn, "match", time.monotonic() - t0, ok, air_date=day_s, started_at=started)

    # 5. Análisis por lotes
    p.phase("4/6 Análisis")
    if llm:
        _analyze_all(cfg, conn, llm, ids, p)
    else:
        p.warn("Sin Gemini: no se analiza.")

    p.phase("5/6 Observaciones por franja")
    write_notes_for(cfg, conn, llm, day.isoformat(), editions, p)

    p.phase("6/6 Informe")
    write_reports(cfg, conn, [day.isoformat()])
    if llm and (usage := llm.quota_summary()):
        p.say(f"Peticiones a Gemini: {usage}")

    return _summary(conn, ids, run_started, p, done_status="analyzed" if llm else "transcribed")


def _analyze_all(cfg: Config, conn, llm, ids: list[int], p: Progress) -> None:
    """Analiza por lotes las piezas pendientes de las ediciones segmentadas y registra el tiempo de cada una."""
    from .analyze import analyze_stories, pending_stories, plan_units
    from .analyze import _finish_episodes

    eps = [i for i in ids if _row(conn, i)["status"] == "segmented"]
    todo = pending_stories(cfg, conn, eps)
    if not eps:
        p.say("No hay ediciones pendientes de análisis.")
        return
    units = plan_units(cfg, conn, todo)
    p.say(f"Gemini analiza {len(todo)} piezas de {len(eps)} ediciones en {len(units)} peticiones"
          f" ({sum(u.event_label is not None for u in units)} con la misma noticia de varias cadenas)")
    step = max(1, len(todo) // 5)
    last = [0]

    def on_progress(done, total):
        if done == total or done - last[0] >= step:
            last[0] = done
            p.say(f"  {done}/{total} piezas analizadas")

    t0, started = time.monotonic(), datetime.now(MADRID).isoformat(timespec="seconds")
    try:
        done, failed = analyze_stories(cfg, conn, llm, todo, on_progress)
    except Exception as exc:
        p.fail(f"Análisis: {exc}")
        for i in eps:
            db.set_status(conn, i, "segmented", error=f"análisis: {str(exc)[:200]}")
        return
    _finish_episodes(conn, eps, todo, failed)
    elapsed = time.monotonic() - t0
    # El tiempo se reparte entre las ediciones según sus piezas, para el resumen por programa.
    for i in eps:
        share = sum(1 for r in todo if r["episode_id"] == i) / max(1, len(todo))
        db.log_timing(conn, "analyze", elapsed * share, not any(r["id"] in failed for r in todo if r["episode_id"] == i),
                      episode_id=i, air_date=_row(conn, i)["air_date"], started_at=started)
    for i in eps:
        ep = _row(conn, i)
        if ep["status"] == "analyzed":
            p.ok(f"Análisis de {_name(ep)} terminado")
        else:
            p.warn(f"{_name(ep)}: {ep['error']} (se reintentarán en la próxima ejecución)")


def write_notes_for(cfg: Config, conn, llm, day: str, editions: set[str] | None, p: Progress) -> None:
    """Observaciones de Gemini para cada franja pedida que tenga al menos un programa analizado."""
    from .notes import FRANJAS, write_edition_notes
    if not llm:
        p.warn("Sin Gemini: no se escriben observaciones.")
        return
    if not cfg.llm.write_notes:
        p.say("Observaciones desactivadas (llm.write_notes: false).")
        return
    for slug in sorted(editions or FRANJAS, key=list(FRANJAS).index):
        franja = FRANJAS[slug]
        t0, started, ok = time.monotonic(), datetime.now(MADRID).isoformat(timespec="seconds"), False
        try:
            path = write_edition_notes(cfg, conn, llm, day, franja)
            ok = True
            if path:
                p.ok(f"Observaciones de {franja.lower()}: {path.name}")
            else:
                p.warn(f"{franja}: ningún programa analizado; sin observaciones.")
        except Exception as exc:
            p.fail(f"Observaciones de {franja.lower()}: {exc}")
        db.log_timing(conn, "notes", time.monotonic() - t0, ok, air_date=day, started_at=started, detail=franja)


def _summary(conn, ids, run_started, p: Progress, done_status: str = "analyzed") -> int:
    finished = {"transcribed", "segmented", "analyzed"} if done_status == "transcribed" else {"analyzed"}
    marks = ",".join("?" * len(ids))
    times = {}
    for r in conn.execute(f"SELECT episode_id, step, sum(seconds) s FROM step_timings WHERE started_at >= ?"
                          f" AND episode_id IN ({marks}) GROUP BY episode_id, step", [run_started, *ids]):
        times.setdefault(r["episode_id"], {})[r["step"]] = r["s"]
    print(f"\nResumen (total {p._clock()}):", flush=True)
    print(f"  {'programa':<30} {'estado':<12} {'piezas':>6}  descarga  transcr.  voces     análisis", flush=True)
    bad = 0
    for ep_id in ids:
        ep = _row(conn, ep_id)
        t = times.get(ep_id, {})
        n = conn.execute("SELECT count(*), count(analysis_json) FROM stories WHERE episode_id = ?", (ep_id,)).fetchone()

        def fmt(*steps):
            s = sum(t.get(x, 0) for x in steps)
            return f"{s / 60:5.1f} min" if s else "      –  "

        ok = ep["status"] in finished
        bad += not ok
        print(f"  {ep['program'][:30]:<30} {ep['status']:<12} {n[1]:>3}/{n[0]:<3} {fmt('download')} {fmt('transcribe')}"
              f" {fmt('diarize')} {fmt('segment', 'analyze')}", flush=True)
        if not ok and ep["error"]:
            print(f"      {_hint(ep['error']).removeprefix(' → ')}", flush=True)
    return 1 if bad else 0
