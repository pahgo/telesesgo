"""Tests sin red ni API: lógica de post-proceso y flujo completo con un LLM simulado."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from telesesgo import db
from telesesgo.analyze import analyze_episode, line_seconds, match_events, normalize_stories, segment_episode, verify_quote
from telesesgo.config import Config
from telesesgo.schemas import BatchAnalysis, EventMatching, PoliticalContext, Segmentation, StoryAnalysis, WikipediaTitles
from telesesgo.transcribe import Line

LINES = [
    Line(0, 0.0, 5.0, "Buenas tardes, comenzamos el Telediario."),
    Line(1, 5.0, 12.0, "El Gobierno defiende al ministro Marlaska tras las cargas policiales."),
    Line(2, 12.0, 20.0, "Tiene que caer mucha gente, empezando por el ministro Marlaska.", "SPEAKER_01"),
    Line(3, 20.0, 26.0, "Moncloa enmarca esta petición en la campaña electoral y cierra filas."),
    Line(4, 26.0, 33.0, "Y en deportes, el Real Madrid gana su partido."),
]


def test_schemas_are_api_compatible():
    import json

    from telesesgo.llm import gemini_schema
    for model in (Segmentation, StoryAnalysis, EventMatching):
        schema = gemini_schema(model)
        assert schema["type"] == "object"
        assert "$ref" not in json.dumps(schema) and "$defs" not in schema  # referencias resueltas en línea


def test_normalize_stories_removes_overlap_and_clamps():
    seg = Segmentation.model_validate({"stories": [
        _story(3, 10), _story(0, 3),
    ]})
    out = normalize_stories(seg.stories, n_lines=5)
    assert [(s.start_line, s.end_line) for s in out] == [(0, 3), (4, 4)]


def test_verify_quote_tolerates_punctuation_and_accents():
    ok, score = verify_quote("tiene que caer mucha gente empezando por el ministro marlaska", LINES, 2, 1, 3)
    assert ok and score >= 95
    ok, _ = verify_quote("el ministro dimitirá mañana por la tarde", LINES, 2, 1, 3)
    assert not ok


def test_story_excerpt_keeps_only_piece_and_neighboring_lines():
    from telesesgo.analyze import _story_excerpt

    lines = [Line(i, float(i), float(i + 1), f"línea {i}") for i in range(12)]
    excerpt = _story_excerpt(lines, 5, 6)
    assert "[2]" in excerpt and "[9]" in excerpt
    assert "[5]" in excerpt and "[6]" in excerpt
    assert "[1]" not in excerpt and "[10]" not in excerpt


def test_line_seconds_ignores_out_of_range_and_duplicates():
    assert line_seconds(LINES, [2, 2, 4], lo=1, hi=3) == 8.0


# --- Flujo completo con LLM simulado ----------------------------------------

def _story(a, b, section="politica_nacional", fmt="pieza_editada", headline="x"):
    return {"start_line": a, "end_line": b, "headline": headline, "summary": "s", "section": section,
            "story_format": fmt, "tags": ["t"], "is_political": section != "deportes"}


def _loaded(quote, line, speaker="presentador", voice="medio", target="Gobierno", connotation="negativa"):
    return {"quote": quote, "line": line, "speaker": speaker, "voice": voice, "kind": "metafora_hiperbole",
            "connotation": connotation, "target": target, "explanation": "sugiere disciplina de bloque",
            "neutral_alternative": "respalda al ministro"}


def _dim(score, quote=None, line=None):
    ev = [{"quote": quote, "line": line, "speaker": "presentador", "voice": "medio", "note": "n"}] if quote else []
    return {"score": score, "rationale": "r", "evidence": ev}


ANALYSIS = {
    "actors": [
        {"name": "Fernando Grande-Marlaska", "kind": "persona", "affiliation": "PSOE", "bloc": "gobierno",
         "role": "objeto_de_critica", "speaks_on_air": False, "voice_lines": [], "mention_lines": [1, 2, 9],
         "tone": -1, "tone_rationale": "r"},
        {"name": "Ione Belarra", "kind": "persona", "affiliation": "Podemos", "bloc": "socio_gobierno",
         "role": "fuente_con_voz", "speaks_on_air": True, "voice_lines": [2], "mention_lines": [],
         "tone": 0, "tone_rationale": "r"},
    ],
    "ideological_lean": _dim(0),
    "lean_confidence": "media",
    "tone_government": _dim(-1, "cierra filas", 3),
    "tone_opposition": _dim(None),
    "primary_frame": "conflicto",
    "secondary_frames": ["estrategia_juego_politico"],
    "frame_rationale": "r",
    "frame_evidence": [{"quote": "enmarca esta petición en la campaña electoral", "line": 3, "speaker": "presentador",
                        "voice": "medio", "note": "n"}],
    "source_balance": "desequilibrado",
    "missing_perspectives": ["sindicatos policiales"],
    "loaded_language": [_loaded("frase inventada que no está", 1, target="Gobierno"),
                        _loaded("cierra filas", 3, target="Moncloa")],
    "editorializing": False,
    "editorializing_evidence": [],
    "selection_notes": "",
}


POLITICAL_CONTEXT = {
    "reference_date": "2026-11-12", "national_government": "Gobierno de coalición presidido por Pedro Sánchez",
    "government_parties": ["PSOE", "Sumar"], "parliamentary_partners": ["ERC"], "opposition_parties": ["PP (Feijóo)"],
    "key_figures": [{"name": "Fernando Grande-Marlaska", "role": "ministro del Interior", "party": "PSOE"}],
    "regional_governments": [{"community": "Madrid", "president": "Isabel Díaz Ayuso", "parties": ["PP"]}],
    "current_affairs": ["Elecciones generales convocadas para el 29 de noviembre"], "classification_notes": [],
    "unconfirmed": [],
}


class FakeLlm:
    def __init__(self, story_ids_for_match=None):
        self.calls = []
        self.match_ids = story_ids_for_match
        self.tasks = []          # texto de cada petición de análisis
        self.analysis = ANALYSIS

    def models_for(self, stage):
        return ["gemini-3.5-flash", "gemma-4-31b-it"]

    def cache_context(self, *, system, content, ttl_s=3600):
        return SimpleNamespace(
            contents=[block["text"] for block in content if block.get("type", "text") == "text"],
            close=lambda: None,
        )

    def structured(self, *, system, content, output, max_tokens=64000, cached_context=None, stage=None, **kw):
        self.calls.append(output.__name__)
        if output is WikipediaTitles:
            return output.model_validate({"titles": ["Tercer Gobierno de Pedro Sánchez", "Antena 3 Noticias"]}), \
                SimpleNamespace(model="fake", usage=None, stop_reason="STOP")
        if output is PoliticalContext:
            msg = SimpleNamespace(model="fake", usage=None, stop_reason="STOP",
                                  sources=[{"title": "lamoncloa.gob.es", "url": "https://www.lamoncloa.gob.es/"}])
            return output.model_validate(POLITICAL_CONTEXT), msg
        if output is Segmentation:
            data = {"stories": [_story(0, 0, fmt="sumario_titulares"), _story(1, 3), _story(4, 4, section="deportes")]}
        elif output is BatchAnalysis:
            import re
            text = "".join(b["text"] for b in content)
            self.tasks.append(text)
            pieces = [int(n) for n in re.findall(r"=== Pieza (\d+)", text)]
            data = {"analyses": [{"piece": n, "analysis": self.analysis} for n in pieces]}
        else:
            data = {"events": [{"label": "Cargas policiales", "section": "politica_nacional", "story_ids": self.match_ids}]}
        msg = SimpleNamespace(model="fake", usage=SimpleNamespace(input_tokens=1, output_tokens=1), stop_reason="end_turn")
        return output.model_validate(data), msg


@pytest.fixture(autouse=True)
def offline_wikipedia(monkeypatch):
    """Sin red: Wikipedia no devuelve nada salvo que la prueba lo simule."""
    from telesesgo import context
    monkeypatch.setattr("telesesgo.wiki.page_at", lambda title, date, lang="es", **kw: None)
    monkeypatch.setattr(context, "_search_unavailable", False)


@pytest.fixture
def env(tmp_path):
    cfg = Config(data_dir=tmp_path, db_path=tmp_path / "t.db", political_context="ctx")
    conn = db.connect(cfg.db_path)
    for i, (key, ch) in enumerate((("rtve_td1", "La 1"), ("a3", "Antena 3")), start=1):
        conn.execute("INSERT INTO episodes (id, source_key, channel, program, external_id, air_date, url, status)"
                     " VALUES (?, ?, ?, ?, ?, '2026-11-12', 'u', 'transcribed')", (i, key, ch, f"P{i}", f"x{i}"))
        conn.executemany("INSERT INTO transcript_lines VALUES (?, ?, ?, ?, ?, ?)",
                         [(i, l.idx, l.start, l.end, l.speaker, l.text) for l in LINES])
    conn.commit()
    return cfg, conn


def test_end_to_end_with_fake_llm(env):
    cfg, conn = env
    llm = FakeLlm()
    for eid in (1, 2):
        ep = conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone()
        assert segment_episode(cfg, conn, llm, ep) == 3
        ep = conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone()
        # Solo la pieza política se analiza: se omiten sumario y deportes.
        assert analyze_episode(cfg, conn, llm, ep) == 1

    st = conn.execute("SELECT * FROM stories WHERE episode_id = 1 AND ord = 2").fetchone()
    assert st["duration_s"] == 21.0 and st["tone_government"] == -1 and st["tone_opposition"] is None

    ev = {r["quote"]: r["verified"] for r in conn.execute("SELECT * FROM evidence WHERE story_id = ?", (st["id"],))}
    assert ev["cierra filas"] == 1 and ev["frase inventada que no está"] == 0

    exp = {r["actor"]: r for r in conn.execute("SELECT * FROM v_actor_exposure WHERE channel = 'La 1'")}
    assert exp["Ione Belarra"]["voice_s"] == 8.0
    assert exp["Fernando Grande-Marlaska"]["mentions"] == 2  # la línea 9 está fuera de la pieza

    political = [r["id"] for r in conn.execute("SELECT id FROM stories WHERE ord = 2")]
    llm.match_ids = political + [9999]  # id inexistente: se descarta
    assert match_events(cfg, conn, llm, "2026-11-12") == 1
    rows = conn.execute("SELECT channel FROM v_event_comparison").fetchall()
    assert sorted(r["channel"] for r in rows) == ["Antena 3", "La 1"]


# --- Informe HTML --------------------------------------------------------------

def test_html_report_after_match(env, tmp_path):
    from telesesgo.htmlreport import build_day_report, notes_path

    cfg, conn = env
    llm = FakeLlm()
    for eid in (1, 2):
        ep = conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone()
        segment_episode(cfg, conn, llm, ep)
        ep = conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone()
        analyze_episode(cfg, conn, llm, ep)
    llm.match_ids = [r["id"] for r in conn.execute("SELECT id FROM stories WHERE ord = 2")]
    match_events(cfg, conn, llm, "2026-11-12")

    notes = notes_path(cfg, "2026-11-12")
    notes.parent.mkdir(parents=True, exist_ok=True)
    notes.write_text("## Nota\n- **Clave**: <script>x</script>\n", encoding="utf-8")

    out = build_day_report(cfg, conn, "2026-11-12")
    page = out.read_text(encoding="utf-8")
    original = out.read_bytes()
    assert "Cargas policiales" in page            # acontecimiento cruzado
    assert "«cierra filas»" in page                # cita verificada destacada
    assert "frase inventada" not in page           # las no verificadas no se muestran
    assert "<strong>Clave</strong>" in page and "<script>x" not in page  # notas escapadas
    assert (out.parent / "index.html").exists()

    alternate = build_day_report(cfg, conn, "2026-11-12", output_dir=tmp_path / "reports2")
    assert alternate == tmp_path / "reports2" / "2026-11-12.html"
    assert alternate.exists() and (alternate.parent / "index.html").exists()
    assert out.read_bytes() == original


def test_markdown_to_html_escapes_and_formats():
    from telesesgo.htmlreport import markdown_to_html

    out = markdown_to_html("## Título\nTexto con *énfasis* y `código` <b>\n- uno\n- dos")
    assert "<h3>Título</h3>" in out and "<em>énfasis</em>" in out and "<code>código</code>" in out
    assert "&lt;b&gt;" in out and out.count("<li>") == 2



# --- Descargas en paralelo y tiempos ---------------------------------------------

def test_parallel_download_then_transcribe_records_timings(tmp_path, monkeypatch):
    import threading
    import time as _time

    from telesesgo import cli, ingest, transcribe

    cfg = Config(data_dir=tmp_path, db_path=tmp_path / "t.db", political_context="ctx")
    cfg.download.workers = 3
    conn = db.connect(cfg.db_path)
    for i in range(1, 6):
        conn.execute("INSERT INTO episodes (id, source_key, channel, program, external_id, air_date, url)"
                     " VALUES (?, 's', 'c', 'p', ?, '2026-11-10', 'u')", (i, f"x{i}"))
    conn.commit()

    active, peak, lock = [0], [0], threading.Lock()

    def fake_download(cfg_, tconn, ep):
        assert threading.current_thread().name.startswith("dl")  # en un hilo del pool
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        _time.sleep(0.2)
        with lock:
            active[0] -= 1
        if ep["id"] == 4:
            raise RuntimeError("CDN caído")
        db.set_status(tconn, ep["id"], "downloaded", audio_path=f"/a/{ep['id']}.opus")

    transcribed = []

    def fake_transcribe(cfg_, c, ep):
        assert threading.current_thread() is threading.main_thread()  # la GPU, solo en el hilo principal
        transcribed.append(ep["id"])
        db.set_status(c, ep["id"], "transcribed")

    monkeypatch.setattr(ingest, "download_episode", fake_download)
    monkeypatch.setattr(transcribe, "transcribe_episode", fake_transcribe)
    cli._download_and_transcribe(cfg, conn, None, transcribe=True)

    assert peak[0] == 3                                   # respeta el número de hilos
    assert sorted(transcribed) == [1, 2, 3, 5]            # el que falla no se transcribe
    st = dict(conn.execute("SELECT id, status FROM episodes").fetchall())
    assert st[4] == "discovered" and "CDN caído" in conn.execute("SELECT error FROM episodes WHERE id = 4").fetchone()[0]
    steps = conn.execute("SELECT step, count(*), sum(ok) FROM step_timings GROUP BY step").fetchall()
    assert {r[0]: (r[1], r[2]) for r in steps} == {"download": (5, 4), "transcribe": (4, 4)}


# --- Gemini (cliente simulado, sin red) -------------------------------------

class _FakeModels:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def generate_content(self, **kw):
        self.calls.append(kw)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _resp(text, finish="STOP"):
    return SimpleNamespace(
        text=text, prompt_feedback=None, model_version="gemini-test",
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(value=finish))],
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20, thoughts_token_count=5,
                                       cached_content_token_count=60),
    )


def test_gemini_structured_parses_and_maps_usage():
    from telesesgo.config import LlmConfig
    from telesesgo.llm import Llm
    models = _FakeModels([_resp('{"events": [{"label": "x", "section": "otros", "story_ids": [1, 2]}]}')])
    llm = Llm(LlmConfig(model="gemini-3.5-flash"), SimpleNamespace(models=models))
    out, meta = llm.structured(system="sys", content=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
                               output=EventMatching)
    assert out.events[0].story_ids == [1, 2]
    assert meta.model == "gemini-test" and meta.stop_reason == "STOP"
    assert (meta.usage.input_tokens, meta.usage.output_tokens, meta.usage.cache_read_input_tokens) == (100, 25, 60)
    call = models.calls[0]
    assert call["contents"] == ["a", "b"] and call["config"].system_instruction == "sys"
    assert call["config"].thinking_config.thinking_level is not None  # Gemini 3.x: thinking_level


def test_gemini_context_cache_is_reused_and_usage_is_recorded():
    from telesesgo.config import LlmConfig
    from telesesgo.llm import Llm

    class FakeCaches:
        def __init__(self):
            self.created = []
            self.deleted = []

        def create(self, **kwargs):
            self.created.append(kwargs)
            return SimpleNamespace(name="cached/episode", usage_metadata=SimpleNamespace(total_token_count=120))

        def delete(self, name):
            self.deleted.append(name)

    models = _FakeModels([
        _resp('{"events": []}'),
        _resp('{"events": []}'),
    ])
    caches = FakeCaches()
    llm = Llm(LlmConfig(model="gemini-2.5-flash-lite"), SimpleNamespace(models=models, caches=caches))
    cached = llm.cache_context(system="shared system", content=[{"type": "text", "text": "episode transcript"}])
    try:
        _, first = llm.structured(system="shared system", content=[{"type": "text", "text": "task 1"}],
                                  output=EventMatching, cached_context=cached)
        _, second = llm.structured(system="shared system", content=[{"type": "text", "text": "task 2"}],
                                   output=EventMatching, cached_context=cached)
    finally:
        cached.close()

    assert len(caches.created) == 1
    cache_config = caches.created[0]["config"]
    assert cache_config.system_instruction == "shared system"
    assert cache_config.contents[0].parts[0].text == "episode transcript"
    assert [call["contents"] for call in models.calls] == [["task 1"], ["task 2"]]
    assert all(call["config"].cached_content == "cached/episode" for call in models.calls)
    assert first.usage.cache_creation_input_tokens == 120
    assert second.usage.cache_creation_input_tokens is None
    assert caches.deleted == ["cached/episode"]


def test_gemini_retries_quota_errors_then_fails_on_truncation(monkeypatch):
    from google.genai import errors

    from telesesgo import llm as llm_mod
    from telesesgo.config import LlmConfig
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    quota = errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
    models = _FakeModels([quota, _resp("{}", finish="MAX_TOKENS")])
    llm = llm_mod.Llm(LlmConfig(model="gemini-3.1-flash-lite", fallback_models=["gemini-2.5-flash"], max_retries=2),
                      SimpleNamespace(models=models))
    with pytest.raises(llm_mod.LlmError, match="truncada"):
        llm.structured(system="s", content=[{"type": "text", "text": "a"}], output=EventMatching)
    # el 429 por minuto enfría el modelo y la petición pasa al siguiente sin esperar
    assert [c["model"] for c in models.calls] == ["gemini-3.1-flash-lite", "gemini-2.5-flash"]
    assert models.calls[1]["config"].thinking_config.thinking_budget  # Gemini 2.x: thinking_budget


def test_gemini_switches_models_on_daily_quota_without_retrying(monkeypatch):
    from google.genai import errors

    from telesesgo import llm as llm_mod
    from telesesgo.config import LlmConfig
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: pytest.fail("no debe esperar ante cuota diaria"))
    exhausted = errors.ClientError(429, {"error": {
        "code": 429,
        "message": "Generate content requests per day limit exceeded on Free Tier.",
        "status": "RESOURCE_EXHAUSTED",
    }})
    models = _FakeModels([exhausted, _resp('{"events": []}')])
    llm = llm_mod.Llm(
        LlmConfig(model="gemini-3.8-flash", fallback_models=["gemini-2.5-flash-lite"]),
        SimpleNamespace(models=models),
    )

    result, _ = llm.structured(system="s", content=[{"type": "text", "text": "a"}], output=EventMatching)

    assert result.events == []
    assert [call["model"] for call in models.calls] == ["gemini-3.8-flash", "gemini-2.5-flash-lite"]


def test_gemini_stops_when_all_models_reach_daily_quota(monkeypatch):
    from google.genai import errors

    from telesesgo import llm as llm_mod
    from telesesgo.config import LlmConfig
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: pytest.fail("no debe reintentar una cuota diaria agotada"))
    exhausted = errors.ClientError(429, {"error": {
        "code": 429,
        "message": "Generate content requests per day limit exceeded on Free Tier.",
        "status": "RESOURCE_EXHAUSTED",
    }})
    models = _FakeModels([exhausted, exhausted])
    llm = llm_mod.Llm(
        LlmConfig(model="gemini-2.5-flash-lite", fallback_models=["gemini-3.1-flash-lite"]),
        SimpleNamespace(models=models),
    )

    with pytest.raises(llm_mod.LlmError, match="cuota diaria de todos los modelos"):
        llm.structured(system="s", content=[{"type": "text", "text": "a"}], output=EventMatching)

    assert [call["model"] for call in models.calls] == ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]


def test_gemini_does_not_retry_bad_request():
    from google.genai import errors

    from telesesgo.config import LlmConfig
    from telesesgo.llm import Llm, LlmError
    bad = errors.ClientError(400, {"error": {"code": 400, "message": "bad schema", "status": "INVALID_ARGUMENT"}})
    models = _FakeModels([bad])
    with pytest.raises(LlmError, match="400"):
        Llm(LlmConfig(), SimpleNamespace(models=models)).structured(
            system="s", content=[{"type": "text", "text": "a"}], output=EventMatching)
    assert len(models.calls) == 1


# --- Fechas, franjas y descubrimiento por fecha -----------------------------

def test_parse_date_and_edition():
    from datetime import date

    from telesesgo.pipeline import parse_date, parse_edition, resolve_args
    today = date(2026, 11, 17)
    assert parse_date(None, today) == date(2026, 11, 16)
    assert parse_date("hoy", today) == today
    assert parse_date("16/11/2026", today) == parse_date("2026-11-16", today) == date(2026, 11, 16)
    assert parse_edition(None) is None and parse_edition("día") is None
    assert parse_edition("mañana") == parse_edition("Mediodía") == {"mediodia"}
    assert parse_edition("noche") == {"noche"}
    with pytest.raises(ValueError):
        parse_edition("madrugada")
    with pytest.raises(ValueError):
        parse_date("16 de noviembre")
    d, ed = resolve_args("noche", None)
    assert ed == {"noche"}
    d2, ed2 = resolve_args("noche", "2026-11-13")  # en cualquier orden
    assert (d2, ed2) == (date(2026, 11, 13), {"noche"})
    assert resolve_args("2026-11-13", None) == (date(2026, 11, 13), None)


def test_discover_date_filters_by_day_and_edition(tmp_path, monkeypatch):
    from datetime import date, datetime

    from telesesgo import ingest
    from telesesgo.config import SourceConfig
    from telesesgo.sources import MADRID, Episode

    cfg = Config(data_dir=tmp_path, db_path=tmp_path / "t.db", sources=[
        SourceConfig(key="td1", channel="La 1", program="TD1", type="rtve", program_id=1, edition="mediodia"),
        SourceConfig(key="td2", channel="La 1", program="TD2", type="rtve", program_id=2, edition="noche"),
    ])
    conn = db.connect(cfg.db_path)
    seen_limits = []

    def fake_discover(src, limit):
        seen_limits.append(limit)
        return [Episode(src.key, src.channel, src.program, f"{src.key}-{d}", "t", "u",
                        datetime(2026, 11, d, 21 if src.edition == "noche" else 15, tzinfo=MADRID), 1800.0)
                for d in (16, 15, 13)]

    monkeypatch.setattr(ingest, "discover", fake_discover)
    ids = ingest.discover_date(cfg, conn, date(2026, 11, 13), {"noche"})
    rows = conn.execute("SELECT source_key, air_date FROM episodes").fetchall()
    assert [tuple(r) for r in rows] == [("td2", "2026-11-13")] and len(ids) == 1  # solo ese día y esa franja
    assert len(seen_limits) == 1 and seen_limits[0] >= 3
    both = ingest.discover_date(cfg, conn, date(2026, 11, 13), None)
    assert len(both) == 2


def test_download_stages_locally_then_moves(tmp_path, monkeypatch):
    import sys as _sys

    from telesesgo import ingest
    cfg = Config(data_dir=tmp_path / "data", db_path=tmp_path / "t.db")
    cfg.download.staging_dir = str(tmp_path / "staging")
    cfg.download.transcode_bitrate = None
    conn = db.connect(cfg.db_path)
    conn.execute("INSERT INTO episodes (id, source_key, channel, program, external_id, air_date, url)"
                 " VALUES (1, 's', 'c', 'p', 'x1', '2026-11-16', 'u')")
    conn.commit()
    written = []

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download):
            path = self.opts["outtmpl"].replace("%(ext)s", "m4a")
            written.append(path)
            open(path, "wb").write(b"audio")
            return {"requested_downloads": [{"filepath": path}], "duration": 60}

    monkeypatch.setitem(_sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYDL))
    ep = conn.execute("SELECT * FROM episodes WHERE id = 1").fetchone()
    final = ingest.download_episode(cfg, conn, ep)
    assert written[0].startswith(str(tmp_path / "staging"))        # se descarga en la carpeta temporal
    assert final.parent == cfg.audio_dir / "s" and final.read_bytes() == b"audio"
    assert not list((tmp_path / "staging").rglob("*.m4a"))           # y no deja restos
    assert conn.execute("SELECT status FROM episodes WHERE id = 1").fetchone()[0] == "downloaded"


def test_analyze_skips_non_political_when_configured(env):
    cfg, conn = env
    cfg.llm.analyze_non_political = False
    llm = FakeLlm()
    ep = conn.execute("SELECT * FROM episodes WHERE id = 1").fetchone()
    segment_episode(cfg, conn, llm, ep)
    conn.execute("UPDATE stories SET is_political = 0 WHERE episode_id = 1")
    conn.commit()
    ep = conn.execute("SELECT * FROM episodes WHERE id = 1").fetchone()
    progress = []
    assert analyze_episode(cfg, conn, llm, ep, on_progress=lambda d, t: progress.append((d, t))) == 0
    assert conn.execute("SELECT status FROM episodes WHERE id = 1").fetchone()[0] == "analyzed"
    cfg.llm.analyze_non_political = True
    assert analyze_episode(cfg, conn, llm, ep, force=True, on_progress=lambda d, t: progress.append((d, t))) == 1
    assert progress == [(1, 1)]


def test_gemini_switches_to_fallback_on_overload(monkeypatch):
    from google.genai import errors

    from telesesgo import llm as llm_mod
    from telesesgo.config import LlmConfig
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    busy = lambda: errors.ServerError(503, {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}})
    ok = '{"events": []}'
    models = _FakeModels([busy(), busy(), _resp(ok), _resp(ok)])
    llm = llm_mod.Llm(LlmConfig(model="gemini-a", fallback_models=["gemini-2.5-b"], overload_retries=2),
                      SimpleNamespace(models=models))
    for _ in range(2):
        llm.structured(system="s", content=[{"type": "text", "text": "a"}], output=EventMatching)
    assert [c["model"] for c in models.calls] == ["gemini-a", "gemini-a", "gemini-2.5-b", "gemini-2.5-b"]  # se queda en la reserva
    assert models.calls[2]["config"].thinking_config.thinking_budget  # config propia del modelo de reserva


def test_edition_notes_dossier_quote_check_and_report(env):
    from telesesgo.htmlreport import build_day_report
    from telesesgo.notes import build_dossier, write_edition_notes
    from telesesgo.schemas import EditionNotes

    cfg, conn = env
    conn.execute("UPDATE episodes SET aired_at = '2026-11-12T21:00:00+01:00'")
    llm = FakeLlm(story_ids_for_match=[2, 5])
    for eid in (1, 2):
        ep = conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone()
        segment_episode(cfg, conn, llm, ep)
        analyze_episode(cfg, conn, llm, conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone())
    match_events(cfg, conn, llm, "2026-11-12")

    dossier, allowed = build_dossier(cfg, conn, "2026-11-12", "Noche")
    assert "MÉTRICAS POR PROGRAMA" in dossier and "Cargas policiales" in dossier
    # Programas anonimizados: Gemini no ve el nombre de la cadena ni del programa
    assert "Programa A" in dossier and "Programa B" in dossier
    assert "Antena 3" not in dossier and "La 1" not in dossier and "P1" not in dossier
    assert allowed  # citas verificadas disponibles para el modelo

    good = allowed[0]
    data = {"title": "Marlaska en el centro", "findings": [
        {"lead": "Ambos abren con Marlaska", "text": f"Programa A y Programa B citan «{good}»."},
        {"lead": "Cita inventada", "text": "Un programa dice «esto no lo ha dicho nunca nadie en antena»."}],
        "same_story": [], "caveats": ["Solo dos ediciones."]}

    class NotesLlm:
        def structured(self, *, system, content, output, max_tokens=64000, stage=None, **kw):
            assert output is EditionNotes and "SOLO lo que hay en el dossier" in system
            return output.model_validate(data), SimpleNamespace(model="gemini-test", usage=None, stop_reason="STOP")

    path = write_edition_notes(cfg, conn, NotesLlm(), "2026-11-12", "Noche")
    text = path.read_text(encoding="utf-8")
    assert path.name == "2026-11-12-noche.md" and text.startswith("## Noche: Marlaska en el centro")
    assert f"«{good}»" in text and f"«{good}» *(cita no verificada)*" not in text
    assert "«esto no lo ha dicho nunca nadie en antena» *(cita no verificada)*" in text
    assert "P1 y P2 citan" in text and "Programa A" not in text  # los nombres reales vuelven al texto final
    assert write_edition_notes(cfg, conn, NotesLlm(), "2026-11-12", "Mediodía") is None  # franja sin programas

    html = build_day_report(cfg, conn, "2026-11-12").read_text(encoding="utf-8")
    assert "Observaciones · Noche" in html and "Marlaska en el centro" in html


# --- Quién habla: atribución medio/fuente, diarización y biblioteca de voces ----------

def _q(quote, line, speaker="presentador", voice="medio"):
    return {"quote": quote, "line": line, "speaker": speaker, "voice": voice, "note": "n", "kind": "juicio_de_valor"}


def test_source_quotes_are_not_editorializing_of_the_program(env):
    """Si el modelo atribuye al medio una frase que dice un actor con voz propia, se corrige a «fuente»;
    y si toda la «opinión propia» es de fuentes, la pieza no cuenta como editorializada."""
    import copy

    cfg, conn = env
    llm = FakeLlm()
    ep = conn.execute("SELECT * FROM episodes WHERE id = 1").fetchone()
    segment_episode(cfg, conn, llm, ep)
    data = copy.deepcopy(ANALYSIS)
    # línea 2: la dice Ione Belarra (voice_lines=[2]); el modelo se equivoca y dice que es del medio
    data["loaded_language"] = [_loaded("Tiene que caer mucha gente", 2, target="Marlaska")]
    data["editorializing"] = True
    data["editorializing_evidence"] = [_q("empezando por el ministro Marlaska", 2)]

    class L(FakeLlm):
        def structured(self, *, system, content, output, max_tokens=64000, cached_context=None, stage=None, **kw):
            if output is BatchAnalysis:
                return output.model_validate({"analyses": [{"piece": 1, "analysis": data}]}), SimpleNamespace(model="m", usage=None, stop_reason="STOP")
            return super().structured(system=system, content=content, output=output, cached_context=cached_context)

    analyze_episode(cfg, conn, L(), conn.execute("SELECT * FROM episodes WHERE id = 1").fetchone())
    rows = {r["dimension"]: r for r in conn.execute("SELECT * FROM evidence WHERE dimension IN ('loaded_language', 'editorializing')")}
    assert rows["loaded_language"]["voice"] == "fuente" and rows["loaded_language"]["speaker"] == "Ione Belarra"
    assert rows["loaded_language"]["voice_source"] == "actores"
    assert conn.execute("SELECT editorializing FROM stories WHERE episode_id = 1 AND ord = 2").fetchone()[0] == 0


def test_prompts_attribute_controversial_quotes_and_name_the_speaker():
    from telesesgo import prompts

    analysis = prompts.ANALYSIS_SYSTEM.format(political_context="")
    assert "Una entradilla como" in analysis and "aunque falte Hnn" in analysis
    assert "no demuestra sesgo ni equivale a" in analysis
    assert "No infieras sesgo de otra cadena" in analysis
    assert "nombra al hablante junto a la cita" in prompts.NOTES_SYSTEM
    assert "no que la cadena respalde sus palabras" in prompts.NOTES_SYSTEM


def _speakers(conn, ep_id, rows):
    from telesesgo import voices
    voices.store_episode_speakers(conn, ep_id, {lbl: (secs, emb) for lbl, secs, emb in rows})


def test_diarization_roles_drive_attribution(env):
    import copy

    from telesesgo import voices
    cfg, conn = env
    # línea 1 y 3: presentador (SPEAKER_00); línea 2: una fuente (SPEAKER_01)
    conn.executemany("UPDATE transcript_lines SET speaker = ? WHERE episode_id = 1 AND idx = ?",
                     [("SPEAKER_00", 0), ("SPEAKER_00", 1), ("SPEAKER_01", 2), ("SPEAKER_00", 3), ("SPEAKER_00", 4)])
    _speakers(conn, 1, [("SPEAKER_00", 30.0, None), ("SPEAKER_01", 8.0, None)])
    assert voices.speaker_map(conn, 1)["SPEAKER_00"]["role"] == "presentador"  # el que más habla
    from telesesgo.schemas import SpeakerId
    voices.apply_llm_ids(conn, 1, [SpeakerId(label="H01", role="fuente", name="Ione Belarra", evidence_line=2)])
    legend = voices.legend(conn, 1)
    assert "H00: sin identificar · presentador" in legend and "H01: Ione Belarra · fuente" in legend

    data = copy.deepcopy(ANALYSIS)
    data["actors"] = []  # sin pistas de actores: solo cuenta la diarización
    data["loaded_language"] = [
        _loaded("Tiene que caer mucha gente", 2, target="Marlaska"),
        _loaded("cierra filas", 3, speaker="Ione Belarra", voice="fuente", target="Moncloa")]

    class L(FakeLlm):
        def structured(self, *, system, content, output, max_tokens=64000, cached_context=None, stage=None, **kw):
            if output is BatchAnalysis:
                assert cached_context and "H01: Ione Belarra" in cached_context.contents[0]
                assert "] 00:12 H01| Tiene que caer" in content[0]["text"]
                return output.model_validate({"analyses": [{"piece": 1, "analysis": data}]}), SimpleNamespace(model="m", usage=None, stop_reason="STOP")
            return super().structured(system=system, content=content, output=output, cached_context=cached_context)

    ep = conn.execute("SELECT * FROM episodes WHERE id = 1").fetchone()
    segment_episode(cfg, conn, FakeLlm(), ep)
    analyze_episode(cfg, conn, L(), conn.execute("SELECT * FROM episodes WHERE id = 1").fetchone())
    got = {r["quote"]: (r["speaker"], r["voice"], r["voice_source"])
           for r in conn.execute("SELECT * FROM evidence WHERE dimension = 'loaded_language'")}
    assert got["Tiene que caer mucha gente"] == ("Ione Belarra", "fuente", "diarizacion")
    assert got["cierra filas"] == ("presentador", "medio", "diarizacion")  # la línea 3 es del presentador


def test_voice_library_learns_recognizes_and_is_not_poisoned(env):
    import numpy as np

    from telesesgo import voices
    from telesesgo.schemas import SpeakerId
    cfg, conn = env
    rng = np.random.default_rng(0)
    anchor, pol, other = (rng.normal(size=256) for _ in range(3))
    noisy = lambda v: v + rng.normal(scale=0.15, size=256)

    # Episodio 1: Gemini identifica al presentador y a un político; se aprenden
    _speakers(conn, 1, [("SPEAKER_00", 900.0, noisy(anchor)), ("SPEAKER_01", 40.0, noisy(pol)), ("SPEAKER_02", 5.0, noisy(other))])
    voices.apply_llm_ids(conn, 1, [SpeakerId(label="H00", role="presentador", name="Rodrigo Blázquez", evidence_line=0),
                                   SpeakerId(label="H01", role="fuente", name="Alberto Núñez Feijóo", evidence_line=5),
                                   SpeakerId(label="H02", role="fuente", name="Vecina", evidence_line=9)])
    assert voices.learn(cfg, conn, 1, "laSexta") == 2  # la vecina habla 5 s: no se aprende
    lib = {r["name"]: r for r in conn.execute("SELECT * FROM voices")}
    assert set(lib) == {"Rodrigo Blázquez", "Alberto Núñez Feijóo"} and lib["Rodrigo Blázquez"]["channel"] == "laSexta"
    assert lib["Alberto Núñez Feijóo"]["channel"] is None  # los políticos no pertenecen a una cadena

    # Episodio 2: se reconocen por la voz aunque nadie diga su nombre; el desconocido no
    _speakers(conn, 2, [("SPEAKER_00", 30.0, noisy(pol)), ("SPEAKER_01", 800.0, noisy(anchor)), ("SPEAKER_02", 30.0, noisy(other))])
    assert voices.match_library(cfg, conn, 2) == 2
    m = voices.speaker_map(conn, 2)
    assert (m["SPEAKER_01"]["name"], m["SPEAKER_01"]["role"], m["SPEAKER_01"]["id_source"]) == ("Rodrigo Blázquez", "presentador", "voz")
    assert m["SPEAKER_00"]["name"] == "Alberto Núñez Feijóo" and m["SPEAKER_02"]["name"] is None
    # Gemini contradice a la voz: se mantiene la voz
    voices.apply_llm_ids(conn, 2, [SpeakerId(label="H01", role="presentador", name="Otra Persona", evidence_line=0)])
    assert voices.speaker_map(conn, 2)["SPEAKER_01"]["name"] == "Rodrigo Blázquez"
    assert voices.learn(cfg, conn, 2) == 2
    assert conn.execute("SELECT samples FROM voices WHERE name = 'Rodrigo Blázquez'").fetchone()[0] == 2

    # Una voz distinta etiquetada con el mismo nombre (sustituto un fin de semana) no contamina la huella guardada
    before = conn.execute("SELECT embedding FROM voices WHERE name = 'Rodrigo Blázquez'").fetchone()[0]
    conn.execute("INSERT INTO episodes (id, source_key, channel, program, external_id, air_date, url) VALUES (3, 'x', 'c', 'p', 'x3', '2026-11-13', 'u')")
    _speakers(conn, 3, [("SPEAKER_00", 900.0, noisy(other))])
    voices.apply_llm_ids(conn, 3, [SpeakerId(label="H00", role="presentador", name="Rodrigo Blázquez", evidence_line=0)])
    assert voices.learn(cfg, conn, 3) == 0
    assert conn.execute("SELECT embedding FROM voices WHERE name = 'Rodrigo Blázquez'").fetchone()[0] == before


def test_diarize_assigns_speakers_and_embeddings(tmp_path, monkeypatch):
    import numpy as np

    from telesesgo import transcribe as tr
    cfg = Config(data_dir=tmp_path, db_path=tmp_path / "t.db")
    cfg.stt.diarization.enabled = True

    class Seg:
        def __init__(self, a, b):
            self.start, self.end = a, b

    class Ann:
        def __init__(self, turns):
            self.turns = turns

        def itertracks(self, yield_label=True):
            return [(Seg(a, b), None, spk) for a, b, spk in self.turns]

        def labels(self):
            return sorted({spk for *_, spk in self.turns})

    ann = Ann([(0, 12, "SPEAKER_00"), (12, 20, "SPEAKER_01"), (20, 33, "SPEAKER_00")])
    out = SimpleNamespace(speaker_diarization=ann, exclusive_speaker_diarization=ann,
                          speaker_embeddings=np.array([[1.0, 0, 0], [0, 1.0, 0]]))
    moves = []

    class Pipe:
        def __call__(self, inp):
            moves.append(("run", bool(tr._model_cache)))
            return out

        def to(self, device):
            moves.append(("to", str(device)))

    tr._model_cache["whisper"] = object()  # Whisper cargado de una transcripción anterior
    monkeypatch.setattr(tr, "_diarization_pipeline", lambda dc: Pipe())
    monkeypatch.setattr(tr, "_diar_device", lambda dc: "cuda")
    import torch
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: moves.append(("empty", None)))
    import faster_whisper
    monkeypatch.setattr(faster_whisper, "decode_audio", lambda path, sampling_rate: np.zeros(16000, dtype=np.float32))
    monkeypatch.setattr(tr, "_diar_on", {})
    lines = [Line(l.idx, l.start, l.end, l.text) for l in LINES]
    exclusive = cfg.stt.diarization.model_copy(update={"keep_loaded": False})
    speakers = tr.diarize(tmp_path / "a.opus", lines, exclusive)
    assert [l.speaker for l in lines] == ["SPEAKER_00", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_00"]
    assert speakers["SPEAKER_01"][0] == 8.0 and list(speakers["SPEAKER_01"][1]) == [0, 1.0, 0]
    # GPU en exclusiva: Whisper liberado antes, diarización a la GPU, y de vuelta a la CPU al terminar
    assert moves == [("to", "cuda"), ("run", False), ("to", "cpu"), ("empty", None)]
    assert not tr._model_cache

    # Por defecto, los dos modelos se quedan en la GPU: pyannote solo se mueve la primera vez
    moves.clear()
    tr._model_cache["whisper"] = object()
    for _ in range(2):
        tr.diarize(tmp_path / "a.opus", lines, cfg.stt.diarization)
    assert moves == [("to", "cuda"), ("run", True), ("run", True)]
    assert tr._model_cache
    tr._model_cache.clear()


def test_reset_analysis_keeps_transcripts(env):
    from telesesgo.pipeline import reset_analysis
    cfg, conn = env
    llm = FakeLlm(story_ids_for_match=[2, 5])
    for eid in (1, 2):
        segment_episode(cfg, conn, llm, conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone())
        analyze_episode(cfg, conn, llm, conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone())
    match_events(cfg, conn, llm, "2026-11-12")
    assert reset_analysis(conn, [1, 2]) == 2
    assert conn.execute("SELECT count(*) FROM stories").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM events").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM transcript_lines").fetchone()[0] == 2 * len(LINES)
    assert {r[0] for r in conn.execute("SELECT status FROM episodes")} == {"transcribed"}


def test_downloads_start_before_pending_diarization(tmp_path, monkeypatch):
    import threading
    import time as _time

    from telesesgo import cli, ingest
    cfg = Config(data_dir=tmp_path, db_path=tmp_path / "t.db")
    conn = db.connect(cfg.db_path)
    conn.execute("INSERT INTO episodes (id, source_key, channel, program, external_id, air_date, url) VALUES (1, 's', 'c', 'p', 'x1', '2026-11-16', 'u')")
    conn.commit()
    started = threading.Event()
    seen = []

    def fake_download(cfg_, tconn, ep):
        started.set()
        _time.sleep(0.2)
        db.set_status(tconn, ep["id"], "downloaded", audio_path="/a.opus")

    monkeypatch.setattr(ingest, "download_episode", fake_download)
    monkeypatch.setattr(cli, "diarize_one", lambda *a, **k: True)
    cli._download_and_transcribe(cfg, conn, [1], transcribe=False,
                                 while_downloading=lambda: seen.append(started.wait(2)))
    assert seen == [True]  # la descarga ya estaba en marcha mientras se hacía el trabajo de GPU pendiente


# --- Router de cuotas ---------------------------------------------------------

class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def _router(limits=None, clock=None):
    from datetime import datetime, timezone

    from telesesgo.quota import QuotaRouter
    clock = clock or FakeClock()
    return QuotaRouter(limits, clock=clock, sleep=clock.sleep,
                       now=lambda: datetime(2026, 11, 27, 12, tzinfo=timezone.utc)), clock


def test_router_spreads_over_models_before_hitting_rpm():
    from telesesgo.quota import Limits
    router, clock = _router({"a": Limits(rpm=2), "b": Limits(rpm=1)}, )
    router.safety = 1.0
    picks = [router.acquire(["a", "b"]) for _ in range(3)]
    assert picks == ["a", "a", "b"] and clock.slept == []
    assert router.acquire(["a", "b"]) == "a"          # espera lo justo a que salga la primera de la ventana
    assert 59 < sum(clock.slept) < 62


def test_router_respects_tpm_and_daily_limits():
    from telesesgo.quota import Limits, QuotaExhausted
    router, clock = _router({"a": Limits(tpm=10_000, rpd=3)})
    router.safety = 1.0
    router.acquire(["a"], tokens=8000)
    router.acquire(["a"], tokens=8000)                # no cabe en el minuto: espera
    assert clock.slept and 59 < clock.slept[0] < 62
    router.acquire(["a"], tokens=10)
    with pytest.raises(QuotaExhausted):
        router.acquire(["a"])                         # 3 por día


def test_router_seeds_daily_count_from_db(env):
    from telesesgo.quota import Limits, QuotaExhausted
    cfg, conn = env
    usage = SimpleNamespace(input_tokens=1, output_tokens=1)
    for _ in range(2):
        db.log_usage(conn, None, "analyze", "a-001", usage, "STOP")
    conn.execute("UPDATE llm_usage SET created_at = '2026-11-27 09:00:00'")  # 01:00 en el Pacífico: hoy
    db.log_usage(conn, None, "analyze", "a", usage, "STOP")
    conn.execute("UPDATE llm_usage SET created_at = '2026-11-27 07:00:00' WHERE id = 3")  # ayer en el Pacífico
    router, _ = _router({"a": Limits(rpd=2)})
    router.safety = 1.0
    router.seed_from_db(conn)
    with pytest.raises(QuotaExhausted):
        router.acquire(["a"])


def test_parse_google_rate_limit_details():
    from google.genai import errors

    from telesesgo.quota import parse_rate_limit
    daily = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "20"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "58339s"}]}})
    info = parse_rate_limit(daily)
    assert (info.daily, info.limit, info.retry_after, info.cache_storage) == (True, 20, 58339.0, False)
    minute = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                                "message": "Quota exceeded. Please retry in 7.5s."}})
    info = parse_rate_limit(minute)
    assert (info.daily, info.retry_after) == (False, 7.5)
    storage = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message":
        "TotalCachedContentStorageTokensPerModelFreeTier limit exceeded for model x: limit=0, requested=3299"}})
    assert parse_rate_limit(storage).cache_storage


def test_cache_storage_429_falls_back_to_inline_without_waiting(monkeypatch):
    """Nivel gratuito: crear la caché da 429 de almacenamiento. No se reintenta: se envía en línea y no se
    vuelve a intentar la caché con ese modelo."""
    from google.genai import errors

    from telesesgo import llm as llm_mod
    from telesesgo.config import LlmConfig
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: pytest.fail("no debe esperar"))

    class NoCache:
        created = 0

        def create(self, **kw):
            NoCache.created += 1
            raise errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message":
                "TotalCachedContentStorageTokensPerModelFreeTier limit exceeded for model m: limit=0"}})

    models = _FakeModels([_resp('{"events": []}') for _ in range(3)])
    llm = llm_mod.Llm(LlmConfig(model="gemini-3.1-flash-lite", fallback_models=[]),
                      SimpleNamespace(models=models, caches=NoCache()))
    for ep in range(2):  # dos episodios: la caché solo se intenta una vez por modelo y proceso
        cached = llm.cache_context(system="sys", content=[{"type": "text", "text": f"índice {ep}"}])
        llm.structured(system="sys", content=[{"type": "text", "text": "pieza"}], output=EventMatching,
                       cached_context=cached, stage="analyze")
        cached.close()
    assert NoCache.created == 1
    assert models.calls[1]["contents"] == ["índice 1", "pieza"]
    assert models.calls[1]["config"].system_instruction == "sys"


def test_stage_models_and_effort(monkeypatch):
    from telesesgo.config import LlmConfig
    from telesesgo.llm import Llm
    models = _FakeModels([_resp('{"events": []}'), _resp('{"events": []}')])
    llm = Llm(LlmConfig(model="gemini-3.1-flash-lite", fallback_models=[], stage_models={"segment": ["gemini-3.8-flash"]},
                        effort_by_stage={"segment": "low"}), SimpleNamespace(models=models))
    llm.structured(system="s", content=[{"type": "text", "text": "a"}], output=EventMatching, stage="segment")
    llm.structured(system="s", content=[{"type": "text", "text": "a"}], output=EventMatching, stage="analyze")
    assert [c["model"] for c in models.calls] == ["gemini-3.8-flash", "gemini-3.1-flash-lite"]
    assert [c["config"].thinking_config.thinking_level.value for c in models.calls] == ["LOW", "MEDIUM"]


def test_priority_slots_serve_segmentation_first():
    import threading

    from telesesgo.quota import PrioritySlots
    slots, order = PrioritySlots(1), []
    slots.acquire(1)                                  # ocupado
    threads = [threading.Thread(target=lambda p=p: (slots.acquire(p), order.append(p), slots.release()))
               for p in (1, 1, 0)]
    for t in threads:
        t.start()
        threading.Event().wait(0.05)                  # que entren en la cola en este orden
    slots.release()
    for t in threads:
        t.join(2)
    assert order == [0, 1, 1]


# --- Imparcialidad: análisis ciego y lenguaje cargado -----------------------------

def test_llm_never_sees_channel_or_program_names(env):
    cfg, conn = env
    conn.execute("UPDATE episodes SET channel = 'CadenaSecreta', program = 'ProgramaSecreto' WHERE id = 1")
    seen = []

    class Spy(FakeLlm):
        def cache_context(self, *, system, content, ttl_s=3600):
            seen.extend([system] + [b["text"] for b in content])
            return super().cache_context(system=system, content=content, ttl_s=ttl_s)

        def structured(self, *, system, content, output, max_tokens=64000, cached_context=None, stage=None, **kw):
            seen.extend([system] + [b["text"] for b in content])
            return super().structured(system=system, content=content, output=output, cached_context=cached_context)

    llm = Spy()
    for eid in (1, 2):
        segment_episode(cfg, conn, llm, conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone())
        analyze_episode(cfg, conn, llm, conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone())
    llm.match_ids = [r["id"] for r in conn.execute("SELECT id FROM stories WHERE ord = 2")]
    match_events(cfg, conn, llm, "2026-11-12")
    text = "\n".join(seen)
    assert "CadenaSecreta" not in text and "ProgramaSecreto" not in text and "Antena 3" not in text
    assert "Análisis ciego e imparcial" in text


def test_prompts_include_impartiality_rules():
    from telesesgo import prompts

    for system in (prompts.ANALYSIS_SYSTEM, prompts.NOTES_SYSTEM):
        assert "{impartiality}" not in system and "Prueba de simetría" in system
        assert "La escaleta es una decisión editorial legítima" in system
        assert "Hechos frente a tratamiento" in system


def test_language_section_explains_loaded_terms_and_opinions(env):
    import copy

    from telesesgo.htmlreport import build_day_report
    cfg, conn = env
    data = copy.deepcopy(ANALYSIS)
    data["editorializing"] = True
    data["editorializing_evidence"] = [_q("Moncloa enmarca esta petición en la campaña electoral", 3)]

    class L(FakeLlm):
        def structured(self, *, system, content, output, max_tokens=64000, cached_context=None, stage=None, **kw):
            if output is BatchAnalysis:
                return output.model_validate({"analyses": [{"piece": 1, "analysis": data}]}), SimpleNamespace(model="m", usage=None, stop_reason="STOP")
            return super().structured(system=system, content=content, output=output, cached_context=cached_context)

    for eid in (1, 2):
        segment_episode(cfg, conn, FakeLlm(), conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone())
        analyze_episode(cfg, conn, L(), conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone())
    row = conn.execute("SELECT * FROM evidence WHERE dimension = 'loaded_language' AND quote = 'cierra filas'").fetchone()
    assert (row["kind"], row["connotation"], row["target"], row["alternative"]) == (
        "metafora_hiperbole", "negativa", "Moncloa", "respalda al ministro")

    page = build_day_report(cfg, conn, "2026-11-12").read_text(encoding="utf-8")
    sec = page[page.index("id='lenguaje'"):page.index("id='programas'")]
    assert "Lenguaje cargado" in sec and "Verbos de atribución que juzgan" in sec and "Lo que no cuenta" in sec
    assert "«cierra filas»" in sec and "respalda al ministro" in sec and "metáfora o hipérbole" in sec
    assert "Opiniones del presentador o la redacción" in sec and "juicio de valor" in sec
    assert "frase inventada" not in sec  # las citas no verificadas no se muestran
    assert "#b83b45" not in page and "#2864bd" not in page  # sin rojo y azul de partido en la escala


# --- Contexto político generado por Gemini --------------------------------------

def test_political_context_is_generated_once_with_search_and_used_in_prompts(env, monkeypatch):
    from telesesgo import context
    cfg, conn = env
    cfg.llm.political_context_search = True
    calls, systems = [], []

    class L(FakeLlm):
        def structured(self, *, system, content, output, max_tokens=64000, cached_context=None, stage=None, **kw):
            if output is PoliticalContext:
                calls.append(kw)
                assert "No incluyas NADA sobre medios de comunicación" in system
                assert "2026-11-12" in content[0]["text"]
            else:
                systems.append(system)
            return super().structured(system=system, content=content, output=output, cached_context=cached_context)

    llm = L()
    for eid in (1, 2):
        segment_episode(cfg, conn, llm, conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone())
        analyze_episode(cfg, conn, llm, conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone())
    assert len(calls) == 1  # una vez por fecha, reutilizado en todas las etapas
    assert calls[0]["search"] is True and calls[0]["models"] == ["gemini-3.5-flash"]  # Gemma no combina búsqueda y JSON
    assert all("ministro del Interior" in s and "Notas manuales (config.yaml):\nctx" in s for s in systems)
    row = context.info(conn, "2026-11-12")
    assert row["method"] == "busqueda" and "lamoncloa" in row["sources_json"]
    md = context.context_file(cfg, "2026-11-12").read_text(encoding="utf-8")
    assert "Fuentes consultadas" in md and "ni presupone que ninguna tenga una orientación política" in md

    from telesesgo.htmlreport import build_day_report
    page = build_day_report(cfg, conn, "2026-11-12").read_text(encoding="utf-8")
    assert "Contexto político usado en el análisis" in page and "https://www.lamoncloa.gob.es/" in page


def test_political_context_falls_back_to_headlines_previous_day_then_config(env, monkeypatch):
    from telesesgo import context
    from telesesgo.llm import LlmError
    cfg, conn = env
    cfg.llm.political_context_search = True
    seen = []

    class NoSearch(FakeLlm):
        def structured(self, *, system, content, output, max_tokens=64000, cached_context=None, stage=None, **kw):
            seen.append(kw)
            if kw.get("search"):
                assert kw["fail_fast"] is True  # sin cuota de búsqueda: se abandona sin esperar
                raise LlmError("Gemini 429: sin cuota de búsqueda")
            if output is WikipediaTitles:
                return super().structured(system=system, content=content, output=output)
            assert "Es una fecha real" in content[0]["text"] and "Buenas tardes, comenzamos" in content[0]["text"]
            assert "La 1" not in content[0]["text"] and "Antena 3" not in content[0]["text"]
            return super().structured(system=system, content=content, output=output, cached_context=cached_context)

    text = context.get(cfg, conn, "2026-11-12", NoSearch())
    assert text.startswith("AVISO: ficha generada sin búsqueda, a partir de los titulares")
    assert context.info(conn, "2026-11-12")["method"] == "titulares"
    context.get(cfg, conn, "2026-11-12", NoSearch(), refresh=True)
    # búsqueda, títulos de Wikipedia (sin artículos: no hay red), titulares; y al rehacer, ya sin búsqueda
    assert [k.get("search") for k in seen] == [True, None, False, None, False]

    class Empty(FakeLlm):  # «la fecha es futura»: ficha sin Gobierno ni oposición
        def structured(self, *, system, content, output, **kw):
            if output is WikipediaTitles:
                return super().structured(system=system, content=content, output=output)
            return output.model_validate({**POLITICAL_CONTEXT, "government_parties": [], "opposition_parties": []}), \
                SimpleNamespace(model="m", usage=None, stop_reason="STOP")

    conn.execute("INSERT INTO episodes (id, source_key, channel, program, external_id, air_date, url) VALUES"
                 " (7, 'x', 'c', 'p', 'x7', '2026-11-14', 'u')")
    conn.execute("INSERT INTO transcript_lines VALUES (7, 0, 0, 1, NULL, 'Buenas noches')")
    text = context.get(cfg, conn, "2026-11-14", Empty())
    assert context.info(conn, "2026-11-14") is None and "AVISO: ficha del 2026-11-12, reutilizada" in text

    class Broken(FakeLlm):
        def structured(self, **kw):
            raise LlmError("caído")

    assert context.get(cfg, conn, "2027-03-01", Broken()) == "ctx"  # sin ficha reciente: config.yaml
    cfg.llm.auto_political_context = False
    assert context.get(cfg, conn, "2026-11-12", NoSearch()) == "ctx"


def test_gemini_search_config_adds_google_search_tool():
    from telesesgo.config import LlmConfig
    from telesesgo.llm import Llm
    llm = Llm(LlmConfig(), client=object())
    assert llm._config("gemini-3.5-flash", "s", PoliticalContext, 100, search=True).tools
    assert not llm._config("gemini-3.5-flash", "s", PoliticalContext, 100).tools


def test_political_context_from_wikipedia_versions_of_that_day(env, monkeypatch):
    from telesesgo import context, wiki
    cfg, conn = env
    asked, tasks = [], []

    def fake_page(title, date, lang="es", **kw):
        asked.append((title, date))
        return wiki.Page(title, 123, "2026-11-08T04:59:41Z", f"{title}: Gobierno de PSOE y Sumar")

    monkeypatch.setattr("telesesgo.wiki.page_at", fake_page)

    class L(FakeLlm):
        def structured(self, *, system, content, output, max_tokens=64000, cached_context=None, stage=None, **kw):
            if output is PoliticalContext:
                tasks.append(content[0]["text"])
            return super().structured(system=system, content=content, output=output, cached_context=cached_context)

    context.get(cfg, conn, "2026-11-12", L())
    titles = [t for t, _ in asked]
    assert "Tercer Gobierno de Pedro Sánchez" in titles and "Elecciones generales de España de 2026" in titles
    assert not any("Antena 3" in t for t in titles)  # nunca se leen artículos sobre medios
    assert all(d == "2026-11-12" for _, d in asked)  # versión de esa fecha
    assert "WIKIPEDIA" in tasks[0] and "Gobierno de PSOE y Sumar" in tasks[0] and "Buenas tardes" in tasks[0]
    row = context.info(conn, "2026-11-12")
    assert row["method"] == "wikipedia" and "oldid=123" in row["sources_json"]


def test_html_to_text_cleans_infobox():
    from telesesgo.wiki import html_to_text
    html = ("<table><tr><th>Partido (s)</th><td><a>PSOE</a><br/><a>Sumar</a></td></tr></table>"
            "<p>Texto<sup class='reference'>[1]</sup> final.</p>")
    assert html_to_text(html) == "Partido (s): PSOE; Sumar\nTexto final."


def test_tidy_removes_government_partners_from_opposition():
    from telesesgo.context import tidy
    ctx = PoliticalContext.model_validate({**POLITICAL_CONTEXT, "parliamentary_partners": ["ERC", "EH Bildu"],
                                           "opposition_parties": ["PP (Feijóo)", "ERC (Gabriel Rufián)", "Sumar"]})
    out = tidy(ctx)
    assert out.opposition_parties == ["PP (Feijóo)"]
    assert "ERC (Gabriel Rufián), Sumar" in out.classification_notes[-1]


# --- Análisis por lotes, reglas de evidencia, léxico y RPM ------------------------------------------

def _segment_all(cfg, conn, ids=(1, 2)):
    for eid in ids:
        segment_episode(cfg, conn, FakeLlm(), conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone())


def test_same_story_of_two_programs_is_analyzed_in_one_blind_request(env):
    from telesesgo.analyze import analyze_episodes
    cfg, conn = env
    conn.execute("UPDATE episodes SET channel = 'CadenaSecreta', program = 'ProgramaSecreto' WHERE id = 1")
    _segment_all(cfg, conn)
    llm = FakeLlm([r["id"] for r in conn.execute("SELECT id FROM stories WHERE ord = 2")])
    assert match_events(cfg, conn, llm, "2026-11-12") == 1
    assert analyze_episodes(cfg, conn, llm, [1, 2]) == 2
    assert llm.calls.count("BatchAnalysis") == 1                       # una sola petición para las dos versiones
    task = llm.tasks[0]
    assert "Pieza 1 · Programa P" in task and "Pieza 2 · Programa P" in task and "Cargas policiales" in task
    assert "CadenaSecreta" not in task and "ProgramaSecreto" not in task
    assert {r[0] for r in conn.execute("SELECT status FROM episodes")} == {"analyzed"}


def test_consecutive_pieces_share_a_request_and_missing_ones_are_retried(env):
    from telesesgo.analyze import analyze_episodes
    cfg, conn = env

    class Seg(FakeLlm):
        def structured(self, *, system, content, output, **kw):
            if output is Segmentation:
                data = {"stories": [_story(0, 0), _story(1, 1), _story(2, 2), _story(3, 3)]}
                return output.model_validate(data), SimpleNamespace(model="f", usage=None, stop_reason="STOP")
            return super().structured(system=system, content=content, output=output, **kw)

    segment_episode(cfg, conn, Seg(), conn.execute("SELECT * FROM episodes WHERE id = 1").fetchone())

    class Forgetful(FakeLlm):
        def structured(self, *, system, content, output, **kw):
            res, msg = super().structured(system=system, content=content, output=output, **kw)
            if output is BatchAnalysis and len(res.analyses) > 1:
                res.analyses.pop()                                      # el modelo se deja la última pieza
            return res, msg

    cfg.llm.batch_max_pieces = 3
    llm = Forgetful()
    assert analyze_episodes(cfg, conn, llm, [1]) == 4
    # 4 piezas: un lote de 3 (devuelve 2) + uno de 1; la que falta se repite sola
    assert sorted(t.count("=== Pieza") for t in llm.tasks) == [1, 1, 3]
    assert conn.execute("SELECT status FROM episodes WHERE id = 1").fetchone()[0] == "analyzed"


def test_evidence_rules_cap_scores_without_verified_media_quotes(env):
    import copy

    from telesesgo.analyze import analyze_episodes
    cfg, conn = env
    _segment_all(cfg, conn, (1,))
    data = copy.deepcopy(ANALYSIS)
    # -2 al Gobierno solo con la cita de una fuente (Belarra, línea 2) → -1
    data["tone_government"] = {"evidence": [{"quote": "Tiene que caer mucha gente", "line": 2, "speaker": "Ione Belarra",
                                             "voice": "fuente", "note": "n"}], "rationale": "r", "score": -2}
    # +1 a la oposición con una cita inventada → 0
    data["tone_opposition"] = _dim(1, "una cita que no existe en la transcripción", 3)
    # orientación sin cita del informativo → 0
    data["ideological_lean"] = {"evidence": [], "rationale": "r", "score": 1}
    data["editorializing"] = True
    data["editorializing_evidence"] = [_q("frase inventada del presentador", 3)]
    data["loaded_language"] = [dict(_loaded("cierra filas", 3), neutral_alternative=None)]
    llm = FakeLlm()
    llm.analysis = data
    analyze_episodes(cfg, conn, llm, [1])
    st = conn.execute("SELECT * FROM stories WHERE episode_id = 1 AND ord = 2").fetchone()
    assert (st["tone_government"], st["tone_opposition"], st["ideological_lean"], st["editorializing"]) == (-1, 0, 0, 0)
    import json
    notes = json.loads(st["rule_notes"])
    assert any("solo citas de fuentes" in n for n in notes) and any("sin alternativa neutra" in n for n in notes)
    assert conn.execute("SELECT count(*) FROM evidence WHERE dimension = 'loaded_language'").fetchone()[0] == 0


def test_schema_asks_for_evidence_before_scores():
    from telesesgo.llm import gemini_schema
    dim = list(gemini_schema(StoryAnalysis)["properties"]["tone_government"]["properties"])
    assert dim == ["evidence", "rationale", "score"]
    order = list(gemini_schema(StoryAnalysis)["properties"])
    assert order.index("loaded_language") < order.index("tone_government") < order.index("lean_confidence")


def test_lexicon_finds_terms_without_accents_and_attributes_voice(env):
    from telesesgo import lexicon
    from telesesgo.htmlreport import build_day_report
    cfg, conn = env
    conn.execute("UPDATE transcript_lines SET text = 'Vox, la formación ULTRADERECHISTA, arremete contra el Gobierno.',"
                 " speaker = 'SPEAKER_00' WHERE episode_id = 1 AND idx = 1")
    conn.execute("UPDATE transcript_lines SET text = 'Son unos fachas, dice el portavoz.', speaker = 'SPEAKER_01'"
                 " WHERE episode_id = 1 AND idx = 2")
    _speakers(conn, 1, [("SPEAKER_00", 30.0, None), ("SPEAKER_01", 8.0, None)])
    from telesesgo.schemas import SpeakerId
    from telesesgo import voices
    voices.apply_llm_ids(conn, 1, [SpeakerId(label="H01", role="fuente", name="Portavoz", evidence_line=2)])
    _segment_all(cfg, conn, (1,))
    rows = {r["note"]: r for r in conn.execute("SELECT * FROM evidence WHERE dimension = 'lexicon'")}
    assert {"ultraderecha", "arremete / carga contra", "facha"} <= set(rows)
    assert rows["ultraderecha"]["voice"] == "medio" and rows["facha"]["voice"] == "fuente"
    assert "ULTRADERECHISTA" in rows["ultraderecha"]["quote"]
    page = build_day_report(cfg, conn, "2026-11-12").read_text(encoding="utf-8")
    assert "Detector de léxico" in page
    # Las del léxico no cuentan como citas verificadas del modelo
    from telesesgo.htmlreport import _program_metrics
    m = _program_metrics(conn, conn.execute("SELECT * FROM episodes WHERE id = 1").fetchone())
    assert (m["verified"], m["quotes"]) == (0, 0)
    n = conn.execute("SELECT count(*) FROM evidence WHERE dimension = 'lexicon'").fetchone()[0]
    assert lexicon.scan_date(cfg, conn, "2026-11-12") == n          # rehacerlo no duplica


def test_lexicon_pairs_are_symmetric():
    from telesesgo import lexicon
    import yaml
    raw = yaml.safe_load(lexicon.DEFAULT_PATH.read_text(encoding="utf-8"))["terms"]
    names = {t["term"] for t in raw}
    for t in raw:
        if t.get("pair"):
            assert t["pair"] in names, f"{t['term']}: falta su par {t['pair']}"
    assert len(lexicon.load()) == len(raw)


def test_router_default_rpm_and_learned_limits_persist(env):
    from datetime import datetime, timezone

    from google.genai import errors

    from telesesgo.quota import Limits, QuotaRouter, parse_rate_limit
    cfg, conn = env
    clock = FakeClock()
    now = lambda: datetime(2026, 11, 27, 12, tzinfo=timezone.utc)
    router = QuotaRouter({}, safety=1.0, default_rpm=2, clock=clock, sleep=clock.sleep, now=now)
    router.seed_from_db(conn)
    router.acquire(["m"]); router.acquire(["m"])
    router.acquire(["m"])                                   # tercera en el mismo minuto: espera
    assert 59 < sum(clock.slept) < 62

    exc = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
            {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "quotaValue": "1"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "3s"}]}})
    info = parse_rate_limit(exc)
    assert (info.metric, info.limit, info.daily) == ("rpm", 1, False)
    router.rate_limited("m", info)
    assert conn.execute("SELECT rpm FROM model_limits WHERE model = 'm'").fetchone()[0] == 1

    tokens = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
            {"quotaId": "GenerateContentInputTokensPerModelPerMinute-FreeTier", "quotaValue": "250000"}]}]}})
    assert parse_rate_limit(tokens).metric == "tpm"

    # Nueva ejecución: el límite aprendido y la petición del último minuto se leen de la BD.
    usage = SimpleNamespace(input_tokens=10, output_tokens=1)
    db.log_usage(conn, None, "analyze", "m", usage, "STOP")
    conn.execute("UPDATE llm_usage SET created_at = '2026-11-27 11:59:40'")
    conn.commit()
    clock2 = FakeClock()
    fresh = QuotaRouter({}, safety=1.0, default_rpm=5, clock=clock2, sleep=clock2.sleep, now=now)
    fresh.seed_from_db(conn)
    status = {r["model"]: r for r in fresh.status(["m"])}
    assert status["m"]["rpm"] == 1 and status["m"]["last_minute"] == 1
    fresh.acquire(["m"])                                    # espera a que salga la de hace 20 s (~40 s)
    assert 35 < sum(clock2.slept) < 45


def test_deanonymize_handles_plural_and_lists(env):
    from telesesgo.notes import aliases, deanonymize
    cfg, conn = env
    a = aliases(conn, "2026-11-12")
    assert set(a.values()) == {"Programa A", "Programa B"}
    text = ("Mientras los programas A y B se centran en X, el Programa A abre con Y. Programas B, A coinciden. "
            "La edición B. Un programa a las 21h. Programa Z.")
    out = deanonymize(text, conn, "2026-11-12")
    assert "los programas P1 y P2 se centran" in out and "el P1 abre" in out and "Programas P2, P1 coinciden" in out
    assert "La edición P2" in out and "programa a las 21h" in out and "Programa Z" in out  # lo demás no se toca


def test_media_loaded_language_toward_a_bloc_sets_tone(env):
    """Expresión cargada verificada del informativo hacia un bloque y tono 0/null hacia él → ±1, igual para todos."""
    import copy
    import json

    from telesesgo.analyze import analyze_episodes
    cfg, conn = env
    _segment_all(cfg, conn, (1,))
    data = copy.deepcopy(ANALYSIS)
    data["actors"].append({"name": "Partido Popular", "kind": "partido", "affiliation": None, "bloc": "oposicion",
                           "role": "mencionado", "speaks_on_air": False, "voice_lines": [], "mention_lines": [3],
                           "tone_rationale": "r", "tone": 0})
    data["tone_government"] = _dim(0)
    data["tone_opposition"] = _dim(None)
    data["loaded_language"] = [_loaded("cierra filas", 3, target="Partido Popular"),            # medio → oposición
                               _loaded("Tiene que caer mucha gente", 2, target="Gobierno")]       # fuente: no cuenta
    llm = FakeLlm()
    llm.analysis = data
    analyze_episodes(cfg, conn, llm, [1])
    st = conn.execute("SELECT * FROM stories WHERE episode_id = 1 AND ord = 2").fetchone()
    assert st["tone_opposition"] == -1 and st["tone_government"] == 0
    assert any("lenguaje cargado del informativo" in n for n in json.loads(st["rule_notes"]))


def test_model_that_cannot_serve_schema_is_skipped(monkeypatch):
    from google.genai import errors

    from telesesgo import llm as llm_mod
    from telesesgo.config import LlmConfig
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    too_complex = errors.ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message":
        "The specified schema produces a constraint that has too many states for serving."}})
    models = _FakeModels([too_complex, _resp('{"events": []}'), _resp('{"events": []}')])
    llm = llm_mod.Llm(LlmConfig(model="gemma-4-31b-it", fallback_models=["gemini-3.1-flash-lite"]),
                      SimpleNamespace(models=models))
    for _ in range(2):
        llm.structured(system="s", content=[{"type": "text", "text": "a"}], output=EventMatching)
    assert [c["model"] for c in models.calls] == ["gemma-4-31b-it", "gemini-3.1-flash-lite", "gemini-3.1-flash-lite"]


def test_transcript_json_carries_speakers_after_segmentation(env, tmp_path):
    import json

    from telesesgo import voices
    from telesesgo.schemas import SpeakerId
    from telesesgo.transcribe import export_json
    cfg, conn = env
    conn.execute("INSERT INTO transcripts (episode_id, model, language, diarized, json_path) VALUES (1, 'm', 'es', 1,"
                 " '/mnt/c/otra/maquina/t1.json')")  # ruta de otra máquina: no se usa
    from telesesgo.transcribe import transcript_json_path
    path = transcript_json_path(cfg, conn.execute("SELECT * FROM episodes WHERE id = 1").fetchone())
    conn.executemany("UPDATE transcript_lines SET speaker = ? WHERE episode_id = 1 AND idx = ?",
                     [("SPEAKER_00", 0), ("SPEAKER_00", 1), ("SPEAKER_01", 2), (None, 3), ("SPEAKER_00", 4)])
    _speakers(conn, 1, [("SPEAKER_00", 30.0, None), ("SPEAKER_01", 8.0, None)])
    voices.apply_llm_ids(conn, 1, [SpeakerId(label="H01", role="fuente", name="Ione Belarra", evidence_line=2)])
    assert export_json(cfg, conn, 1) == path
    data = json.loads(path.read_text(encoding="utf-8"))
    lines = {l["idx"]: l for l in data["lines"]}
    assert lines[2] == {"idx": 2, "start": 12.0, "end": 20.0, "speaker": "H01", "role": "fuente", "name": "Ione Belarra",
                        "text": LINES[2].text}
    assert lines[1]["speaker"] == "H00" and lines[1]["role"] == "presentador"
    assert "speaker" not in lines[3] and "name" not in lines[3]          # sin hablante: sin claves vacías
    assert data["diarized"] is True and data["speakers"][0]["speaker"] == "H00"
