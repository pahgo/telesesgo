"""Cliente de Gemini (Google AI Studio) con salida estructurada validada con pydantic.

Credenciales: variable GEMINI_API_KEY (o GOOGLE_API_KEY), normalmente en el fichero .env del proyecto.
El modelo de cada petición lo elige `quota.QuotaRouter` según la cuota que le queda a cada uno (RPM, TPM,
RPD), para no llegar a los 429; las peticiones simultáneas se limitan con una cola con prioridad (la
segmentación pasa delante del análisis). Los 5xx y fallos de red se reintentan y, si se repiten, se aparta
el modelo unos minutos.
"""

from __future__ import annotations

import copy
import logging
import os
import random
import threading
import time
from types import SimpleNamespace
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .config import LlmConfig
from .quota import STAGE_PRIORITY, Limits, PrioritySlots, QuotaExhausted, QuotaRouter, parse_rate_limit

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

RETRY_STATUS = {408, 429, 500, 502, 503, 504}
# effort de config.yaml -> thinking_level (Gemini 3.x) / thinking_budget (Gemini 2.x)
THINKING_LEVEL = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "xhigh": "XHIGH", "max": "XHIGH"}
CHECK_TIMEOUT_S = 60
THINKING_BUDGET = {"low": 1024, "medium": 4096, "high": 16384, "xhigh": 24576, "max": 32768}


class LlmError(RuntimeError):
    pass


def _transient_errors() -> tuple[type[BaseException], ...]:
    """Timeouts y fallos de conexión (httpx/httpx2 dentro del SDK) además de los de red de Python."""
    try:
        from google.genai import _api_client
        extra = tuple(getattr(_api_client, "_HTTPX_TRANSIENT_EXC", ()))
    except Exception:
        extra = ()
    return (OSError, TimeoutError, *extra)


def api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def gemini_schema(model: type[BaseModel]) -> dict:
    """JSON Schema de pydantic con las referencias ($ref/$defs) resueltas en línea."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                target = copy.deepcopy(defs[node["$ref"].split("/")[-1]])
                extra = {k: v for k, v in node.items() if k != "$ref"}
                return resolve({**target, **extra})
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)


def _text_of(content: list[dict]) -> list[str]:
    return [block["text"] for block in content if block.get("type", "text") == "text" and block.get("text")]


def _daily_quota_exceeded(exc: BaseException) -> bool:
    return parse_rate_limit(exc).daily


def _cache_unavailable(exc) -> bool:
    """400/403 (modelo o tamaño sin caché) o 429 de almacenamiento de caché (0 en el nivel gratuito)."""
    code = getattr(exc, "code", None)
    return code in (400, 403) or (code == 429 and parse_rate_limit(exc).cache_storage)


class ContextCache:
    """Contexto común de un episodio, cacheado explícitamente por modelo durante un máximo de una hora.

    Si un modelo no admite caché (o la cuenta no tiene cuota de caché), se marca en `unavailable`, que
    comparte todo el proceso: no se vuelve a intentar con ese modelo y el contexto se envía en línea,
    al principio de la petición, para aprovechar la caché implícita del proveedor."""

    def __init__(self, client, slots, system: str, contents: list[str], ttl_s: int = 3600,
                 unavailable: set[str] | None = None, enabled: bool = True):
        self.client = client
        self.slots = slots
        self.system = system
        self.contents = contents
        self.ttl_s = ttl_s
        self.enabled = enabled
        self._lock = threading.Lock()
        self._names: dict[str, str] = {}
        self._unavailable = unavailable if unavailable is not None else set()
        self._pending_write_tokens: dict[str, int | None] = {}

    def name_for(self, model: str) -> str | None:
        if not self.enabled:
            return None
        with self._lock:
            if model in self._names:
                return self._names[model]
            if model in self._unavailable:
                return None

            from google.genai import errors, types

            content = types.Content(
                role="user",
                parts=[types.Part.from_text(text=text) for text in self.contents],
            )
            try:
                with _slot(self.slots, 0):
                    cached = self.client.caches.create(
                        model=model,
                        config=types.CreateCachedContentConfig(
                            system_instruction=self.system,
                            contents=[content],
                            ttl=f"{self.ttl_s}s",
                        ),
                    )
            except errors.APIError as exc:
                if not _cache_unavailable(exc):
                    raise
                detail = (getattr(exc, "message", None) or str(exc)).splitlines()[0][:160]
                log.warning("Sin caché de contexto con %s (%s); se envía en línea", model, detail)
                self._unavailable.add(model)
                return None

            self._names[model] = cached.name
            metadata = getattr(cached, "usage_metadata", None)
            self._pending_write_tokens[model] = getattr(metadata, "total_token_count", None)
            return cached.name

    def inline_contents(self) -> list[str]:
        return list(self.contents)

    def take_write_tokens(self, model: str) -> int | None:
        with self._lock:
            return self._pending_write_tokens.pop(model, None)

    def close(self) -> None:
        from google.genai import errors

        with self._lock:
            caches = list(self._names.items())
            self._names.clear()
        for model, name in caches:
            try:
                with _slot(self.slots, 0):
                    self.client.caches.delete(name)
            except (errors.APIError, *_transient_errors()) as exc:
                log.warning("No se pudo eliminar la caché de %s (expirará en %d s): %s",
                            model, self.ttl_s, str(exc).splitlines()[0][:160])


def _slot(slots, priority: int):
    return slots.slot(priority) if isinstance(slots, PrioritySlots) else slots


def estimate_tokens(*texts: str) -> int:
    """Aproximación barata (castellano: ~3,5 caracteres por token) para reservar TPM."""
    return int(sum(len(t) for t in texts) / 3.5) + 50


class Llm:
    def __init__(self, cfg: LlmConfig, client=None, *, router: QuotaRouter | None = None):
        self.cfg = cfg
        if client is None:
            from google import genai
            from google.genai import types

            key = api_key()
            if not key:
                raise LlmError("Falta GEMINI_API_KEY: añádela al fichero .env del proyecto (ver README)")
            client = genai.Client(api_key=key, http_options=types.HttpOptions(
                timeout=cfg.timeout_s * 1000, api_version="v1beta"))
        self.client = client
        self._slots = PrioritySlots(max(1, cfg.max_concurrency))
        self._no_cache: set[str] = set()
        # (modelo, esquema) que el modelo no puede servir (400 «too many states»: p. ej. Gemma con el esquema por lotes)
        self._schema_unsupported: set[tuple[str, str]] = set()
        self.router = router or QuotaRouter(
            {m: Limits(**lim.model_dump()) for m, lim in cfg.limits.items()},
            safety=cfg.quota_safety, default_rpm=cfg.default_rpm, sleep=lambda s: time.sleep(s))

    @property
    def models(self) -> list[str]:
        return list(dict.fromkeys([self.cfg.model, *self.cfg.fallback_models]))

    def models_for(self, stage: str) -> list[str]:
        return list(dict.fromkeys(self.cfg.stage_models.get(stage) or self.models))

    def effort_for(self, stage: str) -> str:
        return self.cfg.effort_by_stage.get(stage, self.cfg.effort)

    def seed_quota(self, conn) -> None:
        """Lo ya gastado hoy (día del Pacífico) cuenta para la cuota diaria de cada modelo."""
        self.router.seed_from_db(conn)

    def quota_summary(self) -> str:
        return self.router.summary()

    def cache_context(self, *, system: str, content: list[dict], ttl_s: int = 3600) -> ContextCache:
        return ContextCache(self.client, self._slots, system, _text_of(content), ttl_s,
                            unavailable=self._no_cache, enabled=self.cfg.context_cache)

    def _config(self, model: str, system: str, output: type[BaseModel], max_tokens: int,
                cached_content: str | None = None, effort: str | None = None, search: bool = False):
        from google.genai import types

        effort = effort or self.cfg.effort
        if model.startswith("gemini-2"):
            thinking = types.ThinkingConfig(thinking_budget=THINKING_BUDGET[effort])
        elif model.startswith("gemma-"):  # Gemma solo admite MINIMAL o HIGH
            thinking = types.ThinkingConfig(thinking_level="MINIMAL" if effort == "low" else "HIGH")
        else:
            thinking = types.ThinkingConfig(thinking_level=THINKING_LEVEL[effort])
        config = types.GenerateContentConfig(
            system_instruction=system if cached_content is None else None,
            cached_content=cached_content,
            response_mime_type="application/json",
            response_json_schema=gemini_schema(output),
            max_output_tokens=max_tokens,
            thinking_config=thinking,
            # Búsqueda de Google (grounding): solo para el contexto político de cada fecha.
            tools=[types.Tool(google_search=types.GoogleSearch())] if search else None,
        )
        return config

    def _call(self, *, system: str, contents: list[str], output: type[BaseModel], max_tokens: int,
              cached_context: ContextCache | None = None, stage: str = "other", search: bool = False,
              models: list[str] | None = None, fail_fast: bool = False):
        """generate_content con el modelo que elija el router (cuota) y reintentos ante red y saturación."""
        from google.genai import errors

        models = models or self.models_for(stage)
        if self._schema_unsupported:
            usable = [m for m in models if (m, output.__name__) not in self._schema_unsupported]
            models = usable or models
        priority = STAGE_PRIORITY.get(stage, 1)
        effort = self.effort_for(stage)
        tokens = estimate_tokens(system, *contents, *(cached_context.contents if cached_context else []))
        delay, attempt, overloaded, limited = 5.0, 0, 0, 0
        last_model = None
        while True:
            try:
                model = self.router.acquire(models, tokens, max_wait_s=self.cfg.max_quota_wait_s)
            except QuotaExhausted as exc:
                raise LlmError(f"Gemini agotó la cuota diaria de todos los modelos configurados; {exc}") from exc
            if model != last_model:
                overloaded = 0
            last_model = model
            attempt += 1
            try:
                cache_name = cached_context.name_for(model) if cached_context else None
                request_contents = contents
                if cached_context and not cache_name:
                    request_contents = [*cached_context.inline_contents(), *contents]
                with self._slots.slot(priority):
                    response = self.client.models.generate_content(
                        model=model,
                        contents=request_contents,
                        config=self._config(model, system, output, max_tokens, cache_name, effort, search),
                    )
                self.router.success(model)
                um = getattr(response, "usage_metadata", None)
                self.router.record_tokens(model, tokens, getattr(um, "prompt_token_count", None))
                cache_write_tokens = cached_context.take_write_tokens(model) if cached_context else None
                return model, response, cache_write_tokens
            except errors.APIError as exc:
                code = getattr(exc, "code", None)
                detail = (getattr(exc, "message", None) or str(exc)).splitlines()[0][:160]
                if fail_fast and code in (400, 403, 429):
                    # Petición opcional (p. ej. con búsqueda de Google, que puede no tener cuota en el nivel gratuito):
                    # se abandona sin esperar y sin apartar el modelo para las demás peticiones.
                    raise LlmError(f"Gemini {code} con {model}: {detail}") from exc
                if code == 400 and "too many states" in detail.lower():
                    # El esquema es demasiado complejo para este modelo: se prueba el siguiente sin gastar reintentos.
                    self._schema_unsupported.add((model, output.__name__))
                    log.warning("%s no admite el esquema %s; se usan los demás modelos", model, output.__name__)
                    models = [m for m in models if (m, output.__name__) not in self._schema_unsupported]
                    if not models:
                        raise LlmError(f"Ningún modelo admite el esquema {output.__name__}: {detail}") from exc
                    continue
                if code == 404:
                    self.router.disable(model, "no disponible con esta clave (404)")
                    continue
                if code == 429:
                    info = parse_rate_limit(exc)
                    limited += 1
                    if info.cache_storage and cached_context:  # cuota de caché, no de peticiones
                        self._no_cache.add(model)
                        continue
                    self.router.rate_limited(model, info)
                    if limited > 4 * max(1, self.cfg.max_retries) and not info.daily:
                        raise LlmError(f"Gemini 429 repetidos con {model}: {detail}") from exc
                    continue  # el router espera lo justo o pasa a otro modelo
                if code not in RETRY_STATUS or attempt > self.cfg.max_retries:
                    raise LlmError(f"Gemini {code} con {model}: {detail}") from exc
                overloaded += 1
                log.warning("Gemini %s con %s (intento %d/%d): %s", code, model, attempt, self.cfg.max_retries, detail)
            except _transient_errors() as exc:  # sin respuesta en timeout_s, red caída...
                kind = "sin respuesta" if "timeout" in type(exc).__name__.lower() else "error de red"
                if attempt > self.cfg.max_retries:
                    raise LlmError(f"Gemini {kind} con {model}: {type(exc).__name__} {exc}") from exc
                overloaded += 1
                log.warning("Gemini %s con %s (%s)", kind, model, type(exc).__name__)
            # 5xx o red: tras `overload_retries` seguidos se aparta el modelo (cortocircuito) y el router
            # elige otro; antes, se reintenta el mismo tras una espera corta.
            if overloaded >= self.cfg.overload_retries:
                self.router.overloaded(model)
                overloaded = 0
                continue
            time.sleep(min(60.0, delay) * (1 + random.random() / 2))
            delay *= 2

    def structured(
        self,
        *,
        system: str,
        content: list[dict],
        output: type[T],
        max_tokens: int = 64000,
        cached_context: ContextCache | None = None,
        stage: str = "other",
        search: bool = False,
        models: list[str] | None = None,
        fail_fast: bool = False,
    ) -> tuple[T, object]:
        """Devuelve (objeto validado, metadatos con model/usage/stop_reason/sources) o lanza LlmError.

        search=True activa la búsqueda de Google; `sources` trae entonces las páginas consultadas (título, url)."""
        used, resp, cache_write_tokens = self._call(
            system=system,
            contents=_text_of(content),
            output=output,
            max_tokens=max_tokens,
            cached_context=cached_context,
            stage=stage,
            search=search,
            models=models,
            fail_fast=fail_fast,
        )

        feedback = getattr(resp, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            raise LlmError(f"Gemini bloqueó la petición ({feedback.block_reason})")
        cand = (resp.candidates or [None])[0]
        finish = str(getattr(getattr(cand, "finish_reason", None), "value", getattr(cand, "finish_reason", None)))
        if finish == "MAX_TOKENS":
            raise LlmError("Respuesta truncada por max_output_tokens")
        if finish in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"):
            raise LlmError(f"Gemini cortó la respuesta (finish_reason={finish})")
        text = resp.text or ""
        try:
            parsed = output.model_validate_json(text)
        except ValidationError as exc:
            raise LlmError(f"Salida no válida para {output.__name__} (finish_reason={finish}): {exc}") from exc

        um = getattr(resp, "usage_metadata", None)
        usage = SimpleNamespace(
            input_tokens=getattr(um, "prompt_token_count", None),
            # los tokens de razonamiento se facturan como salida
            output_tokens=(getattr(um, "candidates_token_count", None) or 0) + (getattr(um, "thoughts_token_count", None) or 0),
            cache_read_input_tokens=getattr(um, "cached_content_token_count", None),
            cache_creation_input_tokens=cache_write_tokens,
        )
        model = getattr(resp, "model_version", None) or used
        return parsed, SimpleNamespace(model=model, usage=usage, stop_reason=finish, sources=_grounding_sources(cand))


def _grounding_sources(cand) -> list[dict]:
    """Páginas que consultó la búsqueda de Google (grounding_metadata.grounding_chunks), sin repetir."""
    meta = getattr(cand, "grounding_metadata", None)
    out, seen = [], set()
    for chunk in getattr(meta, "grounding_chunks", None) or []:
        web = getattr(chunk, "web", None)
        uri = getattr(web, "uri", None)
        if uri and uri not in seen:
            seen.add(uri)
            out.append({"title": getattr(web, "title", None) or getattr(web, "domain", None) or uri, "url": uri})
    return out


def check(cfg: LlmConfig) -> None:
    """Comprueba la clave, lista los modelos disponibles y prueba el modelo principal y los de reserva."""
    from google import genai
    from google.genai import errors

    key = api_key()
    if not key:
        raise LlmError("No hay GEMINI_API_KEY en el entorno ni en .env")
    from google.genai import types
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=CHECK_TIMEOUT_S * 1000))
    names = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if ("gemini" in m.name or "gemma" in m.name) and (not actions or "generateContent" in actions):
            names.append(m.name.removeprefix("models/"))
    candidates = list(dict.fromkeys([cfg.model, *cfg.fallback_models]))
    print("Modelos Gemini disponibles con tu clave (* = principal, r = reserva):")
    for n in sorted(names):
        mark = "*" if n == cfg.model else ("r" if n in candidates else " ")
        print(f"  {mark} {n}")

    class Ping(BaseModel):
        ok: bool
        saludo: str

    print(f"\nPrueba de cada modelo configurado (una llamada, máximo {CHECK_TIMEOUT_S} s cada una):")
    working = []
    for name in candidates:
        if names and name not in names:
            print(f"  ✗ {name}: no aparece en la lista de tu clave")
            continue
        one = Llm(cfg.model_copy(update={"model": name, "fallback_models": [], "max_retries": 0, "overload_retries": 99,
                                         "effort": "low"}), client)
        print(f"  … {name}", end="", flush=True)
        t0 = time.monotonic()
        try:
            res, meta = one.structured(system="Responde en JSON.", content=[{"type": "text", "text": "Di hola."}],
                                       output=Ping, max_tokens=2048)
            print(f"\r  ✓ {name}: responde en {time.monotonic() - t0:.1f} s")
            working.append(name)
        except (LlmError, errors.APIError, *_transient_errors()) as exc:
            msg = str(exc).replace("\n", " ")[:150]
            if "timeout" in type(exc).__name__.lower() or "sin respuesta" in msg:
                msg = f"sin respuesta en {CHECK_TIMEOUT_S} s"
            print(f"\r  ✗ {name}: {msg}")
    print()
    if not working:
        raise LlmError("Ningún modelo configurado responde ahora mismo. Si son 503, Google está saturado: "
                       "prueba más tarde o añade otro modelo a llm.fallback_models en config.yaml.")
    if working[0] != cfg.model:
        print(f"El principal no responde ahora; el pipeline usará {working[0]} (reserva) hasta que se recupere.")
    else:
        print("Todo correcto.")
