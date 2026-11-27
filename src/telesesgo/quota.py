"""Reparto de peticiones entre modelos según su cuota, para no llegar a los 429.

Cada modelo lleva su cuenta local:
  * RPM y TPM en una ventana deslizante de 60 s;
  * RPD desde la medianoche del Pacífico (cuando Google reinicia las cuotas diarias), sembrado al arrancar
    con lo ya consumido hoy según `llm_usage`;
  * enfriamiento hasta la hora que diga el 429 (`RetryInfo.retryDelay`), o hasta el reinicio diario si la
    cuota agotada es la diaria; los límites que trae el 429 (`quotaValue`) se aprenden;
  * cortocircuito ante 5xx/timeouts: se aparta el modelo unos minutos y después se vuelve a él.

`acquire(models)` devuelve el primer modelo de la lista (en orden de preferencia) con margen; si ninguno lo
tiene, espera exactamente lo que falta para que alguno lo tenga. Si todos han agotado la cuota del día,
lanza `QuotaExhausted`.
"""

from __future__ import annotations

import heapq
import itertools
import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

PACIFIC = ZoneInfo("America/Los_Angeles")
WINDOW_S = 60.0
DEFAULT_COOLDOWN_S = 30.0        # 429 por minuto sin retryDelay
BREAKER_BASE_S = 60.0            # 5xx repetidos: 1, 2, 4... min
BREAKER_MAX_S = 600.0

# Prioridad de cada etapa en la cola de peticiones (menor = antes).
STAGE_PRIORITY = {"segment": 0, "analyze": 1, "match": 2, "notes": 2}


class QuotaExhausted(RuntimeError):
    pass


@dataclass
class Limits:
    rpm: int | None = None
    tpm: int | None = None
    rpd: int | None = None


@dataclass
class _ModelState:
    limits: Limits
    recent: deque = field(default_factory=deque)       # (t, tokens) de los últimos 60 s
    day: str = ""
    day_count: int = 0
    cool_until: float = 0.0                            # 429 por minuto o cortocircuito
    exhausted_day: str | None = None                   # día del Pacífico en que agotó la cuota diaria
    failures: int = 0                                  # 5xx seguidos
    disabled: bool = False                             # 404: no disponible con esta clave
    # Estadísticas de la ejecución
    requests: int = 0
    rate_limited: int = 0
    overloaded: int = 0


def pacific_day(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).astimezone(PACIFIC).date().isoformat()


def pacific_midnight_utc(now: datetime | None = None) -> datetime:
    """Inicio del día del Pacífico actual, en UTC (para consultar `llm_usage`, que guarda UTC)."""
    local = (now or datetime.now(timezone.utc)).astimezone(PACIFIC)
    return local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)


def seconds_to_reset(now: datetime | None = None) -> float:
    now = now or datetime.now(timezone.utc)
    nxt = pacific_midnight_utc(now) + timedelta(days=1)
    return max(1.0, (nxt - now).total_seconds())


# --- Lectura de los 429 de Google ----------------------------------------------

@dataclass
class RateLimitInfo:
    daily: bool
    retry_after: float | None
    limit: int | None
    cache_storage: bool        # cuota de almacenamiento de caché explícita (0 en el nivel gratuito)


def _details(exc) -> list[dict]:
    d = getattr(exc, "details", None)
    if isinstance(d, dict):
        d = d.get("error", d).get("details", [])
    return d if isinstance(d, list) else []


def parse_rate_limit(exc) -> RateLimitInfo:
    text = str(getattr(exc, "message", "") or "") + " " + str(exc)
    low = text.lower()
    quota_ids, limit, retry = [], None, None
    for item in _details(exc):
        t = item.get("@type", "")
        if t.endswith("QuotaFailure"):
            for v in item.get("violations", []):
                quota_ids.append(v.get("quotaId", ""))
                try:
                    limit = int(v.get("quotaValue"))
                except (TypeError, ValueError):
                    pass
        elif t.endswith("RetryInfo"):
            m = re.fullmatch(r"([\d.]+)s", str(item.get("retryDelay", "")))
            if m:
                retry = float(m.group(1))
    if retry is None:
        m = re.search(r"retry in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", low)
        if m:
            retry = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + float(m.group(3))
    if limit is None:
        m = re.search(r"limit: (\d+)", low)
        limit = int(m.group(1)) if m else None
    ids = " ".join(quota_ids).lower()
    daily = "perday" in ids or "per day" in low or "daily quota" in low
    return RateLimitInfo(daily=daily, retry_after=retry, limit=limit,
                         cache_storage="cachedcontentstorage" in (ids + low))


# --- Cola de peticiones con prioridad ------------------------------------------

class PrioritySlots:
    """Semáforo en el que, si hay cola, entra antes la petición de menor prioridad (FIFO a igualdad)."""

    def __init__(self, n: int):
        self._free = max(1, n)
        self._cond = threading.Condition()
        self._queue: list[tuple[int, int]] = []
        self._seq = itertools.count()

    def acquire(self, priority: int = 1) -> None:
        with self._cond:
            ticket = (priority, next(self._seq))
            heapq.heappush(self._queue, ticket)
            while not (self._free > 0 and self._queue[0] == ticket):
                self._cond.wait()
            heapq.heappop(self._queue)
            self._free -= 1
            self._cond.notify_all()

    def release(self) -> None:
        with self._cond:
            self._free += 1
            self._cond.notify_all()

    def slot(self, priority: int = 1):
        slots = self

        class _Ctx:
            def __enter__(self):
                slots.acquire(priority)

            def __exit__(self, *exc):
                slots.release()

        return _Ctx()


# --- Router ---------------------------------------------------------------------

class QuotaRouter:
    def __init__(self, limits: dict[str, Limits] | None = None, *, safety: float = 0.9,
                 clock=time.monotonic, sleep=time.sleep, now=lambda: datetime.now(timezone.utc)):
        self._limits = dict(limits or {})
        self.safety = safety
        self._clock, self._sleep, self._now = clock, sleep, now
        self._lock = threading.Lock()
        self._state: dict[str, _ModelState] = {}
        self.waited_s = 0.0

    # -- estado
    def _st(self, model: str) -> _ModelState:
        st = self._state.get(model)
        if st is None:
            st = self._state[model] = _ModelState(limits=self._limits.get(model, Limits()))
        today = pacific_day(self._now())
        if st.day != today:  # nuevo día del Pacífico: cuota diaria nueva
            st.day, st.day_count, st.exhausted_day = today, 0, None
        return st

    def seed_from_db(self, conn) -> None:
        """Cuenta lo ya consumido hoy (día del Pacífico) por cada modelo en `llm_usage`."""
        since = pacific_midnight_utc(self._now()).strftime("%Y-%m-%d %H:%M:%S")
        try:
            rows = conn.execute("SELECT model, count(*) FROM llm_usage WHERE created_at >= ? GROUP BY model",
                                (since,)).fetchall()
        except Exception as exc:  # BD antigua o sin tabla: se empieza de cero
            log.debug("No se pudo sembrar la cuota: %s", exc)
            return
        with self._lock:
            for model, n in rows:
                for name in {model, _base_name(model)}:
                    self._st(name).day_count = max(self._st(name).day_count, n)

    # -- elección
    def _cap(self, value: int | None) -> float | None:
        return None if value is None else max(1.0, value * self.safety)

    def _wait_for(self, st: _ModelState, tokens: int, t: float) -> float | None:
        """0 si el modelo admite ya la petición; segundos que faltan; None si está agotado por hoy."""
        if st.disabled or st.exhausted_day == st.day:
            return None
        rpd = self._cap(st.limits.rpd)
        if rpd is not None and st.day_count >= rpd:
            return None
        while st.recent and t - st.recent[0][0] >= WINDOW_S:
            st.recent.popleft()
        wait = max(0.0, st.cool_until - t)
        rpm = self._cap(st.limits.rpm)
        if rpm is not None and len(st.recent) >= rpm:
            wait = max(wait, st.recent[0][0] + WINDOW_S - t)
        tpm = self._cap(st.limits.tpm)
        if tpm is not None and st.recent:
            used = sum(n for _, n in st.recent)
            if used + tokens > tpm:  # esperar a que salgan de la ventana los tokens necesarios
                need = used + tokens - tpm
                for ts, n in st.recent:
                    need -= n
                    if need <= 0:
                        wait = max(wait, ts + WINDOW_S - t)
                        break
        return wait

    def acquire(self, models: list[str], tokens: int = 0, max_wait_s: float = 3600.0) -> str:
        waited = 0.0
        while True:
            with self._lock:
                t = self._clock()
                best_wait, alive = None, False
                for m in models:
                    st = self._st(m)
                    w = self._wait_for(st, tokens, t)
                    if w is None:
                        continue
                    alive = True
                    if w <= 0:
                        st.recent.append((t, tokens))
                        st.day_count += 1
                        st.requests += 1
                        return m
                    best_wait = w if best_wait is None else min(best_wait, w)
                if not alive:
                    raise QuotaExhausted("ningún modelo tiene cuota hoy o está disponible ("
                                         + ", ".join(models) + ")")
            if waited >= max_wait_s:
                raise QuotaExhausted(f"sin cuota disponible tras esperar {waited:.0f} s")
            pause = min(best_wait or 1.0, max_wait_s - waited) + 0.05
            log.info("Cuota: ningún modelo libre; espera de %.0f s", pause)
            self._sleep(pause)
            waited += pause
            with self._lock:
                self.waited_s += pause

    def record_tokens(self, model: str, estimated: int, actual: int | None) -> None:
        """Corrige la reserva de tokens con lo que dice la respuesta."""
        if not actual:
            return
        with self._lock:
            st = self._st(model)
            for i in range(len(st.recent) - 1, -1, -1):
                ts, n = st.recent[i]
                if n == estimated:
                    st.recent[i] = (ts, actual)
                    break

    # -- resultados
    def success(self, model: str) -> None:
        with self._lock:
            st = self._st(model)
            st.failures = 0

    def rate_limited(self, model: str, info: RateLimitInfo) -> None:
        with self._lock:
            st = self._st(model)
            st.rate_limited += 1
            if info.daily:
                st.exhausted_day = st.day
                if info.limit is not None:
                    st.limits.rpd = info.limit
                log.warning("Cuota diaria de %s agotada (límite %s); vuelve en %.1f h", model,
                            info.limit or "?", (info.retry_after or seconds_to_reset(self._now())) / 3600)
            else:
                cool = info.retry_after if info.retry_after is not None else DEFAULT_COOLDOWN_S
                st.cool_until = max(st.cool_until, self._clock() + cool)
                if info.limit is not None and st.limits.rpm is None:
                    st.limits.rpm = info.limit
                log.info("%s limitado por minuto; enfriamiento de %.0f s", model, cool)

    def disable(self, model: str, reason: str) -> None:
        """El modelo no sirve en esta ejecución (p. ej. 404): no se vuelve a elegir."""
        with self._lock:
            st = self._st(model)
            st.disabled = True
        log.warning("%s %s; se usan los demás modelos", model, reason)

    def overloaded(self, model: str) -> None:
        with self._lock:
            st = self._st(model)
            st.overloaded += 1
            st.failures += 1
            cool = min(BREAKER_MAX_S, BREAKER_BASE_S * 2 ** (st.failures - 1))
            st.cool_until = max(st.cool_until, self._clock() + cool)
            log.warning("%s saturado (%d seguidos); se aparta %.0f s", model, st.failures, cool)

    def is_exhausted(self, model: str) -> bool:
        with self._lock:
            st = self._st(model)
            return self._wait_for(st, 0, self._clock()) is None

    def summary(self) -> str:
        with self._lock:
            parts = [f"{m}: {s.requests} pet. (hoy {s.day_count}"
                     + (f"/{s.limits.rpd}" if s.limits.rpd else "") + ")"
                     + (f", {s.rate_limited}×429" if s.rate_limited else "")
                     + (f", {s.overloaded}×5xx" if s.overloaded else "")
                     for m, s in self._state.items() if s.requests or s.rate_limited or s.overloaded]
        if self.waited_s >= 1:
            parts.append(f"espera por cuota {self.waited_s:.0f} s")
        return "; ".join(parts)


def _base_name(model: str) -> str:
    """`gemini-3.1-flash-lite-001` (model_version de la respuesta) -> `gemini-3.1-flash-lite`."""
    return re.sub(r"-(\d{3}|preview-[\d-]+|latest)$", "", model)
