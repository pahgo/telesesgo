"""Reparto de peticiones entre modelos según su cuota, para no llegar a los 429.

Cada modelo lleva su cuenta local:
  * RPM y TPM en una ventana deslizante de 60 s, sembrada al arrancar con las peticiones del último minuto
    (otra ejecución reciente) y con un RPM por defecto (`default_rpm`) para los modelos sin límite conocido,
    para no tener que chocar con un 429 para saberlo;
  * RPD desde la medianoche del Pacífico (cuando Google reinicia las cuotas diarias), sembrado al arrancar
    con lo ya consumido hoy según `llm_usage`;
  * enfriamiento hasta la hora que diga el 429 (`RetryInfo.retryDelay`), o hasta el reinicio diario si la
    cuota agotada es la diaria; los límites que trae el 429 (`quotaValue`, según su `quotaId`: por minuto, de tokens o diaria) se aprenden y se guardan en la tabla
    `model_limits` para las próximas ejecuciones;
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
import sqlite3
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
STAGE_PRIORITY = {"context": 0, "segment": 0, "analyze": 1, "match": 2, "notes": 2}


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
    metric: str | None = None  # rpm | tpm | rpd: qué cuota es `limit`, según el quotaId del 429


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
    storage = "cachedcontentstorage" in (ids + low)
    if storage:
        metric = None
    elif daily:
        metric = "rpd"
    elif "token" in ids:
        metric = "tpm"
    elif "requests" in ids or "perminute" in ids:
        metric = "rpm"
    else:
        metric = None  # sin quotaId no se sabe a qué cuota se refiere el límite: no se aprende
    return RateLimitInfo(daily=daily, retry_after=retry, limit=limit, cache_storage=storage, metric=metric)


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
    def __init__(self, limits: dict[str, Limits] | None = None, *, safety: float = 0.9, default_rpm: int | None = None,
                 clock=time.monotonic, sleep=time.sleep, now=lambda: datetime.now(timezone.utc)):
        self._limits = dict(limits or {})
        self.safety = safety
        self.default_rpm = default_rpm
        self._db_path: str | None = None
        self._clock, self._sleep, self._now = clock, sleep, now
        self._lock = threading.Lock()
        self._state: dict[str, _ModelState] = {}
        self.waited_s = 0.0

    # -- estado
    def _st(self, model: str) -> _ModelState:
        st = self._state.get(model)
        if st is None:
            base = self._limits.get(model, Limits())
            st = self._state[model] = _ModelState(limits=Limits(base.rpm, base.tpm, base.rpd))
        today = pacific_day(self._now())
        if st.day != today:  # nuevo día del Pacífico: cuota diaria nueva
            st.day, st.day_count, st.exhausted_day = today, 0, None
        return st

    def seed_from_db(self, conn) -> None:
        """Lo ya consumido hoy (día del Pacífico) y en el último minuto por cada modelo, según `llm_usage`, y los
        límites aprendidos de los 429 de ejecuciones anteriores (`model_limits`)."""
        now = self._now()
        since = pacific_midnight_utc(now).strftime("%Y-%m-%d %H:%M:%S")
        minute_ago = (now - timedelta(seconds=WINDOW_S)).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        try:
            rows = conn.execute("SELECT model, count(*) FROM llm_usage WHERE created_at >= ? GROUP BY model",
                                (since,)).fetchall()
            recent = conn.execute("SELECT model, created_at, coalesce(input_tokens, 0) FROM llm_usage"
                                  " WHERE created_at >= ? ORDER BY created_at", (minute_ago,)).fetchall()
            learned = conn.execute("SELECT model, rpm, tpm, rpd FROM model_limits").fetchall()
            path = next((r[2] for r in conn.execute("PRAGMA database_list") if r[1] == "main"), None)
        except Exception as exc:  # BD antigua o sin tabla: se empieza de cero
            log.debug("No se pudo sembrar la cuota: %s", exc)
            return
        self._db_path = path or None
        t = self._clock()
        with self._lock:
            for model, rpm, tpm, rpd in learned:
                st, conf = self._st(model), self._limits.get(model, Limits())
                # Lo configurado manda; lo aprendido rellena lo que falte.
                st.limits = Limits(conf.rpm or rpm, conf.tpm or tpm, conf.rpd or rpd)
            for model, n in rows:
                for name in {model, _base_name(model)}:
                    self._st(name).day_count = max(self._st(name).day_count, n)
            for model, created, tokens in recent:
                try:
                    at = datetime.strptime(created, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                except (TypeError, ValueError):
                    continue
                age = max(0.0, (now - at).total_seconds())
                st = self._st(_base_name(model))
                st.recent.append((t - age, int(tokens)))

    def _persist(self, model: str, limits: Limits) -> None:
        """Guarda un límite aprendido de un 429 (con su propia conexión: se llama desde hilos de petición)."""
        if not self._db_path:
            return
        try:
            with sqlite3.connect(self._db_path, timeout=30) as c:
                c.execute("INSERT INTO model_limits (model, rpm, tpm, rpd, updated_at) VALUES (?, ?, ?, ?, datetime('now'))"
                          " ON CONFLICT(model) DO UPDATE SET rpm = coalesce(excluded.rpm, rpm),"
                          " tpm = coalesce(excluded.tpm, tpm), rpd = coalesce(excluded.rpd, rpd), updated_at = excluded.updated_at",
                          (model, limits.rpm, limits.tpm, limits.rpd))
        except sqlite3.Error as exc:
            log.debug("No se pudo guardar el límite aprendido de %s: %s", model, exc)

    def rpm_of(self, st: _ModelState) -> int | None:
        return st.limits.rpm or self.default_rpm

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
        rpm = self._cap(self.rpm_of(st))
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
        learned = None
        with self._lock:
            st = self._st(model)
            st.rate_limited += 1
            if info.limit is not None and info.metric in ("rpm", "tpm", "rpd") and info.limit > 0:
                # El límite real que dice Google sustituye al configurado si es menor (o si no lo había).
                current = getattr(st.limits, info.metric)
                if current is None or info.limit < current:
                    setattr(st.limits, info.metric, info.limit)
                    learned = Limits(**{info.metric: info.limit})
            if info.daily:
                st.exhausted_day = st.day
                log.warning("Cuota diaria de %s agotada (límite %s); vuelve en %.1f h", model,
                            info.limit or "?", (info.retry_after or seconds_to_reset(self._now())) / 3600)
            else:
                cool = info.retry_after if info.retry_after is not None else DEFAULT_COOLDOWN_S
                st.cool_until = max(st.cool_until, self._clock() + cool)
                log.info("%s limitado por minuto (%s); enfriamiento de %.0f s", model,
                         {"rpm": "peticiones", "tpm": "tokens"}.get(info.metric or "", "?"), cool)
        if learned:
            log.info("%s: límite aprendido del 429 → %s", model, learned)
            self._persist(model, learned)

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

    def status(self, models: list[str]) -> list[dict]:
        """Estado de cada modelo ahora mismo (para `telesesgo cuota`)."""
        with self._lock:
            t = self._clock()
            out = []
            for m in models:
                st = self._st(m)
                wait = self._wait_for(st, 0, t)
                out.append({"model": m, "rpm": self.rpm_of(st), "rpm_source": "conf/aprendido" if st.limits.rpm else
                            ("por defecto" if self.default_rpm else "–"), "last_minute": len(st.recent),
                            "tpm": st.limits.tpm, "rpd": st.limits.rpd, "today": st.day_count,
                            "state": "agotado hoy" if wait is None else ("libre" if wait <= 0 else f"espera {wait:.0f} s")})
            return out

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
