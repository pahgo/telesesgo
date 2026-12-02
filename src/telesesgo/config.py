"""Carga y validación de config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class SourceConfig(BaseModel):
    key: str
    channel: str
    program: str
    type: Literal["rtve", "atresplayer", "ytdlp"]
    enabled: bool = True
    program_id: int | None = None  # rtve
    format_id: str | None = None  # atresplayer
    url: str | None = None  # ytdlp
    title_regex: str | None = None
    min_duration_s: int = 1200
    # Franja de la edición: "mediodia" (14-15 h) o "noche" (20-21 h). Se usa en `telesesgo run --edicion`.
    edition: Literal["mediodia", "noche"] | None = None


class DownloadConfig(BaseModel):
    format: str = "ba/b"
    transcode_bitrate: str | None = "24k"
    cookies_file: str | None = None
    # Descargas simultáneas. Van en paralelo con la transcripción en `run`.
    workers: int = 4
    # Carpeta temporal para la descarga y la recodificación. Por defecto, la de temporales del sistema
    # (disco de Linux): escribir los fragmentos en C: desde WSL/contenedor (9p) frena la transcripción.
    staging_dir: str | None = None


class DiarizationConfig(BaseModel):
    enabled: bool = False
    model: str = "pyannote/speaker-diarization-community-1"
    device: str = "auto"                # auto|cuda|cpu (si la GPU se queda sin memoria, se pasa a CPU)
    batch_size: int = 16                # fragmentos por lote (pyannote trae 1, mucho más lento; 32 desborda 4 GB)
    # Mantener Whisper y pyannote cargados a la vez en la GPU, sin moverlos entre episodios (cambiar de uno a
    # otro cuesta ~10-15 s por episodio). Si falta memoria, se libera Whisper y, si aún no cabe, se usa la CPU.
    keep_loaded: bool = True
    # Reconocimiento de voces conocidas (coseno entre huellas normalizadas)
    match_threshold: float = 0.75       # parecido mínimo (coseno) para dar por reconocida una voz; habitual 0.60-0.80
    match_min_seconds: float = 8.0      # voz mínima de un hablante para intentar reconocerlo
    learn_min_seconds: float = 20.0     # voz mínima para añadirlo o refinarlo en la biblioteca
    learn_min_similarity: float = 0.50  # si la huella nueva se parece menos a la guardada, no se mezcla


class SttConfig(BaseModel):
    model: str = "large-v3-turbo"
    device: str = "auto"
    compute_type: str = "default"
    language: str = "es"
    beam_size: int = 5
    vad_filter: bool = True
    initial_prompt: str | None = None
    # >0: transcripción por lotes (BatchedInferencePipeline), varios fragmentos a la vez en la GPU.
    # 0: modo secuencial clásico. Con 4 GB de VRAM, 8 es un valor prudente.
    batch_size: int = 0
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)


class ModelLimits(BaseModel):
    """Cuotas de un modelo (las del panel https://aistudio.google.com/rate-limit). None = desconocida: se
    aprende del primer 429 que la indique."""
    rpm: int | None = None
    tpm: int | None = None
    rpd: int | None = None


Effort = Literal["low", "medium", "high", "xhigh", "max"]


class LlmConfig(BaseModel):
    provider: Literal["gemini"] = "gemini"
    model: str = "gemini-2.5-flash-lite"
    # Modelos de reserva en orden, también ante cuota diaria agotada (429). El usado queda en analysis_model.
    fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.8-flash"]
    )
    overload_retries: int = 2     # 503 seguidos con un modelo antes de pasar al de reserva
    # Profundidad de razonamiento: thinking_level en Gemini 3.x, thinking_budget en Gemini 2.x.
    effort: Effort = "medium"
    # Razonamiento por etapa (segment, analyze, match, notes); las que no estén usan `effort`.
    effort_by_stage: dict[str, Effort] = Field(default_factory=dict)
    # Modelos por etapa, en orden de preferencia; las que no estén usan model + fallback_models.
    stage_models: dict[str, list[str]] = Field(default_factory=dict)
    # Cuotas por modelo. El router elige el primer modelo con margen y espera lo justo si no hay ninguno.
    limits: dict[str, ModelLimits] = Field(default_factory=dict)
    quota_safety: float = 0.9     # usar como máximo este porcentaje de cada cuota
    # Peticiones por minuto de los modelos sin RPM configurado ni aprendido (los 429 lo corrigen). None = sin tope.
    default_rpm: int | None = 5
    max_quota_wait_s: int = 3600  # espera máxima de una petición a que haya cuota
    # Caché explícita del contexto común de cada episodio. En el nivel gratuito no existe (cuota 0).
    context_cache: bool = True
    max_workers: int = 2          # peticiones de análisis en paralelo
    # Análisis por lotes: varias piezas por petición. Primero, la misma noticia en distintos programas (el cruce se
    # hace antes del análisis); el resto, piezas seguidas de una misma edición. batch_max_pieces: 1 = una por pieza.
    batch_by_event: bool = True
    batch_max_pieces: int = 3
    batch_max_lines: int = 300    # líneas de transcripción por petición, como máximo (con 3 vecinas por lado)
    max_concurrency: int = 2      # tope global de peticiones simultáneas a la API (la segmentación pasa delante)
    max_retries: int = 6          # reintentos ante 429 (cuota) y errores 5xx
    timeout_s: int = 300           # sin respuesta en este tiempo = reintento (y, si se repite, reserva)
    # False: solo se analizan en detalle las piezas políticas (las demás quedan segmentadas, sin puntuar).
    analyze_non_political: bool = True
    # Observaciones automáticas por franja (data/notes/<fecha>-mediodia.md / -noche.md) al final de `run`.
    write_notes: bool = True
    # Contexto político de cada fecha generado por Gemini (context.py). False: se usa `political_context` tal cual.
    auto_political_context: bool = True
    # Buscar en Google lo vigente en la fecha de emisión. Requiere facturación (en el nivel gratuito da 429).
    political_context_search: bool = False
    # Leer Wikipedia en su versión de la fecha de emisión (gratis; 2 peticiones a Gemini por fecha).
    political_context_wikipedia: bool = True
    prompt_version: str = "v5"


class LexiconConfig(BaseModel):
    """Detector de lenguaje cargado por léxico (sin IA, igual para todas las cadenas). En pruebas."""
    enabled: bool = True
    path: Path | None = None      # None = src/telesesgo/lexicon.yaml


class Config(BaseModel):
    data_dir: Path = Path("data")
    db_path: Path = Path("data/telesesgo.db")
    discover_limit: int = 3
    max_age_days: int = 3
    delete_audio_after_transcribe: bool = False
    sources: list[SourceConfig] = Field(default_factory=list)
    download: DownloadConfig = Field(default_factory=DownloadConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    lexicon: LexiconConfig = Field(default_factory=LexiconConfig)
    # Con llm.auto_political_context, notas manuales opcionales que se añaden al contexto generado (y respaldo si
    # Gemini no puede generarlo). Sin él, el contexto completo.
    political_context: str = ""

    @property
    def audio_dir(self) -> Path:
        return self.data_dir / "audio"

    @property
    def transcript_dir(self) -> Path:
        return self.data_dir / "transcripts"

    def source(self, key: str) -> SourceConfig:
        for s in self.sources:
            if s.key == key:
                return s
        raise KeyError(f"Fuente desconocida: {key}")


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = Config.model_validate(raw)
    base = path.parent
    if not cfg.data_dir.is_absolute():
        cfg.data_dir = base / cfg.data_dir
    if not cfg.db_path.is_absolute():
        cfg.db_path = base / cfg.db_path
    if cfg.lexicon.path and not cfg.lexicon.path.is_absolute():
        cfg.lexicon.path = base / cfg.lexicon.path
    if cfg.download.cookies_file and not Path(cfg.download.cookies_file).is_absolute():
        cfg.download.cookies_file = str(base / cfg.download.cookies_file)
    for d in (cfg.data_dir, cfg.audio_dir, cfg.transcript_dir):
        d.mkdir(parents=True, exist_ok=True)
    return cfg
