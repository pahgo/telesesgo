"""Esquemas de salida estructurada del LLM (validados con Pydantic)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Scale = Literal[-2, -1, 0, 1, 2]

Section = Literal[
    "sumario", "politica_nacional", "politica_autonomica", "tribunales_corrupcion", "economia_trabajo",
    "internacional", "sucesos_seguridad", "sociedad", "sanidad", "educacion", "medio_ambiente_clima",
    "inmigracion", "ciencia_tecnologia", "cultura_espectaculos", "deportes", "tiempo", "otros",
]

StoryFormat = Literal[
    "sumario_titulares", "pieza_editada", "directo_conexion", "entrevista", "colas_presentador",
    "opinion_comentario", "promocion_autopromo", "otro",
]

Frame = Literal[
    "conflicto",                    # enfrentamiento entre actores, ganadores/perdedores
    "interes_humano",               # historias personales, emoción
    "consecuencias_economicas",     # costes, impacto en bolsillo/empleo
    "moralidad",                    # valores, juicio ético o religioso
    "atribucion_responsabilidad",   # quién causa o debe resolver el problema
    "estrategia_juego_politico",    # cálculo electoral, encuestas, tácticas
    "seguridad_orden_publico",      # amenaza, delincuencia, control
    "gestion_eficacia",             # buena/mala gestión, competencia técnica
    "informativo_neutro",           # exposición factual sin encuadre dominante
]

Bloc = Literal[
    "gobierno", "partido_gobierno", "socio_gobierno", "oposicion", "gobierno_autonomico",
    "institucion_estado", "justicia", "sindicato", "patronal_empresa", "sociedad_civil",
    "experto", "ciudadano", "internacional", "periodista", "otro",
]


class Story(BaseModel):
    start_line: int = Field(description="Índice de la primera línea de la pieza")
    end_line: int = Field(description="Índice de la última línea de la pieza (inclusive)")
    headline: str = Field(description="Titular neutro y descriptivo, sin adjetivos valorativos, máx. 15 palabras")
    summary: str = Field(description="Resumen factual de 1-2 frases")
    section: Section
    story_format: StoryFormat
    tags: list[str] = Field(description="3-6 etiquetas temáticas en minúscula")
    is_political: bool = Field(description=(
        "True solo si la pieza trata de la acción, las decisiones o los conflictos de actores políticos (gobiernos, "
        "partidos, parlamentos, cargos públicos en su papel político), de causas judiciales que afectan a esos actores, de "
        "negociaciones entre Gobierno, sindicatos o patronal, o de un asunto en que los partidos españoles discrepan "
        "abiertamente y la pieza recoge esa discrepancia. False para sucesos, accidentes, catástrofes, tiempo, deportes, "
        "cultura, ciencia, salud o consumo aunque informe una institución (policía, AEMET, Protección Civil, un hospital) o "
        "un cargo inaugure, visite o dé datos, salvo que la pieza recoja una controversia política. En internacional, True "
        "solo si intervienen actores políticos españoles o la pieza recoge la postura enfrentada de partidos españoles"))


class SpeakerId(BaseModel):
    label: str = Field(description="Etiqueta del hablante tal como aparece en la transcripción, p. ej. 'H03'")
    role: Literal["presentador", "reportero", "fuente", "desconocido"] = Field(
        description="presentador = conductor del informativo; reportero = redactor, enviado o voz en off de la cadena; "
                    "fuente = cualquier persona cuya voz se reproduce (políticos, entrevistados, manifestantes...)")
    name: str | None = Field(description="Nombre completo si el informativo lo dice o es inequívoco; null si no")
    evidence_line: int | None = Field(description="Línea donde se le nombra o se deduce su identidad")


class Segmentation(BaseModel):
    stories: list[Story]
    speakers: list[SpeakerId] = Field(
        default_factory=list,
        description="Identificación de cada etiqueta de hablante (solo si la transcripción trae etiquetas Hnn)")


Voice = Literal["medio", "fuente"]
VOICE_HELP = ("medio = lo dice el propio informativo (presentador, redactor, reportero, voz en off); "
              "fuente = lo dice una persona cuya voz se reproduce (total, declaración, entrevista, manifestante...)")


class Quote(BaseModel):
    quote: str = Field(description="Fragmento LITERAL copiado de la transcripción (5-40 palabras)")
    line: int = Field(description="Índice de la línea donde aparece")
    speaker: str = Field(description="Quién pronuncia el fragmento: nombre identificado por la transcripción o el contexto; si no, rol descriptivo como 'fuente no identificada', 'presentador' o 'reportero'. No atribuir a presentador por defecto")
    voice: Voice = Field(description=VOICE_HELP)
    note: str = Field(description="Por qué este fragmento apoya la valoración")


class ActorMention(BaseModel):
    name: str = Field(description="Nombre canónico completo, p. ej. 'Pedro Sánchez', 'Partido Popular', 'Tribunal Supremo'")
    kind: Literal["persona", "partido", "gobierno", "institucion", "organizacion", "empresa", "pais", "otro"]
    affiliation: str | None = Field(description="Partido u organización a la que pertenece (null si no aplica)")
    bloc: Bloc
    role: Literal["protagonista", "fuente_con_voz", "citado_indirectamente", "mencionado", "objeto_de_critica"]
    speaks_on_air: bool = Field(description="True si se escucha su propia voz (total/declaración/entrevista)")
    voice_lines: list[int] = Field(description="Índices de líneas donde habla con su propia voz")
    mention_lines: list[int] = Field(description="Índices de líneas donde es mencionado por otros")
    tone_rationale: str
    tone: Scale = Field(description="Tono de la pieza hacia este actor: -2 muy negativo .. +2 muy positivo")


LoadedKind = Literal[
    "adjetivo_valorativo",    # «brutal», «vergonzoso», «histórico»
    "metafora_hiperbole",     # «se hunde», «terremoto político», «guerra»
    "etiqueta_politica",      # calificativos de partidos o personas («ultra», «radicales», «golpistas»)
    "verbo_atribucion",       # verbos que juzgan al citar: «admite», «se jacta», «arremete», «confiesa»
    "eufemismo",              # suaviza un hecho: «ajuste» por recorte, «incidente» por agresión
    "otro",
]

OpinionKind = Literal[
    "juicio_de_valor", "ironia_sarcasmo", "pregunta_retorica", "atribucion_de_intenciones",
    "prediccion_especulacion", "llamada_a_la_accion", "apelacion_emocional", "otro",
]


class LoadedTerm(BaseModel):
    quote: str = Field(description="Expresión literal con carga valorativa")
    line: int
    speaker: str = Field(description="Quién la pronuncia: nombre identificado por la transcripción o el contexto; si no, rol descriptivo. No atribuir a presentador por defecto")
    voice: Voice = Field(description=VOICE_HELP + ". Solo cuenta como lenguaje cargado del informativo si es 'medio'")
    neutral_alternative: str | None = Field(description="Formulación neutra equivalente; null si no la hay (entonces no es lenguaje cargado: no la incluyas)")
    explanation: str = Field(description="Una frase: qué valoración introduce la expresión frente a la formulación neutra")
    kind: LoadedKind = Field(description="Tipo de recurso léxico")
    connotation: Literal["positiva", "negativa"]
    target: str = Field(description="Actor o asunto al que se aplica")


class EditorialComment(Quote):
    kind: OpinionKind = Field(description="Tipo de opinión del informativo")


class Dimension(BaseModel):
    # El orden importa: el modelo escribe primero las citas y la justificación, y solo después la puntuación.
    evidence: list[Quote] = Field(description="Citas literales que sostienen la puntuación; vacía si no hay evidencia")
    rationale: str = Field(description="Una frase: qué decisión observable del informativo justifica la puntuación")
    score: Scale | None = Field(description="Puntuación coherente con las citas anteriores: ±1 con una decisión observable "
                                            "del informativo, ±2 con un patrón claro; null si la dimensión no aplica")


class StoryAnalysis(BaseModel):
    # Orden de los campos = orden en que el modelo los escribe: primero lo observable (actores, citas, lenguaje,
    # fuentes, encuadre) y al final las puntuaciones, que deben salir de lo anterior.
    actors: list[ActorMention]
    loaded_language: list[LoadedTerm]
    editorializing_evidence: list[EditorialComment] = Field(
        description="Solo citas con voice='medio'; en note, por qué es opinión y no información")
    editorializing: bool = Field(description="True si presentador/redactor emite opiniones propias (voz 'medio') recogidas "
                                             "en editorializing_evidence; las opiniones de las fuentes NO cuentan")
    source_balance: Literal["no_aplica", "unilateral", "desequilibrado", "equilibrado"] = Field(
        description="Equilibrio de fuentes con voz entre posturas enfrentadas. no_aplica si no hay una controversia real "
                    "(datos oficiales, sucesos, sentencias, anuncios)"
    )
    missing_perspectives: list[str] = Field(description="Posturas que el propio hecho hace necesarias y no reciben voz")
    selection_notes: str = Field(description="Decisiones editoriales observables DENTRO de la pieza (orden y espacio de las "
                                             "fuentes, quién cierra, énfasis). No especules sobre lo que el informativo omite "
                                             "en otras piezas ni sobre la línea editorial de la cadena")
    frame_evidence: list[Quote]
    frame_rationale: str
    primary_frame: Frame
    secondary_frames: list[Frame]
    tone_government: Dimension = Field(description="Tono hacia el Gobierno de España y sus miembros: -2 .. +2")
    tone_opposition: Dimension = Field(description="Tono hacia la oposición estatal (PP, Vox...): -2 .. +2")
    ideological_lean: Dimension = Field(
        description="Orientación implícita de la voz del informativo: -2 adopta claramente marcos de izquierda, +2 de "
                    "derecha, 0 neutral o factual. El tema elegido y las opiniones de las fuentes no cuentan"
    )
    lean_confidence: Literal["baja", "media", "alta"]


class PieceAnalysis(BaseModel):
    piece: int = Field(description="Número de la pieza en esta petición (1, 2, 3…), tal como aparece en su cabecera")
    analysis: StoryAnalysis


class BatchAnalysis(BaseModel):
    """Varias piezas en una sola petición: las de un mismo acontecimiento en distintos informativos o piezas
    consecutivas de un mismo informativo."""
    analyses: list[PieceAnalysis] = Field(description="Un análisis por cada pieza pedida, en el mismo orden")


class EventGroup(BaseModel):
    label: str = Field(description="Descripción neutra del acontecimiento común")
    section: Section
    story_ids: list[int]


class EventMatching(BaseModel):
    events: list[EventGroup]


class Observation(BaseModel):
    lead: str = Field(description="Idea principal en una frase corta (irá en negrita)")
    text: str = Field(description="Desarrollo en 1-3 frases con las cifras y citas del dossier que lo sostienen")


class EditionNotes(BaseModel):
    title: str = Field(description="Titular de la franja: qué la caracteriza en pocas palabras")
    findings: list[Observation] = Field(description="3-5 observaciones sobre cómo cubre cada programa la franja")
    same_story: list[Observation] = Field(description="2-4 noticias comunes contadas de forma distinta; vacío si no hay cruce")
    caveats: list[str] = Field(description="1-3 cautelas sobre los datos de esta franja")


# --- Contexto político de la fecha (lo genera Gemini con la búsqueda de Google) -------------------------

class PoliticalFigure(BaseModel):
    name: str = Field(description="Nombre completo")
    role: str = Field(description="Cargo en esa fecha, p. ej. 'ministra de Hacienda', 'portavoz del PP en el Congreso'")
    party: str | None = Field(description="Partido; null si no tiene")


class RegionalGovernment(BaseModel):
    community: str
    president: str
    parties: list[str] = Field(description="Partidos que forman el gobierno autonómico")


class PoliticalContext(BaseModel):
    reference_date: str = Field(description="Fecha a la que se refiere el contexto (AAAA-MM-DD)")
    national_government: str = Field(description="Quién preside el Gobierno de España y qué partidos lo forman, en una frase")
    government_parties: list[str] = Field(description="Partidos que forman el Gobierno de España")
    parliamentary_partners: list[str] = Field(
        description="Partidos que apoyan habitualmente al Gobierno en el Congreso sin formar parte de él; vacío si no hay")
    opposition_parties: list[str] = Field(description="Partidos de la oposición estatal, con su líder entre paréntesis")
    key_figures: list[PoliticalFigure] = Field(
        description="Hasta 30 personas con cargo relevante en esa fecha (Gobierno, líderes y portavoces de partidos, "
                    "instituciones del Estado)")
    regional_governments: list[RegionalGovernment] = Field(description="Gobierno de cada comunidad autónoma en esa fecha")
    current_affairs: list[str] = Field(
        description="Hasta 10 hechos políticos de actualidad en esa fecha (elecciones convocadas, campañas, investiduras, "
                    "dimisiones, causas judiciales relevantes), en una frase factual y atribuida cada uno")
    classification_notes: list[str] = Field(
        description="Ambigüedades útiles para clasificar actores (partidos que apoyan al Gobierno solo en parte, cambios "
                    "recientes de cargo o de alianzas)")
    unconfirmed: list[str] = Field(description="Datos que no se han podido confirmar para esa fecha; vacío si no hay")


class WikipediaTitles(BaseModel):
    titles: list[str] = Field(
        description="Hasta 12 títulos exactos de artículos de Wikipedia en español que documenten la situación política de "
                    "España en esa fecha (gobierno vigente, elecciones o procesos en curso, partidos y coaliciones, gobiernos "
                    "autonómicos y personas o casos que aparecen en los titulares). Nada sobre medios de comunicación")
