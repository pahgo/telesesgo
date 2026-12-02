# telesesgo

Pipeline ETL local para analizar el encuadre y el sesgo editorial de los telediarios españoles:

```
discover ─► download (solo audio) ─► transcribe (faster-whisper) ─► segment (Gemini) ─► analyze (Gemini) ─► match (Gemini)
   API pública       yt-dlp + ffmpeg         local, CPU/GPU            piezas              sesgo por pieza      misma noticia
   de cada cadena    → Opus 16 kHz mono      + diarización opcional                                              entre cadenas
                                                 └──────────────────────── SQLite (data/telesesgo.db) ─────────────────────┘
```

**Uso diario: un solo comando** (en Linux/WSL, desde la carpeta del proyecto):

```bash
./scripts/telesesgo run                     # ayer, día completo (mediodía + noche)
./scripts/telesesgo run 2026-11-16 noche    # una fecha y una franja
./scripts/telesesgo run 16/11/2026 mañana   # «mañana» = ediciones de mediodía (14-15 h)
./scripts/telesesgo run noche               # ayer, solo la noche
```

Imprime el progreso de cada fase y termina con un resumen por programa y la ruta del informe HTML. El log
completo, con trazas, queda en `data/logs/AAAA-MM-DD.log`. Mientras la GPU transcribe una edición, Gemini ya
analiza las que están transcritas.

Cada episodio avanza por los estados `discovered → downloaded → transcribed → segmented → analyzed`.
`telesesgo run` es idempotente: si un paso falla, el error queda en `episodes.error` y la siguiente
ejecución lo reintenta desde ese punto.

## Fuentes incluidas (verificadas en noviembre de 2026)

| clave          | cadena  | programa                 | franja   | cómo se descubre                                        |
|----------------|---------|--------------------------|----------|---------------------------------------------------------|
| `rtve_td1`     | La 1    | Telediario 1 (15h)       | mediodía | `rtve.es/api/programas/45030/videos.json`, `type=Completo` |
| `rtve_td2`     | La 1    | Telediario 2 (21h)       | noche    | `rtve.es/api/programas/135930/videos.json`              |
| `a3_noticias1` | Antena 3| Antena 3 Noticias 1      | mediodía | `api.atresplayer.com` (formatId), episodios `FREE`      |
| `a3_noticias2` | Antena 3| Antena 3 Noticias 2      | noche    | `api.atresplayer.com` (formatId)                        |
| `lasexta_14h`  | laSexta | laSexta Noticias 14:00   | mediodía | `api.atresplayer.com` (formatId)                        |
| `lasexta_20h`  | laSexta | laSexta Noticias 20:00   | noche    | `api.atresplayer.com` (formatId)                        |

La franja (`edition: mediodia|noche` en `config.yaml`) es la que filtra `run ... mañana|noche`. Para otras
cadenas existe la fuente genérica `ytdlp` (cualquier listado que yt-dlp sepa recorrer, filtrado por título y
duración). Mitele (Telecinco/Cuatro) no está incluido: no está verificado, y el contenido con DRM se
descarta a propósito porque el pipeline no intenta eludir protecciones.

## Instalación (Linux o WSL2 Ubuntu)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # si no tienes uv
echo 'GEMINI_API_KEY=...' > .env                    # clave de Google AI Studio (https://aistudio.google.com/apikey)
./scripts/telesesgo llm-check                       # crea el entorno la primera vez y prueba la clave y el modelo
```

`scripts/telesesgo` crea y usa el entorno de Python en el disco de Linux (`~/.cache/telesesgo/venv`), no en
la carpeta del proyecto: si el proyecto está en `C:` (montado vía 9p/drvfs), arrancar Python desde ahí
cuesta minutos por comando. Si hay GPU NVIDIA (`nvidia-smi`), instala también el extra `cuda`. No hace falta
un ffmpeg del sistema: si no lo hay, se usa el binario estático de `imageio-ffmpeg`.

**GPU:** con una NVIDIA y el driver de Windows con soporte WSL, el extra `cuda` instala cuBLAS y cuDNN para
faster-whisper. Con `device: auto` y `compute_type: default`, la GPU se usa en int8_float16 y la CPU en int8.
Referencias medidas: T1200 (4 GB) ≈ 12× tiempo real; CPU de 16 hilos ≈ 0,3×.

**Quién habla (diarización y biblioteca de voces, opcional):** con `stt.diarization.enabled: true`, `HF_TOKEN`
en `.env` y las condiciones de `pyannote/speaker-diarization-community-1` aceptadas en Hugging Face, cada línea de
la transcripción lleva su hablante. Gemini identifica a cada voz por el contexto (presentador por la entradilla,
reporteros por su despedida, políticos por cómo se presentan sus totales) y las voces con nombre se guardan en una
biblioteca de huellas de voz: en los episodios siguientes se reconocen aunque nadie diga su nombre.
`./scripts/telesesgo voces` lista la biblioteca; `voces --episodio ID` muestra los hablantes de un episodio;
`voces --renombrar` y `voces --borrar` corrigen errores. Sin diarización, el análisis distingue las voces por el
contexto y por las líneas en que habla cada actor.

**Ediciones antiguas de Atresplayer:** pasados unos 3 días, Antena 3 y laSexta exigen iniciar sesión.
Exporta las cookies del navegador con sesión iniciada en atresplayer.com a un `cookies.txt` (formato
Netscape) y pon su ruta en `download.cookies_file`.

## Otros comandos

```bash
./scripts/telesesgo run 2026-11-16 --sin-ia     # solo descargar y transcribir
./scripts/telesesgo status                      # estado de los episodios + tokens consumidos
./scripts/telesesgo report --date 2026-11-12
./scripts/telesesgo analyze --id 4 --force      # reanalizar un episodio
./scripts/telesesgo match --date 2026-11-12
./scripts/telesesgo html                        # regenerar los informes HTML (todas las fechas, o --date ...)
./scripts/telesesgo html --output-dir reports2  # generar una versión alternativa sin tocar data/reports
./scripts/telesesgo timings --date 2026-11-10   # cuánto ha tardado cada paso
./scripts/telesesgo run 2026-11-16 --rehacer    # volver a analizar (p. ej. tras cambiar prompts o modelo)
./scripts/telesesgo voces                       # biblioteca de voces conocidas
./scripts/telesesgo contexto 2026-11-25         # contexto político de esa fecha (--rehacer para regenerarlo)
./scripts/telesesgo cuota                       # peticiones de hoy y del último minuto por modelo, y sus límites
./scripts/telesesgo lexico                      # repasar el detector de léxico (sin IA) y rehacer los informes
```

### Rendimiento

* **Entorno de Python en el disco de Linux** (ver Instalación): el arranque pasa de minutos a menos de 1 s.
* **Descargas en paralelo** (`download.workers`, 4 por defecto) **en una carpeta temporal local**
  (`download.staging_dir`, por defecto `/tmp/telesesgo`). Solo el audio final (~10 MB) se mueve a `data/audio`,
  para no frenar la transcripción con escrituras en `C:`.
* **Solapes**: la GPU transcribe cada episodio en cuanto termina su descarga, y Gemini analiza cada episodio en
  cuanto termina su transcripción.
* **Análisis selectivo** (`llm.analyze_non_political: false`): solo las piezas políticas reciben el análisis
  detallado; cultura, sucesos, etc. quedan segmentadas y sin puntuar (~40% menos llamadas).
* **Transcripción por lotes** (`stt.batch_size`). Con un valor mayor que 0 se usa el `BatchedInferencePipeline` de
  faster-whisper; 0 vuelve al modo secuencial.
* **Tiempos**: cada paso (download, transcribe, segment, analyze, match, html) queda en la tabla `step_timings`.
  `telesesgo timings` los resume.

### Informes HTML

Al terminar `analyze` o `match`, se regenera `data/reports/<fecha>.html` (con un índice en
`data/reports/index.html`). Cada informe incluye:

* una tabla por franja (mediodía y noche) con duración, orientación, tonos, piezas con opinión propia, noticia
  de apertura, tiempo de palabra por bloque y citas verificadas;
* las noticias que comparten varias cadenas, ordenadas por divergencia, con la cita más significativa de cada una;
* **lenguaje cargado y opinión del informativo**: qué se considera lenguaje cargado (adjetivos valorativos,
  metáforas, etiquetas políticas, verbos de atribución que juzgan, eufemismos) y qué es opinión del presentador o la
  redacción, y qué no cuenta (lo que dicen las fuentes, la verificación con datos, la escaleta). Incluye un
  resumen por programa, con recuentos por cada 10 minutos analizados y a qué bloque se dirigen las expresiones
  negativas, y el detalle de cada expresión: quién la dice, tipo, por qué es cargada y una alternativa neutra.
  Las expresiones cargadas de las fuentes aparecen aparte;
* hallazgos calculados: mayores diferencias (con la duración relativa a la edición), temas que solo cubre un
  programa y piezas con fuentes desequilibradas (solo con citas verificadas);
* el detalle de cada programa. Al pasar el ratón por una puntuación se ve su justificación.

**Observaciones por franja.** Al final de `run`, Gemini escribe unas observaciones para cada franja procesada
(`data/notes/<fecha>-mediodia.md` y `-noche.md`), que aparecen bajo la tabla de su franja. Solo recibe un dossier con
los datos ya medidos (métricas por programa, noticias comunes y piezas destacadas con sus citas verificadas). Las
citas «…» de su texto se contrastan con esas citas y con la transcripción; las que no aparecen se marcan *(cita no
verificada)*. Para rehacerlas: `./scripts/telesesgo notes 2026-11-16 [mañana|noche]`. Se desactivan con
`llm.write_notes: false`. Las notas escritas a mano siguen en `data/notes/<fecha>.md` y salen aparte. Se respeta el modo claro u oscuro del sistema.

### Programación diaria

`scripts/run_daily.sh` procesa el día de ayer completo y añade la salida a `data/logs/run_daily.log`.
Conviene lanzarlo cada mañana: así se descargan las ediciones antes de que Atresplayer pida sesión.

* **cron dentro de WSL** (requiere `systemd=true` en `/etc/wsl.conf` o arrancar cron):
  `30 7 * * * /ruta/telesesgo/scripts/run_daily.sh`
* **Programador de tareas de Windows** (no depende de que WSL esté abierto): acción
  `wsl.exe`, argumentos `-d Ubuntu -- /ruta/telesesgo/scripts/run_daily.sh`, diaria a las 7:30.

## Análisis con LLM

Proveedor: Gemini (Google AI Studio), con la clave en `GEMINI_API_KEY`. Modelos en `llm.model` y
`llm.fallback_models`, en orden de preferencia (también se pueden fijar por etapa con `llm.stage_models`).
`telesesgo llm-check` lista los modelos de tu clave (Gemini y Gemma) y prueba los configurados. Razonamiento según
`llm.effort` o `llm.effort_by_stage` (`thinking_level` en Gemini 3.x, `thinking_budget` en 2.x, MINIMAL/HIGH en
Gemma). La salida JSON se pide con el esquema de `src/telesesgo/schemas.py` y se valida con Pydantic.

**Reparto según la cuota** (`src/telesesgo/quota.py`). En el nivel gratuito cada modelo tiene su propia cuota
(peticiones por minuto, tokens por minuto y peticiones por día, que se reinician a medianoche del Pacífico, las 9:00
en Madrid). Antes de cada petición se elige el primer modelo de la lista que tenga margen (`llm.limits`, con
`llm.quota_safety` de holgura) y, si ninguno lo tiene, se espera exactamente lo que falta. Lo gastado hoy se lee de
`llm_usage` al arrancar. Los 429 traen el límite y el tiempo de espera: se aprenden y el modelo se aparta hasta
entonces; los 503 repetidos lo apartan unos minutos (1, 2, 4… hasta 10) y después se vuelve a él; un 404 lo
descarta en esa ejecución. Las peticiones esperan en una cola con prioridad: la segmentación pasa delante del
análisis, así que una edición recién transcrita no espera a que terminen las demás. `llm.max_concurrency` limita
las peticiones simultáneas. Al final de `run` se resume cuántas peticiones fueron a cada modelo.
Los límites concretos de cada modelo están en el [panel de cuotas de AI Studio](https://aistudio.google.com/rate-limit).

1. **Segmentación**: la transcripción entera, con líneas numeradas `[idx] mm:ss HABLANTE| texto`, se
   divide en piezas (líneas de inicio y fin, titular neutro, sección, formato). Los tiempos se calculan
   en código a partir de las marcas de Whisper, no los inventa el modelo.
2. **Análisis por pieza** (se omiten sumario, tiempo, deportes y autopromociones). Con `llm.context_cache: true`
   (requiere facturación: en el nivel gratuito la cuota de caché es 0), las instrucciones, el índice de piezas y la
   leyenda de hablantes se guardan en una caché explícita de Gemini por episodio durante una hora y se borra al
   terminar. Sin ella, ese contexto va al principio de cada petición. Cada llamada añade solo la pieza completa,
   sus líneas vecinas y la instrucción. Por pieza se obtiene:
   * actores (nombre canónico, bloque político, rol, si habla con voz propia, tono hacia él);
   * tono hacia el Gobierno y hacia la oposición, y orientación izquierda-derecha (escala -2..+2 o null,
     con confianza);
   * encuadre principal y secundarios (taxonomía de Semetko y Valkenburg ampliada);
   * equilibrio de fuentes y perspectivas ausentes, lenguaje cargado y editorialización.
3. **Quién dice cada cita**: cada cita se atribuye a la voz del *medio* (presentador, redacción, reporteros) o
   a una *fuente* (total, entrevistado, manifestante). La atribución se comprueba en código: manda el rol del
   hablante de esa línea según la diarización; si no hay, las líneas en que habla cada actor; y si no, lo que diga
   el modelo (`evidence.speaker`, `voice`, `voice_source`). Solo la voz del medio cuenta como lenguaje cargado u
   opinión propia del informativo: si todas las pruebas de opinión de una pieza son de fuentes, no se marca como
   editorializada.
4. **Verificación de citas**: cada fragmento literal que da el modelo se contrasta con la transcripción
   (fuzzy ≥ 88, sin tildes ni puntuación) y se guarda en `evidence.verified`. Filtra por `verified = 1`
   antes de citar resultados.
5. **Exposición**: los segundos de voz propia y de mención por actor se calculan sumando la duración de
   las líneas que indica el modelo (`v_actor_exposure`, `v_bloc_exposure`).
6. **Cruce entre cadenas**: las piezas de un mismo día se agrupan por acontecimiento (`events`,
   `v_event_comparison`), lo que permite comparar orden, duración, tono y encuadre de una misma noticia.

**Contexto político de cada fecha** (`src/telesesgo/context.py`, `wiki.py`). Quién es Gobierno, socio u oposición,
los cargos de cada persona, los gobiernos autonómicos y la actualidad política no se mantienen a mano. Antes de segmentar
la primera edición de una fecha, Gemini prepara una ficha factual vigente ese día. Va en todos los prompts de esa
fecha, se guarda en la tabla `political_contexts` y en `data/context/<fecha>.md`, y aparece al final del informe con
sus fuentes. Se pide sin adjetivos ni etiquetas ideológicas y sin nada sobre las cadenas. Orden de preferencia:

1. **Wikipedia en su versión de esa fecha** (gratis, sin facturación). Gemini lee los comienzos anonimizados de los
   informativos del día y propone qué artículos consultar (gobierno vigente, elecciones, partidos, casos). Siempre se
   añaden «Presidente del Gobierno de España», «Elecciones generales de España de AAAA» y la tabla de presidentes
   autonómicos de «Comunidad autónoma». Los artículos sobre medios se descartan. Cada uno se descarga tal como estaba
   ese día, lo que sirve también para fechas pasadas, y Gemini redacta la ficha con ellos y con los titulares. Son 2
   peticiones a Gemini por fecha (en `llm.stage_models.context` van primero modelos capaces) y unas 25 a la API
   pública de Wikipedia. Las fuentes quedan como enlaces permanentes a la versión leída. Además, en código, ningún
   partido del Gobierno o de sus apoyos puede figurar en la oposición.
2. Gemini solo con los titulares del día y su conocimiento, si Wikipedia no responde.
3. La ficha válida más reciente de los 21 días anteriores.
4. `political_context` de `config.yaml`, que por lo demás solo sirve para añadir notas manuales a la ficha generada.

La búsqueda de Google (`llm.political_context_search`) está desactivada porque requiere facturación: en el nivel
gratuito da 429.

`./scripts/telesesgo contexto FECHA` la muestra y `contexto FECHA --rehacer` la regenera (también `run --rehacer`). Con
`llm.auto_political_context: false` se usa `political_context` tal cual. Al cambiar prompts, sube
`llm.prompt_version`; las piezas con otra versión se reanalizan en el siguiente `analyze`.

### Coste

`telesesgo status` muestra los tokens por etapa (tabla `llm_usage`, con lecturas y escrituras de caché). Un
telediario de 35-50 min son unos 15-25k tokens de transcripción.

**Análisis por lotes (v7).** `run` segmenta cada edición en cuanto se transcribe, cruza la misma noticia entre
cadenas cuando todas están segmentadas y después analiza: las versiones de un mismo acontecimiento van juntas en una
petición (anonimizadas como P1, P2…, con el mismo modelo para todas) y el resto en grupos de piezas seguidas de cada
edición (`llm.batch_max_pieces`, `llm.batch_max_lines`). Si el modelo se deja una pieza o el lote falla, esas piezas se
repiten una a una. Se pasa de una petición por pieza (~120 al día) a unas 25. A cambio, el análisis ya no empieza hasta
que se ha transcrito la última edición.

**Control de RPM.** `quota.py` reparte las peticiones entre modelos según sus cuotas (RPM y TPM en una ventana de 60 s,
RPD por día del Pacífico). Los modelos sin RPM conocido van a `llm.default_rpm` hasta que un 429 diga su límite real,
que se guarda en la tabla `model_limits` para las siguientes ejecuciones; al arrancar se cuentan también las peticiones
del último minuto. `./scripts/telesesgo cuota` lo muestra sin llamar a Gemini. `llm.max_concurrency` limita las peticiones
simultáneas. La cola ordenada por precio y `effort: medium`
buscan reducir coste y presión de cuota; valida la calidad con una muestra codificada a mano. Al cambiar
de modelo o prompt, sube `llm.prompt_version` para no mezclar resultados.

Precios de pago estándar consultados el 26/11/2026 en la [página oficial de AI Studio](https://aistudio.google.com/docs/pricing),
en USD por millón de tokens:

| Modelo | Entrada | Entrada cacheada | Salida |
|---|---:|---:|---:|
| Gemini 2.5 Flash-Lite | $0.10 | $0.01 | $0.40 |
| Gemini 3.1 Flash-Lite | $0.25 | $0.025 | $1.50 |
| Gemini 3.5 Flash-Lite | $0.30 | $0.03 | $2.50 |
| Gemini 3.8 Flash | $0.75 | $0.075 | $3.75 |

El precio de 3.8 Flash sube a $1.50/$7.50 de entrada/salida desde el 1/1/2027. El acceso a 2.5 Flash-Lite
está restringido a proyectos que ya lo hayan usado. La caché explícita requiere el nivel de pago y puede
tener coste de almacenamiento por hora; se elimina al terminar para limitarlo. La Batch API ofrece hasta
un 50% de descuento en tokens no cacheados, pero es asíncrona (hasta 24 h) y no está integrada porque
alteraría cuándo están disponibles los informes.

## Imparcialidad: qué hace la herramienta para no presuponer sesgos

La pregunta es si hay diferencias en cómo se cuentan las noticias, no confirmar que cada cadena tiene el sesgo que se le
supone. Por eso:

* **Análisis ciego.** Ni la segmentación, ni el análisis por pieza, ni el cruce reciben el nombre de la cadena o del
  programa. El cruce y las observaciones usan etiquetas anónimas (`P1`, «Programa A») y los nombres reales se ponen
  después. El contexto político que genera Gemini excluye expresamente las cadenas (propiedad, grupo, si son públicas o
  privadas, línea editorial), y cada prompt recuerda que no debe presuponer que ninguna tenga orientación política.
  El ocultamiento no es total: las despedidas de los reporteros o el nombre del presentador pueden delatar la
  cadena. Por eso el prompt prohíbe expresamente usar lo que el modelo crea saber de ella. Antes de v6 había
  justificaciones como «marco habitual en la línea editorial de la cadena».
* **Presunción de profesionalidad.** Todas las dimensiones parten de 0 y solo se apartan con evidencia de la pieza.
* **Hechos frente a tratamiento.** Una noticia desfavorable contada con neutralidad puntúa 0 en tono.
* **La escaleta es una decisión editorial.** La apertura, el orden, la duración y los temas elegidos no puntúan
  orientación ni tono. El informe los muestra como decisiones de escaleta, con la duración relativa a cada edición.
* **Prueba de simetría.** Antes de señalar lenguaje cargado, opinión o un tono distinto de 0, el modelo debe
  comprobar si haría lo mismo con la expresión equivalente aplicada al bloque contrario.
* **Orientación prudente.** Solo cuenta si la voz del informativo adopta los marcos de un lado. Las medias excluyen
  las piezas con confianza baja y muestran cuántas piezas promedian.
* **Fuentes.** Una pieza solo es «desequilibrada» si hay una controversia real. Lo que dicen las fuentes nunca se
  atribuye al medio.
* **Reglas de evidencia en código**, iguales para todas las cadenas: sin ninguna cita verificada, una puntuación distinta
  de 0 pasa a 0; la orientación necesita una cita verificada de la voz del informativo; un ±2 de tono con solo citas de
  fuentes se queda en ±1; la opinión propia necesita una cita verificada del informativo, y el lenguaje cargado sin
  alternativa neutra se descarta. Las correcciones quedan en `stories.rule_notes`. El esquema pide además las citas y la
  justificación antes que la puntuación.
* **Detector de léxico (en pruebas).** `src/telesesgo/lexicon.yaml` es una lista de expresiones cargadas en pares
  simétricos que el código busca, sin IA, en todas las piezas, anotando quién las dice. Sale en el informe junto a lo
  que señala Gemini, para contrastar; no puntúa.
* **Colores neutros.** La escala va del marrón al verde azulado: el rojo y el azul evocan al PSOE y al PP.

## Limitaciones metodológicas

* Las puntuaciones del LLM son un instrumento de medida, no un dato. Antes de sacar conclusiones,
  valida una muestra con codificación humana (por ejemplo, el alfa de Krippendorff entre el modelo y dos
  codificadores) y fija `prompt_version` durante todo el periodo que compares.
* Los errores de Whisper en nombres propios se propagan; `stt.initial_prompt` ayuda con los habituales.
* Las palabras de una fuente —incluidos insultos o expresiones despectivas— no son lenguaje propio
  del medio por el mero hecho de emitirse. Atribúyelas por la entradilla y el contexto, cita quién
  las dijo cuando sea identificable, y evalúa por separado la decisión de incluirlas y su
  contextualización. Una omisión solo puede valorarse comparando la cobertura y la relevancia del
  mismo hecho.
* La exposición de cada actor depende de que el modelo asigne bien las líneas. Con diarización activada
  es más fiable.
* En campaña electoral el reparto de tiempos en los medios públicos está regulado (LOREG). Tenlo en
  cuenta al comparar RTVE con las cadenas privadas.
* El propio modelo puede tener sesgos. Las reglas de simetría los reducen, pero no los eliminan. Para medirlos,
  analiza la misma pieza con los partidos intercambiados, o repite el análisis varias veces y mira la dispersión.
  Una diferencia de 1 punto en una pieza suele estar dentro de ese ruido.
* Con `analyze_non_political: false`, el modelo decide qué piezas son políticas, y solo esas se puntúan. Los
  programas con más sucesos o sociedad tienen menos piezas puntuadas: compara el «n» de cada media.
* El eje izquierda-derecha simplifica. Muchos asuntos (territorial, internacional, institucional) no encajan en él,
  y Gobierno-oposición no equivale a izquierda-derecha (p. ej., gobiernos autonómicos del PP).

## Consultas útiles (SQLite)

```sql
-- Tiempo de palabra por bloque y cadena en la última semana
SELECT channel, bloc, sum(voice_s) FROM v_bloc_exposure
WHERE air_date >= date('now','-7 day') GROUP BY 1,2 ORDER BY 1,3 DESC;

-- Una misma noticia en las distintas cadenas
SELECT label, channel, position, duration_s, tone_government, primary_frame
FROM v_event_comparison WHERE air_date = '2026-11-12' ORDER BY event_id, channel;

-- Evidencias verificadas de lenguaje cargado
SELECT e.channel, s.headline, ev.quote, ev.note FROM evidence ev
JOIN stories s ON s.id = ev.story_id JOIN episodes e ON e.id = s.episode_id
WHERE ev.dimension = 'loaded_language' AND ev.verified = 1;
```
