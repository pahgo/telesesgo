"""Artículos de Wikipedia en español tal como estaban en una fecha (API de MediaWiki, gratuita).

Sirve para el contexto político de cada fecha (context.py) sin búsqueda de Google: la versión del artículo vigente
ese día permite analizar también fechas pasadas sin arrastrar lo que pasó después.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser

log = logging.getLogger(__name__)

API = "https://{lang}.wikipedia.org/w/api.php"
# Identificador genérico: no se envían datos del usuario ni del proyecto.
UA = "telesesgo/0.1 (analisis de informativos; uso no comercial)"
# Secciones útiles para saber quién es quién; del resto solo se toma la entradilla.
SECTION_KEYWORDS = ("composición", "miembros", "integrantes", "ministros", "consejo de ministros", "candidatura",
                    "formaciones", "gobierno", "resultados", "remodelación", "investidura", "presidente", "dirección",
                    "liderazgo", "coalición", "pacto", "acuerdo", "historia reciente", "actualidad")
MAX_CHARS_PER_PAGE = 7000
MAX_SECTIONS = 4
PAUSE_S = 1.0  # entre peticiones: la API pública limita a los clientes que van deprisa (429)
# En la búsqueda de respaldo solo se acepta un artículo que no añada palabras al título pedido (evita, p. ej., que
# «Correos» acabe en «Correos de Chile»).
_FILLER = {"de", "del", "la", "el", "los", "las", "y", "en", "a", "españa", "español", "española", "espanya"}


@dataclass
class Page:
    title: str
    revid: int
    timestamp: str
    text: str
    lang: str = "es"

    @property
    def url(self) -> str:
        return f"https://{self.lang}.wikipedia.org/w/index.php?oldid={self.revid}"


def _get(lang: str, **params) -> dict:
    params.setdefault("format", "json")
    params.setdefault("formatversion", "2")
    url = API.format(lang=lang) + "?" + urllib.parse.urlencode(params)
    delay = 5.0
    for attempt in range(5):
        time.sleep(PAUSE_S)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
            wait = float(exc.headers.get("Retry-After") or delay) if exc.headers else delay
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if attempt == 4:
                raise
            wait = delay
        log.debug("Wikipedia: reintento en %.0f s", wait)
        time.sleep(min(wait, 60))
        delay *= 2
    raise RuntimeError("inalcanzable")


def _words(title: str) -> set[str]:
    return {w for w in re.findall(r"\w+", title.lower())}


class _Text(HTMLParser):
    """HTML de MediaWiki a texto: sin referencias, notas ni estilos; las tablas, en filas «a | b | c»."""
    SKIP = {"style", "script", "sup", "math"}
    SKIP_CLASSES = ("reference", "mw-editsection", "noprint", "navbox", "metadata", "mw-references", "reflist")

    def __init__(self):
        super().__init__()
        self.out: list[str] = []
        self._skip = 0
        self._stack: list[bool] = []

    def handle_starttag(self, tag, attrs):
        cls = dict(attrs).get("class") or ""
        skip = tag in self.SKIP or any(c in cls for c in self.SKIP_CLASSES)
        self._stack.append(skip)
        if skip:
            self._skip += 1
        elif tag in ("td", "th") and not self._skip:
            self.out.append(" | ")

    def handle_endtag(self, tag):
        if self._stack:
            if self._stack.pop():
                self._skip -= 1
        if not self._skip and tag in ("p", "tr", "li", "h2", "h3", "h4", "div", "table", "dd"):
            self.out.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag == "br" and not self._skip:
            self.out.append("; ")

    def handle_data(self, data):
        if not self._skip:
            self.out.append(data)

    def text(self) -> str:
        t = "".join(self.out)
        t = re.sub(r"[ \t\u200b]+", " ", t)
        t = re.sub(r"\n[\s|;]*(?=\n)", "", t)          # líneas vacías o solo con separadores
        t = re.sub(r"(?m)^[ \t]*\|[ \t]*", "", t)          # separador al principio de línea
        t = re.sub(r"\|\s*\n(?!\s*\|)", ": ", t)          # «Etiqueta |\nvalor» → «Etiqueta: valor»
        t = re.sub(r"(?m)^([^|\n]{1,60}?) \| (?=[^|\n]+$)", r"\1: ", t)  # «Etiqueta | valor» en una línea
        t = re.sub(r"(;\s*)+", "; ", t)
        t = re.sub(r"\n{2,}", "\n", t)
        return t.strip(" \n|;")


def html_to_text(html: str) -> str:
    p = _Text()
    p.feed(html)
    return p.text()


def revision_at(title: str, date: str, lang: str = "es") -> tuple[str, int, str] | None:
    """(título resuelto, revid, fecha de la revisión) del artículo vigente al final de `date`; None si no existía."""
    d = _get(lang, action="query", prop="revisions", titles=title, rvlimit=1, rvdir="older",
             rvstart=f"{date}T23:59:59Z", rvprop="ids|timestamp", redirects=1)
    pages = d.get("query", {}).get("pages") or []
    if not pages or pages[0].get("missing") or not pages[0].get("revisions"):
        return None
    rev = pages[0]["revisions"][0]
    return pages[0]["title"], rev["revid"], rev["timestamp"]


def search(query: str, lang: str = "es", limit: int = 3) -> list[str]:
    """Artículos que encajan con `query` sin añadirle palabras (sin contar «de», «España»…)."""
    d = _get(lang, action="query", list="search", srsearch=query, srlimit=limit, srnamespace=0)
    want = _words(query)
    return [x["title"] for x in d.get("query", {}).get("search", [])
            if not (_words(x["title"]) - want - _FILLER)]


_HEADING = re.compile(r"<h([2-3])\b[^>]*>(.*?)</h\1>", re.S)


def _sections(html: str) -> tuple[str, list[tuple[str, str]]]:
    """(entradilla, [(título, html)]) a partir del HTML completo del artículo."""
    marks = list(_HEADING.finditer(html))
    lead = html[: marks[0].start()] if marks else html
    out = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(html)
        out.append((html_to_text(m.group(2)), html[m.end():end]))
    return lead, out


def page_at(title: str, date: str, lang: str = "es", max_chars: int = MAX_CHARS_PER_PAGE,
            only_sections: tuple[str, ...] | None = None) -> Page | None:
    """Entradilla y secciones relevantes del artículo en su versión de esa fecha (dos peticiones).

    Si el título no existe, se busca uno equivalente. Con `only_sections`, solo las secciones cuyo título contenga
    alguno de esos textos (sin entradilla)."""
    rev = revision_at(title, date, lang)
    if rev is None:
        found = search(title, lang)
        rev = revision_at(found[0], date, lang) if found else None
    if rev is None:
        return None
    resolved, revid, ts = rev
    html = _get(lang, action="parse", oldid=revid, prop="text", disableeditsection=1,
                disablelimitreport=1).get("parse", {}).get("text") or ""
    lead, sections = _sections(html)
    keys = tuple(k.lower() for k in (only_sections or SECTION_KEYWORDS))
    wanted = [(n, h) for n, h in sections if any(k in n.lower() for k in keys)][:MAX_SECTIONS]
    parts = [] if only_sections else [html_to_text(lead)]
    parts += [f"## {n}\n{html_to_text(h)}" for n, h in wanted]
    text = "\n".join(p for p in parts if p.strip())[:max_chars]
    return Page(resolved, revid, ts, text, lang) if text.strip() else None
