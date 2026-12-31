"""Search English filings with a question typed in Spanish.

The filings are in English and the search is by keyword, so a Spanish question matches nothing useful, or
worse, matches "de" in "de-risk". This swaps the finance words a visitor is likely to type for the English
ones the filings use and drops the grammar words. It is a word list, not a translator: words it doesn't
know (names, products) pass through unchanged.
"""

from __future__ import annotations

import re
import unicodedata

PHRASES = {
    "cadena de suministro": "supply chain", "cadenas de suministro": "supply chain",
    "propiedad intelectual": "intellectual property", "inteligencia artificial": "artificial intelligence AI",
    "estados unidos": "United States", "centros de datos": "data center", "centro de datos": "data center",
    "recompra de acciones": "repurchase common stock", "vehiculos electricos": "electric vehicles",
    "autos electricos": "electric vehicles", "investigacion y desarrollo": "research and development",
    "directora ejecutiva": "CEO", "director ejecutivo": "CEO", "tipo de cambio": "foreign currency exchange rates",
    "tasas de interes": "interest rates", "medio ambiente": "environmental", "a que se dedica": "business",
}
WORDS = {
    "riesgo": "risk", "riesgos": "risks", "deuda": "debt", "deudas": "debt", "ingreso": "revenue", "ingresos": "revenue",
    "ventas": "sales", "vende": "sells products", "vendio": "revenue", "vendieron": "revenue", "depende": "depend on", "dependen": "depend on", "facturo": "revenue", "facturacion": "revenue", "ganancia": "net income",
    "ganancias": "net income", "perdida": "loss", "perdidas": "losses", "empleados": "employees", "acciones": "stock",
    "accion": "share", "dividendo": "dividend", "dividendos": "dividends", "competencia": "competition",
    "competidores": "competitors", "clientes": "customers", "cliente": "customer", "proveedores": "suppliers",
    "proveedor": "supplier", "crecimiento": "growth", "crecer": "growth", "creciendo": "growth", "nube": "cloud",
    "aranceles": "tariffs", "arancel": "tariff", "demandas": "litigation lawsuits", "demanda": "demand", "juicios": "litigation",
    "impuestos": "taxes", "impuesto": "tax", "regulacion": "regulation", "regulaciones": "regulations", "efectivo": "cash",
    "caja": "cash", "inversion": "investment", "inversiones": "investments", "invierte": "investments", "gastos": "expenses",
    "gasto": "expenses", "costos": "costs", "costo": "cost", "margen": "margin", "margenes": "margins", "bruto": "gross",
    "neto": "net", "neta": "net", "operativo": "operating", "productos": "products", "producto": "product",
    "servicios": "services", "servicio": "service", "mercado": "market", "mercados": "markets", "fabricas": "factories",
    "fabrica": "manufacturing", "fabricacion": "manufacturing", "produccion": "production", "baterias": "batteries",
    "autos": "vehicles", "vehiculos": "vehicles", "energia": "energy generation and storage", "exportacion": "export", "exportaciones": "export",
    "controles": "controls", "ciberseguridad": "cybersecurity", "seguridad": "security", "privacidad": "privacy",
    "adquisiciones": "acquisitions", "estrategia": "strategy", "negocio": "business", "segmentos": "segments",
    "segmento": "segment", "region": "region", "regiones": "regions", "oportunidades": "opportunities", "patentes": "patents",
    "activos": "assets", "pasivos": "liabilities", "inventario": "inventory", "inventarios": "inventories", "chips": "chips",
    "guerra": "war", "inflacion": "inflation", "dolar": "dollar", "presidente": "CEO", "taiwan": "Taiwan",
    "cuanto": "how much", "cuanta": "how much", "cuantos": "how many", "cuantas": "how many", "principales": "principal", "principal": "principal", "suministro": "supply", "software": "software",
}
# Grammar words and question words; the longer ones also give the language away.
GRAMMAR = set(
    "que cual cuales quien quienes cuanto cuanta cuantos cuantas como donde cuando porque por para con sin sobre entre desde hasta "
    "el la los las lo un una unos unas de del al a en y o u e es son fue fueron era esta estan este esto ese hay tiene tienen tuvo "
    "su sus se le les mas menos muy ya si no me mi hace hacen hizo puede empresa empresas compania companias ano anos ultimo ultima "
    "dice enfrenta debo deberia comprar conviene hola".split()
)
AMBIGUOUS = {"a", "e", "o", "u", "y", "me", "no", "se", "si", "la", "de", "el", "en", "al", "del", "los", "las", "les", "un", "era",
             "son", "sin", "con", "principal", "region", "software", "chips", "taiwan", "sus", "le", "lo", "su", "ya", "mi", "por"}


def plain(text: str) -> str:
    """No accents; case kept."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def is_spanish(question: str) -> bool:
    if "¿" in question or "¡" in question:
        return True
    words = set(re.findall(r"[a-z]+", plain(question).lower()))
    return bool(words & ((GRAMMAR | WORDS.keys()) - AMBIGUOUS))


def to_english(question: str) -> str:
    """`question` in search terms the filings use; unchanged when it isn't Spanish."""
    if not is_spanish(question):
        return question
    text = plain(question)
    for phrase, english in PHRASES.items():
        text = re.sub(rf"\b{phrase}\b", english, text, flags=re.I)
    words = re.findall(r"[\w&.$%'-]+", text)
    return " ".join(WORDS.get(w.lower(), w) for w in words if w.lower() in WORDS or w.lower() not in GRAMMAR)
