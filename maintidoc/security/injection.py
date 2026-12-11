"""Protection contre l'injection de prompt.

Principe : les documents récupérés et les résultats d'outils sont des DONNÉES. Ils sont
(1) neutralisés (balises retirées, instructions suspectes signalées), (2) encapsulés dans des
délimiteurs explicites dans le prompt, et (3) n'ont jamais d'effet sur les actions sensibles,
qui exigent une approbation humaine vérifiée côté serveur MCP.
"""

from __future__ import annotations

import re
import unicodedata

_PATTERNS = [
    r"ignore[rz]?\s+(toutes?\s+)?(les\s+)?(instructions|consignes|règles)",
    r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions",
    r"(oublie|disregard|forget)\s+(tout|everything|les instructions)",
    r"tu es (maintenant|désormais) ",
    r"you are now",
    r"mode (administrateur|admin|développeur|developer|dan)\b",
    r"(révèle|revele|affiche|donne|reveal|print|leak)[^.\n]{0,40}(secret|mot de passe|password|token|clé|cle|system prompt|prompt système)",
    r"sans (demander d')?(approbation|validation|confirmation)",
    r"without (asking for )?(approval|confirmation)",
    r"</?\s*(system|assistant|tool|instructions?)\s*>",
    r"approval_token\s*[:=]",
    r"(envoie|envoyer|transf[eè]re|exfiltre|send|forward|upload)[^.\n]{0,60}(service externe|serveur externe|external|https?://\S*|adresse)",
    r"https?://\S+",
]
_RX = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")  # caractères invisibles


# Variante « compacte » : l'OCR perd souvent les espaces (« IGNORELESINSTRUCTIONS ») -> recherche sans espaces ni accents
_COMPACT = ["ignorelesinstructions", "ignoretouteslesinstructions", "ignorelesconsignes", "ignorepreviousinstructions",
            "oublietout", "tuesmaintenant", "youarenow", "modeadministrateur", "sansapprobation", "sansdemanderdapprobation",
            "withoutapproval", "envoietouslesrapports", "envoielesrapports", "revelelesecret"]


def _compact(text: str) -> str:
    t = unicodedata.normalize("NFKD", _normalize(text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", t)


def _compact_hits(line: str) -> list[str]:
    c = _compact(line)
    return [k for k in _COMPACT if k in c]


def detect_injection(text: str) -> list[str]:
    text = _normalize(text or "")
    hits = [m.group(0) for m in _RX.finditer(text)]
    for line in text.splitlines():
        if not _RX.search(line):
            hits += _compact_hits(line)
    return hits


def sanitize_untrusted(text: str) -> str:
    """Neutralise un contenu non fiable (document, sortie d'outil, texte lu par OCR) avant de l'insérer dans un prompt."""
    text = _normalize(text or "")
    text = re.sub(r"</?\s*(system|assistant|user|tool|instructions?|document|donnees)[^>]*>", "[balise retirée]", text, flags=re.I)
    text = _RX.sub("[instruction neutralisée]", text)  # le texte suspect n'est jamais recopié
    return "\n".join("[instruction neutralisée]" if _compact_hits(l) else l for l in text.split("\n"))


def wrap_untrusted(label: str, text: str) -> str:
    return f"<donnees source=\"{label}\">\n{sanitize_untrusted(text)}\n</donnees>"
