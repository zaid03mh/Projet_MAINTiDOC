"""Contrôle des preuves : détection de documents contradictoires et vérification que chaque référence
soutient bien l'affirmation qu'elle accompagne (evidence_check).

1. find_contradictions : deux documents EN VIGUEUR du même modèle donnent des valeurs différentes pour le
   même paramètre (couple, intervalle, réglage) en rapport avec la question -> l'assistant ne tranche pas.
2. check_claims : contrôle déterministe phrase par phrase (valeurs numériques présentes dans les passages
   cités, recouvrement lexical suffisant).
3. llm_evidence_check : en cas de doute uniquement, un juge LLM (prompts/evidence_check.yaml) confirme ou
   infirme chaque affirmation douteuse, dans la limite du budget d'appels.
"""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, Field

from maintidoc.llm import Budget, BudgetExceeded, load_prompt, structured
from maintidoc.retrieval.encoders import normalize_tokens
from maintidoc.schemas import MaintiDocAnswer
from maintidoc.security.injection import wrap_untrusted

UNIT = r"N\.m|heures|h|bar|°C|A|s|L|mm/s|g"
STATEMENT_RX = re.compile(rf"(?P<subj>[^:]{{4,120}}?)\s*:\s*(?:intervalle\s+)?(?P<val>\d+(?:[,.]\d+)?)\s*(?P<unit>{UNIT})(?![\w/])")
NUM_RX = re.compile(r"(?<![\w.,-])(\d+(?:[,.]\d+)?)(?![\w-])")
NOISE_RX = re.compile(r"\b(?:[A-Z]{2,3}-[A-Z]*-?\d[\w-]*|[EA]-\d{2}|v\d+(?:\.\d+)*|page\s+\d+|p\.\s?\d+|[ÉéEe]tape\s+\d+|Rep[èe]re\s+\d+|version\s+\d+(?:\.\d+)*)\b", re.I)
STOP = {"pour", "dans", "avec", "sans", "selon", "les", "des", "une", "est", "sont", "doit", "faut", "cette", "votre", "vous", "avant",
        "apres", "toutes", "tous", "tout", "plus", "moins", "lors", "entre", "afin", "ainsi", "comme", "dont", "leur", "elle", "il",
        "indique", "indiquent", "document", "documents", "passage", "page", "version", "reponse", "rappel", "d'apres", "selon"}


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", t or "")).strip()


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;!?])\s+|\n+", _norm(text)) if len(s.strip()) > 3]


def _content(text: str) -> set[str]:
    return {t for t in normalize_tokens(text) if len(t) >= 4 and t not in STOP}


def _num(v: str) -> str:
    v = v.replace(",", ".")
    return v.rstrip("0").rstrip(".") if "." in v else v


# --------------------------------------------------------------------------- contradictions
def _subject_label(raw: str) -> str:
    """Isole le sujet de l'énoncé (retire un éventuel titre de section qui le précède dans le même bloc)."""
    seg = re.split(r"(?<=[.;)])\s+", raw.strip())[-1]
    words = seg.split()
    starts = [i for i, w in enumerate(words) if w[:1].isupper() and len(words) - i >= 3]
    return " ".join(words[starts[-1] if starts else 0:]).strip(" .-")


def statements(passage: dict) -> list[dict]:
    out = []
    for m in STATEMENT_RX.finditer(_norm(passage.get("text", ""))):
        label = _subject_label(m.group("subj"))
        subj_toks = [t for t in normalize_tokens(label) if t != "intervalle" and not re.fullmatch(r"(pc|ca)-?\d+", t)]
        if not subj_toks:
            continue
        out.append({"key": (tuple(subj_toks[-3:]), m.group("unit")), "subject": label, "value": _num(m.group("val")),
                    "unit": m.group("unit"), "doc_id": passage["doc_id"], "version": passage.get("version"), "page": int(passage["page"]),
                    "model": passage.get("model"), "status": passage.get("status", "en_vigueur"), "passage": passage})
    return out


def find_contradictions(question: str, passages: list[dict]) -> list[dict]:
    """Paires de documents en vigueur (même modèle) donnant des valeurs différentes pour un paramètre lié à la question."""
    q = _content(question)
    by_key: dict[tuple, list[dict]] = {}
    for p in passages:
        if p.get("status", "en_vigueur") != "en_vigueur" or not p.get("model"):
            continue
        for st in statements(p):
            subj = set(st["key"][0])
            if len(q & subj) >= min(2, len(subj)):
                by_key.setdefault(st["key"] + (st["model"],), []).append(st)
    found = []
    for sts in by_key.values():
        values = {}
        for st in sts:
            values.setdefault(st["value"], st)
        if len(values) > 1 and len({st["doc_id"] for st in values.values()}) > 1:
            found.append({"subject": sts[0]["subject"], "unit": sts[0]["unit"], "sources": list(values.values())})
    return found


def contradiction_answer(found: list[dict], citation_factory) -> MaintiDocAnswer:
    c = found[0]
    detail = " ; ".join(f"{s['doc_id']} (v{s['version']}, p.{s['page']}) indique {s['value']} {s['unit']}" for s in c["sources"])
    return MaintiDocAnswer(
        status="needs_clarification",
        answer=f"Les documents en vigueur se contredisent pour « {c['subject']} » : {detail}. "
               "MAINTiDOC ne tranche pas entre deux sources contradictoires.",
        clarification_question="Quel document fait foi pour cet équipement ? Faites valider la valeur par le responsable maintenance "
                               "(ou le constructeur) avant d'intervenir.",
        citations=[citation_factory(s["passage"], excerpt=next((x for x in _sentences(s["passage"]["text"]) if s["value"] in x.replace(",", ".")), ""))
                   for s in c["sources"]],
        uncertainties=[f"Sources contradictoires : {', '.join(s['doc_id'] for s in c['sources'])}."],
    )


# --------------------------------------------------------------------------- evidence_check
def _cited_text(ans: MaintiDocAnswer, passages: list[dict], figures: list[dict]) -> dict[str, str]:
    src = {}
    for c in ans.citations:
        txt = " ".join(p["text"] for p in passages if p["doc_id"] == c.doc_id and int(p["page"]) == c.page)
        txt += " " + " ".join(f["caption"] for f in figures if f["doc_id"] == c.doc_id and int(f["page"]) == c.page)
        src[f"{c.doc_id} p.{c.page}"] = _norm(txt + " " + (c.excerpt or ""))
    return src


def check_claims(ans: MaintiDocAnswer, passages: list[dict], figures: list[dict]) -> tuple[list[str], dict]:
    """Retourne les phrases dont la preuve est douteuse et un rapport chiffré."""
    src = _cited_text(ans, passages, figures)
    all_txt = " ".join(src.values())
    nums = {_num(n) for n in NUM_RX.findall(NOISE_RX.sub(" ", all_txt))}
    toks = _content(all_txt)
    doubtful, checked = [], 0
    for s in _sentences(ans.answer):
        if s.lower().startswith(("d'après", "rappel", "selon")) and ":" not in s:
            continue
        body = NOISE_RX.sub(" ", s.split(" : ", 1)[-1] if s.lower().startswith("d'après") else s)
        claim_nums = {_num(n) for n in NUM_RX.findall(body)}
        ct = _content(body)
        if not claim_nums and len(ct) < 4:
            continue
        checked += 1
        missing = claim_nums - nums
        overlap = len(ct & toks) / (len(ct) or 1)
        if missing or (len(ct) >= 4 and overlap < 0.4):
            doubtful.append(s)
    unused = [k for k, t in src.items() if len(_content(ans.answer) & _content(t)) < 2]
    return doubtful, {"claims_checked": checked, "claims_doubtful": len(doubtful), "citations_unrelated": unused}


class ClaimVerdict(BaseModel):
    claim: str
    supported: bool = Field(description="true si les passages cités contiennent explicitement cette information")
    reason: str = ""


class EvidenceVerdicts(BaseModel):
    verdicts: list[ClaimVerdict] = Field(default_factory=list)


def llm_evidence_check(llm, claims: list[str], src: dict[str, str], budget: Budget) -> tuple[list[str], str]:
    """Juge LLM : renvoie les affirmations confirmées comme NON étayées."""
    p = load_prompt("evidence_check")
    budget.use_llm()
    sources = "\n".join(wrap_untrusted(k, v) for k, v in src.items())
    res = structured(llm, EvidenceVerdicts).invoke([
        ("system", p.system),
        ("user", p.user.format(claims="\n".join(f"- {c}" for c in claims), sources=sources)),
    ])
    unsupported = [v.claim for v in res.verdicts if not v.supported]
    return unsupported, p.ref


def evidence_check(ans: MaintiDocAnswer, passages: list[dict], figures: list[dict], budget: Budget, llm=None) -> tuple[MaintiDocAnswer, dict]:
    if ans.status != "answered" or not ans.citations:
        return ans, {"applied": False}
    doubtful, report = check_claims(ans, passages, figures)
    report |= {"applied": True, "judge": "deterministe"}
    unsupported = doubtful
    if doubtful and llm is not None and budget.llm_calls < budget.max_llm:
        try:
            unsupported, ref = llm_evidence_check(llm, doubtful, _cited_text(ans, passages, figures), budget)
            report |= {"judge": f"deterministe+llm ({ref})", "claims_unsupported_llm": len(unsupported)}
        except BudgetExceeded:
            pass
        except Exception as exc:  # noqa: BLE001 - le contrôle déterministe reste appliqué
            report["judge_error"] = type(exc).__name__
    for c in unsupported[:3]:
        ans.uncertainties.append(f"Affirmation non étayée par les références citées : « {c[:160]} »")
    for k in report["citations_unrelated"]:
        ans.uncertainties.append(f"La référence {k} ne semble soutenir aucune affirmation de la réponse.")
    if unsupported and report["claims_checked"] and len(unsupported) >= report["claims_checked"]:
        ans.uncertainties.append("Aucune affirmation n'est étayée par les références : vérifier la documentation avant toute intervention.")
    report["claims_unsupported"] = len(unsupported)
    return ans, report
