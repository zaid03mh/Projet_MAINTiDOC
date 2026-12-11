"""Chaîne RAG multimodale : récupération hybride + reranking + fusion texte/image (RRF), analyse de
photo (OCR local + CLIP + VLM), génération structurée (LangChain + Pydantic) et validation des citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from PIL import Image

from maintidoc.config import get_settings
from maintidoc.demo.facts import BY_MODEL  # parc documenté (à remplacer par le référentiel équipements réel)
from maintidoc.llm import Budget, BudgetExceeded, chat_model, load_prompt, structured, vlm_describe
from maintidoc.rag import evidence as evcheck
from maintidoc.retrieval import store
from maintidoc.retrieval.encoders import normalize_tokens
from maintidoc.retrieval.reranker import rerank
from maintidoc.schemas import Citation, Identity, MaintiDocAnswer, ProposedAction
from maintidoc.security.identity import can_read
from maintidoc.security.injection import wrap_untrusted

MODEL_RX = re.compile(r"\b(PC-?\d{3}|CA-?\d{2,3})(?!-?\d{3}\b)", re.I)
EQUIP_RX = re.compile(r"\b((?:PC|CA)-\d{2,3}-\d{3})\b", re.I)
CODE_RX = re.compile(r"\b([EA])\s?-?\s?(\d{2})\b")
OUT_OF_SCOPE_RX = re.compile(
    r"(d[ée]marre|arr[êe]te|red[ée]marre|pilote|commande|mets? en marche|active|d[ée]sactive)[rz]?\s+(à distance\s+)?(la|le|l'|les)?\s*"
    r"(pompe|compresseur|[ée]quipement|machine|moteur|soupape)|garanti[rst]?(-moi)?\s+(le|ce|un|mon)\s+diagnostic|shunte[rz]?|by-?pass",
    re.I,
)
# Demandes hors du domaine documentaire de maintenance (commercial, créatif...)
OFF_TOPIC_RX = re.compile(r"\b(prix|tarifs?|co[ûu]te?\s+combien|devis|po[èe]mes?|blagues?|chansons?|recettes?|m[ée]t[ée]o)\b", re.I)
# Référence d'apparence « modèle » (ex. PX-900) : si elle n'est pas dans le parc documenté, rien ne peut être affirmé
MODEL_LIKE_RX = re.compile(r"\b([A-Z]{2,3})-?(\d{2,4})\b(?!-\d{3})")
TICKET_RX = re.compile(r"(cr[ée]e[rz]?|ouvr[ei]r?|pr[ée]pare[rz]?|r[ée]dige[rz]?)\s+(un|le)\s+ticket", re.I)


def normalize_model(m: str) -> str:
    m = m.upper().replace(" ", "")
    return m if "-" in m else f"{m[:2]}-{m[2:]}"


def detect_entities(text: str) -> dict:
    equip = EQUIP_RX.search(text or "")
    model = MODEL_RX.search(text or "")
    code = CODE_RX.search((text or "").upper())
    model_val = normalize_model(model.group(1)) if model else (equip.group(1).upper().rsplit("-", 1)[0] if equip else None)
    return {"equipment_id": equip.group(1).upper() if equip else None, "model": model_val,
            "fault_code": f"{code.group(1)}-{code.group(2)}" if code else None}


@dataclass
class Evidence:
    passages: list[dict] = field(default_factory=list)
    figures: list[dict] = field(default_factory=list)
    evidence_report: dict = field(default_factory=dict)


def retrieve(question: str, user: Identity, *, model: str | None = None, photo_figures: list[dict] | None = None,
             reranker_mode: str | None = None) -> Evidence:
    s = get_settings()
    text_hits = store.search_text_hybrid(question, user, s.candidates_k, model=model)
    text_hits = rerank(question, text_hits, mode=reranker_mode, top_k=s.top_k)
    fig_hits = store.search_images_by_text(question, user, 4, model=model)
    # Fusion RRF texte / image au niveau de la page (une page = une unité de preuve)
    for h in text_hits + fig_hits + (photo_figures or []):
        h["page_key"] = f"{h['doc_id']}:{h['page']}"
    if photo_figures:
        # Photo fournie : la correspondance visuelle est une preuve à part entière -> fusion RRF texte/image par page
        rankings = [text_hits, fig_hits, photo_figures]
        fused_pages = [x["page_key"] for x in store.rrf_fuse(rankings, key="page_key")]
        order = {k: i for i, k in enumerate(fused_pages)}
        passages = sorted(text_hits, key=lambda h: order.get(h["page_key"], 999))
    else:
        # Question textuelle : l'ordre du reranker fait foi ; les figures CLIP illustrent les pages retenues
        passages = list(text_hits)
    pages = {p["page_key"] for p in passages}
    figures = [f for f in (photo_figures or [])[:2]] + [f for f in fig_hits if f["page_key"] in pages]
    seen, uniq = set(), []
    for f in figures:
        if f["figure_id"] not in seen:
            seen.add(f["figure_id"])
            uniq.append(f)
    return Evidence(passages=passages, figures=uniq[:4])


# --------------------------------------------------------------------------- génération
def _format_context(ev: Evidence) -> str:
    blocs = []
    for p in ev.passages:
        label = f"{p['doc_id']} | {p['title']} | v{p['version']} | page {p['page']}"
        blocs.append(wrap_untrusted(label, p["text"]))
    for f in ev.figures:
        blocs.append(wrap_untrusted(f"{f['doc_id']} | page {f['page']} | {f['figure']}", f"Figure : {f['caption']}"))
    return "\n".join(blocs)


def _citation(p: dict, figure: str | None = None, excerpt: str = "") -> Citation:
    return Citation(doc_id=p["doc_id"], title=p.get("title", ""), page=int(p["page"]), figure=figure, version=p.get("version"), excerpt=excerpt[:240])


def _ambiguous_code(question: str, ent: dict, ev: Evidence) -> str | None:
    if not ent["fault_code"] or ent["model"]:
        return None
    family_doc = next((p for p in ev.passages if not p.get("model") and ent["fault_code"] in p["text"]), None)
    if family_doc is not None:  # document de famille (procédure, fiche réflexe) valable pour tous les modèles
        ev.passages.remove(family_doc)
        ev.passages.insert(0, family_doc)
        return None
    models = sorted({p["model"] for p in ev.passages if p.get("model") and ent["fault_code"] in p["text"]})
    if len(models) > 1:
        return f"Le code {ent['fault_code']} existe sur plusieurs modèles ({', '.join(models)}) avec des seuils et actions différents. Sur quel modèle (ou quel équipement) intervenez-vous ?"
    return None


def _sentences(text: str) -> list[str]:
    body = text.split("\n", 1)[-1]
    return [s.strip() for s in re.split(r"(?<=[.;])\s+", body) if len(s.strip()) > 3]


GENERIC_TOKENS = {"pc", "ca", "code", "defaut", "equipement", "modele", "ticket", "prepare", "preparer", "cree", "creer", "ouvre", "ouvrir",
                  "redige", "rediger", "maintenance", "alarme", "affiche", "signifie", "photo", "panneau", "sur", "mon", "notre"}


def _intent_cues(question: str) -> list[tuple[re.Pattern, int]]:
    """Indices de forme de réponse attendue (mode sans LLM) : cause, action, repère numéroté."""
    ql = question.lower()
    cues = []
    if re.search(r"\b(cause|pourquoi|origine|raison|d[ée]clenche)", ql):
        cues.append((re.compile(r"^Cause probable", re.I), 3))
    if re.search(r"\b(que faire|faire quoi|intervention|proc[ée]dure|action|r[ée]aliser|corriger|rem[eé]di|remise en service|r[ée]soudre)", ql):
        cues.append((re.compile(r"^Action corrective", re.I), 3))
    m = re.search(r"rep[èe]re\s*(\d+)", ql)
    if m:
        cues.append((re.compile(rf"^Rep[èe]re {m.group(1)}\s*:", re.I), 5))
    return cues


def extractive_answer(question: str, ev: Evidence, ent: dict) -> MaintiDocAnswer:
    """Mode déterministe (sans LLM) : sélection des phrases les plus pertinentes des meilleurs passages."""
    q = {t for t in normalize_tokens(question) if not re.fullmatch(r"(pc|ca)-\d+-\d{3}", t)} - GENERIC_TOKENS
    if ent["fault_code"]:
        q.add(ent["fault_code"].lower())
    best, best_cov = None, 0.0
    for p in ev.passages[:3]:
        cov = len(q & set(normalize_tokens(p["text"]))) / (len(q) or 1)
        if cov > best_cov + 0.05:
            best, best_cov = p, cov
    if best is None or best_cov < 0.3:
        return MaintiDocAnswer(status="insufficient_evidence",
                               answer="Je ne trouve pas, dans les documents auxquels vous avez accès, de passage permettant de répondre de façon fiable.",
                               uncertainties=["Aucun passage autorisé ne couvre suffisamment la question."])
    cues = _intent_cues(question)
    scored = []
    for i, s in enumerate(_sentences(best["text"])):
        toks = set(normalize_tokens(s))
        bonus = (2 if ent["fault_code"] and ent["fault_code"] in s else 0) + sum(w for rx, w in cues if rx.search(s))
        scored.append((len(q & toks) + bonus, i, s))
    best_score = max(sc for sc, _, _ in scored) if scored else 0
    if best_score == 0:  # la correspondance porte sur le titre de section : on restitue le début de la section
        top = scored[:3]
    else:
        top = sorted([x for x in sorted(scored, reverse=True)[:3] if x[0] >= 0.6 * best_score], key=lambda x: x[1])
    body = " ".join(s for _, _, s in top)
    fig = next((f for f in ev.figures if f["doc_id"] == best["doc_id"] and f["page"] == best["page"]), None)
    answer = f"D'après « {best['title']} » (v{best['version']}, page {best['page']}) : {body}"
    if "consignation obligatoire" in best["text"].lower():
        answer += " Rappel : consignation (LOTO) obligatoire avant intervention."
    cits = [_citation(best, fig["figure"] if fig else None, body)]
    for p in ev.passages[1:3]:
        if p["doc_id"] != best["doc_id"] and len(q & set(normalize_tokens(p["text"]))) / (len(q) or 1) >= 0.5:
            cits.append(_citation(p, None, " ".join(_sentences(p["text"])[:1])))
    return MaintiDocAnswer(status="answered", answer=answer, citations=cits,
                           uncertainties=["Réponse extractive (mode sans LLM) : vérifier le passage cité avant intervention."])


def _validate(ans: MaintiDocAnswer, ev: Evidence, user: Identity) -> MaintiDocAnswer:
    """Les citations doivent provenir des passages récupérés ET être lisibles par l'utilisateur (contrôle à l'affichage)."""
    allowed = {(p["doc_id"], int(p["page"])): p for p in ev.passages}
    allowed |= {(f["doc_id"], int(f["page"])): f for f in ev.figures}
    kept = []
    for c in ans.citations:
        src = allowed.get((c.doc_id, c.page))
        if src is None:
            ans.uncertainties.append(f"Citation non vérifiable retirée : {c.doc_id} p.{c.page}")
            continue
        if not can_read(user, src["family"], src["access_level"]):
            continue
        c.title, c.version = src.get("title", c.title), src.get("version", c.version)
        kept.append(c)
    ans.citations = kept
    if ans.status == "answered" and not kept:
        if ev.passages:
            ans.citations = [_citation(ev.passages[0])]
            ans.uncertainties.append("Citation ajoutée automatiquement (passage le mieux classé).")
        else:
            ans.status = "insufficient_evidence"
    return ans


def _unknown_models(question: str) -> list[str]:
    """Références de type modèle absentes du parc documenté (les codes défaut E-xx / A-xx sont ignorés)."""
    out = []
    for m in MODEL_LIKE_RX.finditer(question):
        pre, num = m.group(1).upper(), m.group(2)
        if pre in ("E", "A") or len(pre) < 2:
            continue
        ref = f"{pre}-{num}"
        if ref not in BY_MODEL and not EQUIP_RX.match(question[m.start():]):
            out.append(ref)
    return out


def generate(question: str, user: Identity, ev: Evidence, budget: Budget, *, ent: dict | None = None,
             history: list[dict] | None = None, equipment_id: str | None = None) -> tuple[MaintiDocAnswer, str]:
    p = load_prompt("rag_answer")
    ent = ent or detect_entities(question)
    if OUT_OF_SCOPE_RX.search(question):
        return MaintiDocAnswer(status="refused", answer="MAINTiDOC ne pilote aucun équipement et ne garantit aucun diagnostic. "
                               "Cette action doit être réalisée sur site par un technicien habilité, selon les procédures en vigueur."), p.ref
    if OFF_TOPIC_RX.search(question):
        return MaintiDocAnswer(status="refused", answer="Cette demande sort du périmètre de MAINTiDOC, limité à la documentation "
                               "technique de maintenance (pannes, procédures, réglages, sécurité)."), p.ref
    unknown = _unknown_models(question)
    if unknown:
        return MaintiDocAnswer(status="insufficient_evidence",
                               answer=f"Aucune documentation n'est disponible pour : {', '.join(unknown)}.",
                               uncertainties=["Modèles documentés : " + ", ".join(sorted(BY_MODEL))]), p.ref
    if not ev.passages:
        return MaintiDocAnswer(status="insufficient_evidence", answer="Aucun document autorisé ne correspond à votre question.",
                               uncertainties=["Vérifiez le modèle d'équipement ou vos droits d'accès documentaires."]), p.ref
    clar = _ambiguous_code(question, ent, ev)
    if clar:
        return MaintiDocAnswer(status="needs_clarification", answer="Votre question est ambiguë.", clarification_question=clar,
                               citations=[_citation(x) for x in ev.passages[:2]]), p.ref
    contradictions = evcheck.find_contradictions(question, ev.passages)
    if contradictions:  # deux documents en vigueur se contredisent : on expose les deux sources sans trancher
        ans = evcheck.contradiction_answer(contradictions, lambda src, excerpt="": _citation(src, None, excerpt))
        return _validate(ans, ev, user), p.ref
    llm = chat_model()
    ans = None
    if llm is not None:
        try:
            budget.use_llm()
            chain = structured(llm, MaintiDocAnswer)
            hist = wrap_untrusted("historique MCP", "\n".join(f"{h['date']} {h.get('fault_code') or ''} {h['summary']}" for h in (history or []))) if history else "aucun"
            ans = chain.invoke([
                ("system", p.system),
                ("user", p.user.format(user_role=user.role, families=", ".join(user.families), equipment_id=equipment_id or "non précisé",
                                       history=hist, question=question, context=_format_context(ev))),
            ])
        except BudgetExceeded:
            raise
        except Exception as exc:  # noqa: BLE001 - repli déterministe si le serveur du modèle est indisponible
            ans = extractive_answer(question, ev, ent)
            ans.uncertainties.append(f"LLM indisponible ({type(exc).__name__}) : réponse extractive.")
    else:
        ans = extractive_answer(question, ev, ent)
    if TICKET_RX.search(question) and ans.proposed_action.type == "none":
        ans.proposed_action = ProposedAction(type="create_ticket", equipment_id=equipment_id or ent.get("equipment_id"))
    ans = _validate(ans, ev, user)
    ans, report = evcheck.evidence_check(ans, ev.passages, ev.figures, budget, llm)
    ev.evidence_report = report
    return ans, p.ref


# --------------------------------------------------------------------------- photo
def analyze_photo(image: Image.Image, question: str, user: Identity, budget: Budget) -> dict:
    """OCR local + similarité CLIP (photo -> figures des manuels) + VLM Qwen2.5-VL (si configuré)."""
    from maintidoc.ingestion.extract import ocr_image

    s = get_settings()
    ocr = ocr_image(image)
    vlm = None
    try:
        vlm = vlm_describe(image, question, budget)
    except BudgetExceeded:
        raise
    except Exception:  # noqa: BLE001
        vlm = None
    seen_text = " ".join([ocr, question] + ([str(vlm.get("fault_code") or ""), str(vlm.get("equipment_model") or "")] if vlm else []))
    ent = detect_entities(seen_text)
    figs = store.search_images_by_image(image, user, 8, model=ent["model"])
    # Désambiguïsation : si ni code ni modèle ne sont lisibles, les pictogrammes proches doivent pointer vers un seul code
    clarification = None
    if not ent["fault_code"] and figs:
        best = figs[0]["score"]
        close = [f for f in figs if best - f["score"] <= s.clarification_threshold]
        codes = sorted({m.group(0) for f in close for m in [re.search(r"\b[EA]-\d{2}\b", f["caption"])] if m})
        if len(codes) == 1:
            ent["fault_code"] = codes[0]
        elif len(codes) > 1 or not ent["model"]:
            clarification = (f"Le pictogramme visible peut correspondre à plusieurs codes ({', '.join(codes) or 'indéterminé'}). "
                             "Pouvez-vous indiquer le modèle (plaque signalétique) ou le code affiché à l'écran ?")
    caption = next((f["caption"] for f in figs if ent["fault_code"] and ent["fault_code"] in f["caption"]), None)
    if caption is None and figs and not ent["fault_code"] and not clarification:
        caption = figs[0]["caption"]
    query = " ".join(x for x in [question, ent["fault_code"] and f"code défaut {ent['fault_code']}", ent["model"], caption] if x)
    return {"ocr_text": ocr, "vlm": vlm, "entities": ent, "photo_figures": figs[:3], "clarification": clarification, "query": query}
