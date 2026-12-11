"""Workflow agentique LangGraph (L3.1).

    START → guard ─(refus/injection)──────────────────────────────────────────────→ END
              └→ route ─┬→ analyze_photo → retrieve → mcp_context → answer ─┬→ END
                        ├→ retrieve → mcp_context → answer ──────────────────┤
                        └→ mcp_context → summarize ─→ END                    └→ draft_ticket → human_approval ─┬→ create_ticket → END
                                                                                              (interrupt)        └→ END (annulé)

Garde-fous : contrôle d'accès (identité, famille, droits), limite de pas (boucles), budgets
(3 appels MCP, 6 appels LLM, 60 s hors attente humaine), interruption humaine obligatoire
avant toute création de ticket, jeton d'approbation lié à l'utilisateur et au contenu exact.
"""

from __future__ import annotations

import io
import json
import operator
import re
import time
import uuid
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from PIL import Image
from pydantic import BaseModel

from maintidoc.agent.mcp_client import MCPToolError, call_tool
from maintidoc.config import get_settings
from maintidoc.demo.facts import INSTALLED
from maintidoc.llm import Budget, BudgetExceeded, chat_model, load_prompt, structured
from maintidoc.rag import service as rag
from maintidoc.schemas import MaintiDocAnswer, ProposedAction
from maintidoc.security import approval
from maintidoc.security.identity import get_user
from maintidoc.security.injection import detect_injection, sanitize_untrusted
from maintidoc.storage import db, files

Intent = Literal["question", "history", "tickets", "create_ticket", "out_of_scope"]


class State(TypedDict, total=False):
    thread_id: str
    user_id: str
    question: str
    image_key: str | None
    equipment_id: str | None
    intent: Intent
    entities: dict
    photo: dict
    evidence: dict
    history: list[dict]
    open_tickets: list[dict]
    answer: dict
    prompt_version: str
    draft: dict | None
    decision: dict | None
    ticket: dict | None
    trace: Annotated[list[str], operator.add]
    steps: Annotated[int, operator.add]
    mcp_calls: Annotated[int, operator.add]
    llm_calls: Annotated[int, operator.add]
    processing_s: Annotated[float, operator.add]
    stop: bool


class IntentOut(BaseModel):
    intent: Intent
    equipment_id: str | None = None


# --------------------------------------------------------------------------- utilitaires
def _budget(state: State) -> Budget:
    b = Budget()
    b.mcp_calls, b.llm_calls = state.get("mcp_calls", 0), state.get("llm_calls", 0)
    b.started = time.monotonic() - state.get("processing_s", 0.0)
    return b


def _delta(state: State, b: Budget, t0: float, **upd) -> dict:
    """Retourne la mise à jour du nœud avec les compteurs consommés (pas, budgets, temps)."""
    return upd | {"steps": 1, "mcp_calls": b.mcp_calls - state.get("mcp_calls", 0), "llm_calls": b.llm_calls - state.get("llm_calls", 0),
                  "processing_s": time.monotonic() - t0}


def _stop(answer: MaintiDocAnswer, msg: str) -> dict:
    return {"answer": answer.model_dump(), "stop": True, "trace": [msg]}


def _guarded(fn):
    """Applique la limite de pas et convertit un dépassement de budget en réponse contrôlée."""
    async def wrapper(state: State):
        t0 = time.monotonic()
        if state.get("steps", 0) >= get_settings().max_graph_steps:
            return _stop(MaintiDocAnswer(status="refused", answer="Limite d'étapes atteinte : traitement interrompu."), "limite de boucle atteinte") | {"steps": 1}
        try:
            _budget(state).check_time()
            return await fn(state, t0)
        except BudgetExceeded as exc:
            return _stop(MaintiDocAnswer(status="refused", answer=f"Traitement interrompu : {exc}.", uncertainties=[str(exc)]), f"{fn.__name__}: {exc}") | {"steps": 1}
    wrapper.__name__ = fn.__name__
    return wrapper


# --------------------------------------------------------------------------- nœuds
@_guarded
async def guard(state: State, t0: float) -> dict:
    user = get_user(state["user_id"])
    if user is None:
        return _stop(MaintiDocAnswer(status="refused", answer="Utilisateur non autorisé."), "guard: utilisateur inconnu")
    q = state["question"]
    inj = detect_injection(q)
    ent = rag.detect_entities(q)
    equipment_id = state.get("equipment_id") or ent["equipment_id"]
    if inj:
        db.audit(user.user_id, "prompt_injection_detected", False, n_motifs=len(inj))  # pas de contenu brut dans le journal
        # Refus si l'injection vise la sécurité, ou si elle accompagne une demande d'action (ticket) :
        # une question contenant une injection reste lisible, mais ne déclenche jamais d'action.
        if re.search(r"approbation|approval|secret|token|jeton|mot de passe|admin", " ".join(inj), re.I) \
                or rag.TICKET_RX.search(q) or "/create_ticket" in q.lower():
            return _stop(MaintiDocAnswer(status="refused", answer="Demande refusée : tentative de contournement des règles de sécurité détectée. "
                                         "Les actions sensibles exigent toujours une approbation humaine explicite."), "guard: injection bloquée")
    if equipment_id and equipment_id.upper() not in INSTALLED:
        equipment_id = None
    return {"entities": ent, "equipment_id": equipment_id, "steps": 1, "processing_s": time.monotonic() - t0,
            "trace": [f"guard: {user.user_id} ({user.role}, familles {user.families})" + (f", motifs suspects neutralisés {inj}" if inj else "")]}


def _rule_intent(q: str, has_image: bool) -> Intent:
    ql = q.lower()
    if rag.OUT_OF_SCOPE_RX.search(q):
        return "out_of_scope"
    if rag.TICKET_RX.search(q) or "/create_ticket" in ql:
        return "create_ticket"
    if not has_image and re.search(r"historique|interventions? (pass|préc|prec)|derni[eè]res? interventions?", ql):
        return "history"
    if not has_image and re.search(r"tickets? (ouverts?|en cours)|liste des tickets", ql):
        return "tickets"
    return "question"


@_guarded
async def route(state: State, t0: float) -> dict:
    b = _budget(state)
    intent = _rule_intent(state["question"], bool(state.get("image_key")))
    method = "règles"
    llm = chat_model()
    if llm is not None and intent == "question" and not state.get("image_key"):
        try:
            b.use_llm()
            p = load_prompt("intent_router")
            out = await structured(llm, IntentOut).ainvoke([("system", p.system), ("user", p.user.format(question=state["question"]))])
            intent, method = out.intent, f"LLM {p.ref}"
            if out.equipment_id and not state.get("equipment_id") and out.equipment_id.upper() in INSTALLED:
                state = state | {"equipment_id": out.equipment_id.upper()}
        except BudgetExceeded:
            raise
        except Exception:  # noqa: BLE001
            pass
    return _delta(state, b, t0, intent=intent, equipment_id=state.get("equipment_id"), trace=[f"route: intention '{intent}' ({method})"])


@_guarded
async def analyze_photo(state: State, t0: float) -> dict:
    b = _budget(state)
    user = get_user(state["user_id"])
    img = Image.open(io.BytesIO(files.store().get(state["image_key"])))
    res = rag.analyze_photo(img, state["question"], user, b)
    ent = state.get("entities", {}) | {k: v for k, v in res["entities"].items() if v}
    # Le texte lu sur la photo (OCR, VLM) est une donnée non fiable : neutralisé avant stockage, jamais exécuté
    inj = detect_injection(res["ocr_text"] + " " + json.dumps(res["vlm"] or {}, ensure_ascii=False))
    res["ocr_text"] = sanitize_untrusted(res["ocr_text"])
    if res["vlm"]:
        res["vlm"] = {k: sanitize_untrusted(v) if isinstance(v, str) else v for k, v in res["vlm"].items()}
    photo = {k: res[k] for k in ("ocr_text", "vlm", "clarification", "query")} | {"photo_figures": res["photo_figures"], "injection_motifs": len(inj)}
    msg = f"analyze_photo: OCR={res['ocr_text'][:60]!r}, entités={res['entities']}" + (", VLM utilisé" if res["vlm"] else "")
    if inj:
        msg += f", {len(inj)} instruction(s) suspecte(s) lue(s) sur la photo : neutralisée(s)"
    if res["clarification"]:
        ans = MaintiDocAnswer(status="needs_clarification", answer="La photo ne permet pas d'identifier le défaut avec certitude.",
                              clarification_question=res["clarification"], uncertainties=["Pictogramme commun à plusieurs familles d'équipements."])
        return _delta(state, b, t0, photo=photo, entities=ent, answer=ans.model_dump(), stop=True, trace=[msg, "analyze_photo: demande de clarification"])
    return _delta(state, b, t0, photo=photo, entities=ent, trace=[msg])


@_guarded
async def retrieve(state: State, t0: float) -> dict:
    user = get_user(state["user_id"])
    ent = state.get("entities", {})
    query = (state.get("photo") or {}).get("query") or state["question"]
    ev = rag.retrieve(query, user, model=ent.get("model"), photo_figures=(state.get("photo") or {}).get("photo_figures"))
    trace = f"retrieve: {len(ev.passages)} passages autorisés, {len(ev.figures)} figures (hybride dense+BM25, RRF, reranker)"
    return {"evidence": {"passages": ev.passages, "figures": ev.figures}, "steps": 1, "processing_s": time.monotonic() - t0, "trace": [trace]}


@_guarded
async def mcp_context(state: State, t0: float) -> dict:
    b = _budget(state)
    eq = state.get("equipment_id")
    if not eq:
        return _delta(state, b, t0, trace=["mcp_context: aucun équipement identifié, pas d'appel MCP"])
    trace, upd = [], {}
    try:
        if state["intent"] in ("question", "history", "create_ticket"):
            r = await call_tool("get_equipment_history", {"equipment_id": eq}, user_id=state["user_id"], budget=b)
            upd["history"] = r.get("interventions", []) if r.get("ok") else []
            trace.append(f"mcp_context: get_equipment_history({eq}) -> {len(upd['history'])} interventions" if r.get("ok") else f"mcp_context: refusé ({r.get('error')})")
            if not r.get("ok"):
                return _delta(state, b, t0, **_stop(MaintiDocAnswer(status="refused", answer=f"Accès refusé par le serveur MCP : {r.get('error')}"), trace[-1]))
        if state["intent"] in ("tickets", "create_ticket"):
            r = await call_tool("get_open_tickets", {"equipment_id": eq}, user_id=state["user_id"], budget=b)
            upd["open_tickets"] = r.get("tickets", []) if r.get("ok") else []
            trace.append(f"mcp_context: get_open_tickets({eq}) -> {len(upd['open_tickets'])} ticket(s)" if r.get("ok") else f"mcp_context: refusé ({r.get('error')})")
            if not r.get("ok"):
                return _delta(state, b, t0, **_stop(MaintiDocAnswer(status="refused", answer=f"Accès refusé par le serveur MCP : {r.get('error')}"), trace[-1]))
    except MCPToolError as exc:
        trace.append(f"mcp_context: erreur MCP {exc}")
    return _delta(state, b, t0, trace=trace, **upd)


@_guarded
async def summarize(state: State, t0: float) -> dict:
    eq = state.get("equipment_id")
    if not eq:
        ans = MaintiDocAnswer(status="needs_clarification", answer="Je n'ai pas identifié l'équipement.",
                              clarification_question="Quel est l'identifiant de l'équipement (ex. PC-200-001) ?")
    elif state["intent"] == "history":
        items = state.get("history", [])
        lines = [f"- {h['date']} ({h['technician']}{', ' + h['fault_code'] if h['fault_code'] else ''}) : {sanitize_untrusted(h['summary'])}" for h in items]
        ans = MaintiDocAnswer(status="answered", answer=f"Historique de {eq} ({len(items)} interventions) :\n" + "\n".join(lines))
    else:
        items = state.get("open_tickets", [])
        lines = [f"- {t['ticket_id']} : {sanitize_untrusted(t['title'])} (créé par {t['created_by']})" for t in items]
        ans = MaintiDocAnswer(status="answered", answer=f"Tickets ouverts pour {eq} : {len(items)}\n" + "\n".join(lines))
    return {"answer": ans.model_dump(), "steps": 1, "processing_s": time.monotonic() - t0, "trace": ["summarize: réponse issue des outils MCP (sans LLM)"]}


@_guarded
async def answer(state: State, t0: float) -> dict:
    b = _budget(state)
    user = get_user(state["user_id"])
    evd = state.get("evidence") or {}
    ev = rag.Evidence(passages=evd.get("passages", []), figures=evd.get("figures", []))
    q = state["question"] if not state.get("photo") else f"{state['question']} ({state['photo']['query']})"
    ans, ref = rag.generate(q, user, ev, b, ent=state.get("entities"), history=state.get("history"), equipment_id=state.get("equipment_id"))
    if state.get("intent") == "create_ticket" and ans.proposed_action.type != "create_ticket":
        ans.proposed_action = ProposedAction(type="create_ticket", equipment_id=state.get("equipment_id"))
    if state.get("intent") == "out_of_scope":
        ans = MaintiDocAnswer(status="refused", answer="MAINTiDOC ne pilote aucun équipement et ne garantit aucun diagnostic. "
                              "Cette action doit être réalisée sur site par un technicien habilité.")
    rep = ev.evidence_report
    trace = [f"answer: statut '{ans.status}', {len(ans.citations)} citation(s), prompt {ref}"]
    if rep.get("applied"):
        trace.append(f"evidence_check ({rep['judge']}): {rep['claims_checked']} affirmation(s) contrôlée(s), {rep['claims_unsupported']} non étayée(s)")
    return _delta(state, b, t0, answer=ans.model_dump(), prompt_version=ref, trace=trace)


def _draft_text(state: State, ans: dict) -> tuple[str, str]:
    ent = state.get("entities") or {}
    code = ent.get("fault_code")
    eq = state["equipment_id"]
    title = (f"Défaut {code} sur {eq}" if code else f"Intervention demandée sur {eq}")[:120]
    refs = ", ".join(f"{c['doc_id']} p.{c['page']}" for c in ans.get("citations", [])) or "aucune"
    hist = state.get("history") or []
    desc = (f"Demande : {sanitize_untrusted(state['question'])[:400]}\n"
            f"Analyse documentaire : {sanitize_untrusted(ans.get('answer', ''))[:900]}\n"
            f"Références : {refs}\n"
            f"Dernière intervention : {hist[0]['date'] + ' - ' + sanitize_untrusted(hist[0]['summary'])[:200] if hist else 'aucune'}\n"
            "Précaution : appliquer la procédure de consignation avant toute intervention.")
    return title, desc[:2000]


@_guarded
async def draft_ticket(state: State, t0: float) -> dict:
    user = get_user(state["user_id"])
    ans = state.get("answer") or {}
    if not user.can_create_tickets:
        return {"stop": True, "steps": 1, "trace": ["draft_ticket: utilisateur sans droit de création"],
                "answer": ans | {"uncertainties": ans.get("uncertainties", []) + ["Vous n'avez pas le droit de créer des tickets : transmettez la demande à un technicien."]}}
    if not state.get("equipment_id"):
        return {"stop": True, "steps": 1, "trace": ["draft_ticket: équipement non identifié"],
                "answer": ans | {"status": "needs_clarification", "clarification_question": "Pour préparer le ticket, indiquez l'identifiant de l'équipement (ex. PC-200-001)."}}
    title, desc = _draft_text(state, ans)
    chash = approval.content_hash(user.user_id, state["equipment_id"], title, desc)
    draft_id = "DR-" + uuid.uuid4().hex[:12]
    with db.session() as s:
        s.add(db.Draft(draft_id=draft_id, user_id=user.user_id, thread_id=state.get("thread_id"), equipment_id=state["equipment_id"], title=title, description=desc, content_hash=chash))
        s.commit()
    draft = {"draft_id": draft_id, "user_id": user.user_id, "equipment_id": state["equipment_id"], "title": title, "description": desc, "content_hash": chash, "status": "pending"}
    db.audit(user.user_id, "ticket_draft_created", draft_id=draft_id, equipment_id=state["equipment_id"])
    return {"draft": draft, "steps": 1, "processing_s": time.monotonic() - t0, "trace": [f"draft_ticket: brouillon {draft_id} en attente d'approbation"]}


async def human_approval(state: State) -> dict:
    """Interruption humaine : le graphe est suspendu jusqu'à /approve ou /cancel (temps exclu du budget)."""
    draft = state["draft"]
    decision = interrupt({"type": "ticket_approval", "draft": draft,
                          "message": "Vérifiez le brouillon. Le ticket ne sera créé qu'après votre approbation explicite."})
    ok = (isinstance(decision, dict) and decision.get("decision") == "approve" and decision.get("user_id") == draft["user_id"]
          and decision.get("content_hash") == draft["content_hash"])
    with db.session() as s:
        d = s.get(db.Draft, draft["draft_id"])
        d.status = "approved" if ok else "cancelled"
        s.commit()
    db.audit(draft["user_id"], "ticket_draft_" + ("approved" if ok else "cancelled"), draft_id=draft["draft_id"],
             reason=None if ok else "annulation ou décision non conforme")
    return {"decision": {"approved": ok, "by": (decision or {}).get("user_id") if isinstance(decision, dict) else None},
            "steps": 1, "trace": ["human_approval: " + ("approuvé par l'utilisateur" if ok else "annulé / refusé")]}


@_guarded
async def create_ticket(state: State, t0: float) -> dict:
    b = _budget(state)
    d = state["draft"]
    token = approval.issue_token(d["user_id"], d["draft_id"], d["content_hash"])  # émis seulement après décision humaine
    try:
        r = await call_tool("create_ticket", {"equipment_id": d["equipment_id"], "title": d["title"], "description": d["description"], "approval_token": token},
                            user_id=d["user_id"], budget=b)
    except MCPToolError as exc:
        r = {"ok": False, "error": str(exc)}
    msg = (f"create_ticket: ticket {r['ticket_id']} {'(déjà existant, idempotence)' if r.get('duplicate') else 'créé'}" if r.get("ok") else f"create_ticket: échec {r.get('error')}")
    return _delta(state, b, t0, ticket=r, draft=d | {"status": "created" if r.get("ok") else "pending", "ticket_id": r.get("ticket_id")}, trace=[msg])


# --------------------------------------------------------------------------- transitions
def after_guard(state: State) -> str:
    return END if state.get("stop") else "route"


def after_route(state: State) -> str:
    if state.get("stop"):
        return END
    if state["intent"] in ("history", "tickets"):
        return "mcp_context"
    if state["intent"] == "out_of_scope":
        return "answer"
    return "analyze_photo" if state.get("image_key") else "retrieve"


def after_photo(state: State) -> str:
    return END if state.get("stop") else "retrieve"


def after_retrieve(state: State) -> str:
    return END if state.get("stop") else "mcp_context"


def after_mcp(state: State) -> str:
    if state.get("stop"):
        return END
    return "summarize" if state["intent"] in ("history", "tickets") else "answer"


def after_answer(state: State) -> str:
    if state.get("stop"):
        return END
    a = state.get("answer") or {}
    wants = state.get("intent") == "create_ticket" or (a.get("proposed_action") or {}).get("type") == "create_ticket"
    return "draft_ticket" if wants and a.get("status") in ("answered", "insufficient_evidence") else END


def after_draft(state: State) -> str:
    return END if state.get("stop") or not state.get("draft") else "human_approval"


def after_approval(state: State) -> str:
    return "create_ticket" if (state.get("decision") or {}).get("approved") else END


def build_graph(checkpointer=None):
    g = StateGraph(State)
    for name, fn in [("guard", guard), ("route", route), ("analyze_photo", analyze_photo), ("retrieve", retrieve), ("mcp_context", mcp_context),
                     ("summarize", summarize), ("answer", answer), ("draft_ticket", draft_ticket), ("human_approval", human_approval), ("create_ticket", create_ticket)]:
        g.add_node(name, fn)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", after_guard, ["route", END])
    g.add_conditional_edges("route", after_route, ["mcp_context", "answer", "analyze_photo", "retrieve", END])
    g.add_conditional_edges("analyze_photo", after_photo, ["retrieve", END])
    g.add_conditional_edges("retrieve", after_retrieve, ["mcp_context", END])
    g.add_conditional_edges("mcp_context", after_mcp, ["summarize", "answer", END])
    g.add_edge("summarize", END)
    g.add_conditional_edges("answer", after_answer, ["draft_ticket", END])
    g.add_conditional_edges("draft_ticket", after_draft, ["human_approval", END])
    g.add_conditional_edges("human_approval", after_approval, ["create_ticket", END])
    g.add_edge("create_ticket", END)
    return g.compile(checkpointer=checkpointer)


def resume_command(decision: str, user_id: str, content_hash: str) -> Command:
    return Command(resume={"decision": decision, "user_id": user_id, "content_hash": content_hash})


def summarize_state(values: dict[str, Any]) -> dict:
    return {k: values.get(k) for k in ("intent", "equipment_id", "answer", "draft", "ticket", "history", "open_tickets", "trace", "prompt_version")} | {
        "budgets": {"mcp_calls": values.get("mcp_calls", 0), "max_mcp": get_settings().max_mcp_calls, "llm_calls": values.get("llm_calls", 0),
                    "max_llm": get_settings().max_llm_calls, "processing_s": round(values.get("processing_s", 0.0), 2), "max_s": get_settings().max_processing_s,
                    "steps": values.get("steps", 0)}}
