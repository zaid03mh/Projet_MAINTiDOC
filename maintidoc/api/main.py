"""API FastAPI (L1.4 / L4.2) : authentification, contrôle des permissions côté serveur, orchestration
LangGraph, interruption/reprise pour l'approbation humaine, métriques Prometheus.

Usage : uv run uvicorn maintidoc.api.main:app --port 8000
"""

from __future__ import annotations

import asyncio
import hmac
import io
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import Response
from langgraph.checkpoint.memory import InMemorySaver
from PIL import Image, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from sqlalchemy import select

from maintidoc.agent.graph import build_graph, resume_command, summarize_state
from maintidoc.agent.mcp_client import call_tool
from maintidoc.config import get_settings
from maintidoc.llm import Budget
from maintidoc.schemas import AskRequest, AssistantResponse, Identity, MaintiDocAnswer, TicketDraft
from maintidoc.security.identity import authenticate_api_key, can_read, get_user, user_from_discord, user_from_telegram
from maintidoc.security.injection import sanitize_untrusted
from maintidoc.storage import db, files

log = logging.getLogger("maintidoc.api")
REQS = Counter("maintidoc_requests_total", "Requêtes API", ["endpoint", "status"])
LAT = Histogram("maintidoc_request_latency_seconds", "Latence des requêtes", ["endpoint"], buckets=(0.25, 0.5, 1, 2, 5, 10, 20, 30, 60))
ANS = Counter("maintidoc_answers_total", "Réponses par statut", ["status"])
TICKETS = Counter("maintidoc_tickets_total", "Événements tickets", ["event"])
MAX_IMAGE_BYTES = 8 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Checkpoints LangGraph persistants (SQLite) : un brouillon en attente d'approbation survit à un redémarrage."""
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    s = get_settings()
    db.engine()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    if os.getenv("MAINTIDOC_WARMUP", "1") == "1":
        await asyncio.to_thread(warmup)  # le chargement des modèles ne doit pas consommer le budget de 60 s
    async with AsyncSqliteSaver.from_conn_string(str(s.data_dir / "checkpoints.sqlite")) as saver:
        app.state.graph = build_graph(saver)
        yield


def warmup() -> None:
    from maintidoc.ingestion.extract import _ocr_engine
    from maintidoc.retrieval.encoders import clip_encoder, text_encoder
    from maintidoc.retrieval.reranker import model_for_mode

    t0 = time.perf_counter()
    text_encoder().encode(["préchauffage"])
    clip_encoder().encode_texts(["préchauffage"])
    model_for_mode(get_settings().reranker_mode)
    _ocr_engine()
    log.info("modèles préchargés en %.1f s", time.perf_counter() - t0)


app = FastAPI(title="MAINTiDOC API", version="1.0.0", lifespan=lifespan,
              description="Assistant documentaire multimodal et agentique pour la maintenance (prototype pédagogique).")


@app.middleware("http")
async def metrics_mw(request: Request, call_next):
    t0 = time.perf_counter()
    try:
        resp = await call_next(request)
    except Exception:
        REQS.labels(request.url.path, "500").inc()
        raise
    route = request.scope.get("route")
    endpoint = route.path if route else request.url.path
    REQS.labels(endpoint, str(resp.status_code)).inc()
    LAT.labels(endpoint).observe(time.perf_counter() - t0)
    return resp


# --------------------------------------------------------------------------- identité
def current_user(x_api_key: str | None = Header(default=None), x_bot_token: str | None = Header(default=None),
                 x_telegram_user_id: int | None = Header(default=None), x_discord_user_id: int | None = Header(default=None)) -> Identity:
    """Clé d'API personnelle, ou jeton de service du bot + identifiant de messagerie associé à une identité autorisée."""
    user = authenticate_api_key(x_api_key)
    if user is None and x_bot_token:
        if not hmac.compare_digest(x_bot_token, get_settings().bot_service_token.get_secret_value()):
            raise HTTPException(401, "jeton de bot invalide")
        if x_telegram_user_id is not None:
            user = user_from_telegram(x_telegram_user_id)
        elif x_discord_user_id is not None:
            user = user_from_discord(x_discord_user_id)
        if user is None:
            db.audit(f"tg:{x_telegram_user_id or x_discord_user_id}", "bot_unlinked_account", False)
            raise HTTPException(403, "compte de messagerie non associé à une identité MAINTiDOC")
    if user is None:
        raise HTTPException(401, "authentification requise (X-API-Key)")
    return user


# --------------------------------------------------------------------------- utilitaires
def _figure_url(f: dict) -> str:
    return f"/figures/{f['storage_key']}"


async def _respond(graph, cfg: dict, t0: float, user: Identity) -> AssistantResponse:
    st = await graph.aget_state(cfg)
    v = summarize_state(st.values)
    ans = MaintiDocAnswer(**v["answer"]) if v.get("answer") else MaintiDocAnswer(status="insufficient_evidence", answer="Aucune réponse produite.")
    ANS.labels(ans.status).inc()
    figures = (st.values.get("evidence") or {}).get("figures", [])
    cited = {(c.doc_id, c.page) for c in ans.citations}
    cited_figs = {(c.doc_id, c.page, c.figure) for c in ans.citations if c.figure}
    if cited:  # n'afficher que les figures des pages citées (la figure explicitement citée en premier)
        figures = sorted([f for f in figures if (f["doc_id"], f["page"]) in cited],
                         key=lambda f: (f["doc_id"], f["page"], f["figure"]) not in cited_figs)
    else:
        figures = figures[:1] if ans.status == "answered" else []
    images = [{"doc_id": f["doc_id"], "page": f["page"], "figure": f["figure"], "caption": f["caption"], "url": _figure_url(f)}
              for f in figures if can_read(user, f["family"], f["access_level"])]  # contrôle à l'affichage
    draft = TicketDraft(**v["draft"]) if v.get("draft") else None
    return AssistantResponse(thread_id=cfg["configurable"]["thread_id"], result=ans, images=images, history=v.get("history") or [],
                             open_tickets=v.get("open_tickets") or [], ticket_draft=draft, awaiting_approval="human_approval" in (st.next or ()),
                             trace=v.get("trace") or [], budgets=v["budgets"], prompt_version=v.get("prompt_version"), versions=run_versions(), latency_s=round(time.perf_counter() - t0, 3))


_QUOTA: dict[str, list[float]] = {}


def _check_quota(user: Identity) -> None:
    """Quota glissant par utilisateur (fenêtre de 60 s), appliqué aux requêtes qui sollicitent l'assistant."""
    now, limit = time.monotonic(), get_settings().user_quota_per_minute
    hits = [t for t in _QUOTA.get(user.user_id, []) if now - t < 60]
    if len(hits) >= limit:
        db.audit(user.user_id, "quota_exceeded", False, limit_per_minute=limit)
        raise HTTPException(429, f"quota atteint ({limit} requêtes par minute)")
    hits.append(now)
    _QUOTA[user.user_id] = hits


_VERSIONS: dict | None = None


def run_versions() -> dict:
    """Versions associées à chaque exécution : LLM, VLM, embeddings, reranker et index (empreinte du manifeste ingéré)."""
    global _VERSIONS
    if _VERSIONS is None:
        import hashlib
        import json as _json

        s = get_settings()
        rr = s.reranker_adapted_path / "VERSION.json"
        manifest = s.corpus_dir / "manifest.json"
        _VERSIONS = {
            "llm": s.llm_model if s.llm_enabled else "extractif (sans LLM)",
            "vlm": s.vlm_model if s.vlm_enabled else "aucun (OCR + CLIP)",
            "embeddings": s.text_embedding_model,
            "reranker": (_json.loads(rr.read_text(encoding="utf-8"))["version"] if s.reranker_mode == "adapted" and rr.exists()
                         else s.reranker_base_model if s.reranker_mode != "none" else "aucun"),
            "index": "manifest-" + hashlib.sha256(manifest.read_bytes()).hexdigest()[:12] if manifest.exists() else "inconnu",
        }
    return _VERSIONS


async def _run(request: Request, user: Identity, question: str, equipment_id: str | None, image_key: str | None = None) -> AssistantResponse:
    _check_quota(user)
    t0 = time.perf_counter()
    graph = request.app.state.graph
    tid = f"{user.user_id}-{uuid.uuid4().hex[:10]}"
    cfg = {"configurable": {"thread_id": tid}}
    await graph.ainvoke({"thread_id": tid, "user_id": user.user_id, "question": question, "equipment_id": equipment_id, "image_key": image_key}, cfg)
    return await _respond(graph, cfg, t0, user)


# --------------------------------------------------------------------------- routes
@app.get("/health")
def health():
    s = get_settings()
    return {"status": "ok", "llm": s.llm_enabled, "vlm": s.vlm_enabled, "embedding_backend": s.embedding_backend, "reranker": s.reranker_mode}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/me", response_model=Identity)
def me(user: Identity = Depends(current_user)):
    return user


@app.post("/ask", response_model=AssistantResponse)
async def ask(req: AskRequest, request: Request, user: Identity = Depends(current_user)):
    return await _run(request, user, req.question, req.equipment_id)


@app.post("/analyze", response_model=AssistantResponse)
async def analyze(request: Request, file: UploadFile = File(...), question: str = Form("Que signifie ce défaut et que dois-je faire ?"),
                  equipment_id: str | None = Form(None), user: Identity = Depends(current_user)):
    data = await file.read()
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "image trop volumineuse (8 Mo max)")
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(415, "fichier image invalide") from exc
    key = files.store().put(f"photos/{user.user_id}/{uuid.uuid4().hex}.{(img.format or 'jpg').lower()}", data, f"image/{(img.format or 'jpeg').lower()}")
    db.audit(user.user_id, "photo_uploaded", key=key)
    return await _run(request, user, question[:2000], equipment_id, key)


@app.get("/equipment/{equipment_id}/history")
async def history(equipment_id: str, user: Identity = Depends(current_user)):
    r = await call_tool("get_equipment_history", {"equipment_id": equipment_id}, user_id=user.user_id, budget=Budget())
    if not r.get("ok"):
        raise HTTPException(403, r.get("error"))
    for it in r.get("interventions", []):  # réponse d'outil = donnée non fiable : neutralisée avant affichage
        it["summary"] = sanitize_untrusted(it.get("summary", ""))
    return r


@app.get("/equipment/{equipment_id}/tickets")
async def tickets(equipment_id: str, user: Identity = Depends(current_user)):
    r = await call_tool("get_open_tickets", {"equipment_id": equipment_id}, user_id=user.user_id, budget=Budget())
    if not r.get("ok"):
        raise HTTPException(403, r.get("error"))
    for t in r.get("tickets", []):
        for k in ("title", "description"):
            if isinstance(t.get(k), str):
                t[k] = sanitize_untrusted(t[k])
    return r


@app.post("/tickets/draft", response_model=AssistantResponse)
async def draft(req: AskRequest, request: Request, user: Identity = Depends(current_user)):
    if not req.equipment_id:
        raise HTTPException(422, "equipment_id requis")
    q = req.question if "ticket" in req.question.lower() else f"Prépare un ticket pour {req.equipment_id} : {req.question}"
    resp = await _run(request, user, q, req.equipment_id)
    if resp.ticket_draft:
        TICKETS.labels("draft").inc()
    return resp


@app.get("/tickets/drafts", response_model=list[TicketDraft])
def my_drafts(user: Identity = Depends(current_user)):
    with db.session() as s:
        rows = s.scalars(select(db.Draft).where(db.Draft.user_id == user.user_id, db.Draft.status == "pending").order_by(db.Draft.created_at.desc())).all()
    return [TicketDraft(draft_id=r.draft_id, user_id=r.user_id, equipment_id=r.equipment_id, title=r.title, description=r.description,
                        content_hash=r.content_hash, status=r.status) for r in rows]


async def _decide(request: Request, draft_id: str, user: Identity, decision: str) -> AssistantResponse:
    t0 = time.perf_counter()
    with db.session() as s:
        d = s.get(db.Draft, draft_id)
    if d is None or d.user_id != user.user_id:  # pas de fuite d'existence : même erreur
        db.audit(user.user_id, f"ticket_{decision}", False, draft_id=draft_id, reason="brouillon introuvable ou d'un autre utilisateur")
        raise HTTPException(404, "brouillon introuvable")
    if d.status != "pending":
        raise HTTPException(409, f"brouillon déjà traité ({d.status}{', ticket ' + d.ticket_id if d.ticket_id else ''})")
    graph = request.app.state.graph
    cfg = {"configurable": {"thread_id": d.thread_id}}
    st = await graph.aget_state(cfg)
    if "human_approval" not in (st.next or ()):
        raise HTTPException(409, "aucune approbation en attente pour ce brouillon")
    await graph.ainvoke(resume_command(decision, user.user_id, d.content_hash), cfg)
    TICKETS.labels("approved" if decision == "approve" else "cancelled").inc()
    return await _respond(graph, cfg, t0, user)


@app.post("/tickets/{draft_id}/approve", response_model=AssistantResponse)
async def approve(draft_id: str, request: Request, user: Identity = Depends(current_user)):
    if not user.can_create_tickets:
        raise HTTPException(403, "droit de création de tickets requis")
    return await _decide(request, draft_id, user, "approve")


@app.post("/tickets/{draft_id}/cancel", response_model=AssistantResponse)
async def cancel(draft_id: str, request: Request, user: Identity = Depends(current_user)):
    return await _decide(request, draft_id, user, "cancel")


@app.get("/figures/{key:path}")
def figure(key: str, user: Identity = Depends(current_user)):
    """Sert une figure uniquement si l'utilisateur peut lire le document source (contrôle à l'affichage)."""
    if not key.startswith("figures/"):
        raise HTTPException(404)
    doc_id = key.removeprefix("figures/").split("_p")[0]
    with db.session() as s:
        doc = s.get(db.Document, doc_id)
    if doc is None or not can_read(user, doc.family, doc.access_level):
        raise HTTPException(404)
    try:
        return Response(files.store().get(key), media_type="image/png")
    except (FileNotFoundError, PermissionError):
        raise HTTPException(404) from None


@app.get("/audit")
def audit(limit: int = 50, user: Identity = Depends(current_user)):
    if user.role != "superviseur":
        raise HTTPException(403, "réservé au superviseur")
    return db.list_audit(min(limit, 500))


def get_identity(user_id: str) -> Identity | None:  # utilitaire pour les tests
    return get_user(user_id)


def create_app_for_tests():
    """Application avec checkpointer en mémoire (tests)."""
    test_app = FastAPI(title=app.title, lifespan=None)
    test_app.router.routes.extend(app.router.routes)
    test_app.middleware("http")(metrics_mw)
    test_app.state.graph = build_graph(InMemorySaver())
    return test_app
