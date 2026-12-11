"""Interface Streamlit (L1.5 / L2.6) : questions texte, analyse de photo, historique, tickets et approbation.

Usage : uv run streamlit run maintidoc/ui/streamlit_app.py
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API = os.getenv("MAINTIDOC_API_URL", "http://localhost:8000")
STATUS_LABEL = {"answered": "✅ Réponse sourcée", "needs_clarification": "❓ Clarification nécessaire",
                "insufficient_evidence": "⚠️ Preuves insuffisantes", "refused": "⛔ Refusé"}

st.set_page_config(page_title="MAINTiDOC", page_icon="🛠️", layout="wide")


def api(method: str, path: str, **kw):
    headers = {"X-API-Key": st.session_state.get("api_key", "")}
    with httpx.Client(base_url=API, timeout=120) as c:
        r = c.request(method, path, headers=headers, **kw)
    if r.status_code >= 400:
        st.error(f"{r.status_code} : {r.json().get('detail', r.text) if r.headers.get('content-type', '').startswith('application/json') else r.text}")
        return None
    return r.json() if r.headers.get("content-type", "").startswith("application/json") else r.content


def show_result(resp: dict, slot: str) -> None:
    """Affiche une réponse. `slot` distingue les onglets (clés de widgets uniques)."""
    res = resp["result"]
    st.markdown(f"**{STATUS_LABEL.get(res['status'], res['status'])}**")
    st.write(res["answer"])
    if res.get("clarification_question"):
        st.info(res["clarification_question"])
    if res.get("citations"):
        st.markdown("**Références vérifiables**")
        for c in res["citations"]:
            st.markdown(f"- `{c['doc_id']}` v{c.get('version') or '?'} — page {c['page']}{' — ' + c['figure'] if c.get('figure') else ''}")
            if c.get("excerpt"):
                st.caption("« " + c["excerpt"].strip()[:220] + " »")
    if res.get("uncertainties"):
        with st.expander("Incertitudes"):
            for u in res["uncertainties"]:
                st.write("•", u)
    if resp.get("images"):
        st.markdown("**Figures associées**")
        cols = st.columns(4)
        for col, img in zip(cols, resp["images"][:4]):
            data = api("GET", img["url"])
            if data:
                col.image(data, caption=f"{img['doc_id']} p.{img['page']} {img['figure']} — {img['caption']}", width=180)
    d = resp.get("ticket_draft")
    done = st.session_state.get(f"decision-{d['draft_id']}") if d else None
    if d and done:
        if done.startswith("✅"):
            st.success(done)
        else:
            st.info(done)
    elif d and resp.get("awaiting_approval"):
        st.warning("Brouillon de ticket en attente de VOTRE approbation (rien n'est créé sans elle).")
        st.markdown(f"**{d['equipment_id']} — {d['title']}**")
        st.code(d["description"], language=None, wrap_lines=True)
        c1, c2 = st.columns(2)
        if c1.button("Approuver et créer le ticket", key=f"{slot}-ok-{d['draft_id']}", type="primary"):
            r = api("POST", f"/tickets/{d['draft_id']}/approve")
            if r:
                st.session_state[f"decision-{d['draft_id']}"] = "✅ " + r["trace"][-1]
                st.rerun()
        if c2.button("Annuler", key=f"{slot}-no-{d['draft_id']}"):
            if api("POST", f"/tickets/{d['draft_id']}/cancel"):
                st.session_state[f"decision-{d['draft_id']}"] = "Brouillon annulé : aucun ticket créé."
                st.rerun()
    with st.expander("Trace d'exécution et budgets"):
        st.write(resp.get("trace"))
        st.json(resp.get("budgets"))
        st.caption(f"Prompt : {resp.get('prompt_version')} — latence {resp.get('latency_s')} s")


with st.sidebar:
    st.title("🛠️ MAINTiDOC")
    st.caption("Assistant documentaire de maintenance — prototype. Ne pilote aucun équipement et ne remplace pas un technicien habilité.")
    st.text_input("Clé d'API", type="password", key="api_key")
    if st.session_state.get("api_key"):
        me = api("GET", "/me")
        if me:
            st.success(f"{me['display_name']} — {me['role']}")
            st.caption(f"Familles : {', '.join(me['families'])} · niveau max : {me['max_access_level']}")
    equipment = st.text_input("Équipement (optionnel)", placeholder="PC-200-001")

tab_ask, tab_photo, tab_hist, tab_tickets = st.tabs(["Question", "Photo", "Historique", "Tickets"])

with tab_ask:
    q = st.text_area("Question technique", placeholder="Quel est le couple de serrage de l'écrou de roue de la PC-200 ?")
    if st.button("Interroger", type="primary") and q:
        with st.spinner("Recherche dans la documentation autorisée…"):
            st.session_state["res_ask"] = api("POST", "/ask", json={"question": q, "equipment_id": equipment or None})
    if st.session_state.get("res_ask"):
        show_result(st.session_state["res_ask"], "ask")

with tab_photo:
    up = st.file_uploader("Photo de l'équipement / du panneau", type=["jpg", "jpeg", "png"])
    pq = st.text_input("Question sur la photo", value="Que signifie ce défaut et que dois-je faire ?")
    if up:
        st.image(up, width=320)
    if up and st.button("Analyser la photo", type="primary"):
        with st.spinner("Analyse (OCR local, CLIP, VLM)…"):
            st.session_state["res_photo"] = api("POST", "/analyze", files={"file": (up.name, up.getvalue(), up.type)},
                                                data={"question": pq, "equipment_id": equipment or ""})
    if st.session_state.get("res_photo"):
        show_result(st.session_state["res_photo"], "photo")

with tab_hist:
    if st.button("Consulter l'historique (MCP)") and equipment:
        r = api("GET", f"/equipment/{equipment}/history")
        if r:
            st.table(r["interventions"])

with tab_tickets:
    if equipment and st.button("Tickets ouverts (MCP)"):
        r = api("GET", f"/equipment/{equipment}/tickets")
        if r:
            st.table(r["tickets"] or [{"info": "aucun ticket ouvert"}])
    desc = st.text_area("Demande de ticket", placeholder="Alarme E-12 récurrente, prévoir remplacement du roulement")
    if equipment and desc and st.button("Préparer un brouillon"):
        with st.spinner("Préparation du brouillon (documentation + historique MCP)…"):
            st.session_state["res_ticket"] = api("POST", "/tickets/draft", json={"question": desc, "equipment_id": equipment})
    if st.session_state.get("res_ticket"):
        show_result(st.session_state["res_ticket"], "ticket")
    drafts = api("GET", "/tickets/drafts") if st.session_state.get("api_key") else None
    if drafts:
        st.markdown("**Mes brouillons en attente**")
        for d in drafts:
            st.write(f"`{d['draft_id']}` {d['equipment_id']} — {d['title']}")
