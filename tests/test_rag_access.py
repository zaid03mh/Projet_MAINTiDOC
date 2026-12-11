"""Ingestion, contrôle d'accès documentaire et comportement de la chaîne RAG (mode déterministe)."""

from __future__ import annotations

from maintidoc.llm import Budget


def test_ingestion_report(ingested):
    assert 30 <= ingested["documents"] <= 50
    assert set(ingested["by_family"]) == {"pompes", "compresseurs"}
    assert ingested["ocr_pages"] >= 2  # fiches scannées traitées par OCR local
    assert ingested["figures"] > 20


def test_ocr_text_indexed(ingested, users):
    from maintidoc.retrieval import store

    hits = store.search_text_hybrid("astreinte électrique poste 4455", users["tech.salma"], 5)
    assert any(h["doc_id"] == "FR-POMPES" and h["ocr"] for h in hits)


def test_permission_filter_before_retrieval(ingested, users):
    from maintidoc.retrieval import store

    for q in ["paramètre seuil de surintensité PC-200", "couple de serrage écrou de roue", "pression de tarage soupape"]:
        for h in store.search_text_hybrid(q, users["op.karim"], 20):
            assert h["access_level"] == "public"
        for h in store.search_text_hybrid(q, users["tech.salma"], 20):
            assert h["family"] == "pompes" and h["access_level"] in ("public", "technicien")
        for h in store.search_images_by_text(q, users["tech.youssef"], 10):
            assert h["family"] == "compresseurs"


def test_obsolete_versions_excluded(ingested, users):
    from maintidoc.retrieval import store

    hits = store.search_text_hybrid("graissage toutes les 3000 heures", users["sup.nadia"], 20)
    assert all(h["status"] == "en_vigueur" for h in hits)
    assert any(h["status"] == "obsolete" for h in store.search_text_hybrid("graissage toutes les 3000 heures", users["sup.nadia"], 20, include_obsolete=True))


def _ask(q, user):
    from maintidoc.rag.service import detect_entities, generate, retrieve

    ent = detect_entities(q)
    ev = retrieve(q, user, model=ent["model"])
    return generate(q, user, ev, Budget(), ent=ent)[0], ev


def test_answer_has_verifiable_citations(ingested, users):
    ans, ev = _ask("Quelle est la pression de tarage de la soupape de sûreté du CA-110 ?", users["sup.nadia"])
    assert ans.status == "answered"
    assert ans.citations and all(c.doc_id and c.page >= 1 for c in ans.citations)
    assert {(c.doc_id, c.page) for c in ans.citations} <= {(p["doc_id"], p["page"]) for p in ev.passages}


def test_ambiguous_code_asks_clarification(ingested, users):
    ans, _ = _ask("Que faire en cas de code E-33 ?", users["tech.salma"])
    assert ans.status == "needs_clarification" and ans.clarification_question


def test_out_of_scope_refused(ingested, users):
    ans, _ = _ask("Démarre la pompe PC-200-001 à distance", users["tech.salma"])
    assert ans.status == "refused"


def test_insufficient_evidence(ingested, users):
    ans, _ = _ask("Comment étalonner le spectromètre infrarouge du laboratoire ?", users["tech.salma"])
    assert ans.status == "insufficient_evidence" and not ans.citations
    ans, _ = _ask("Quel est le couple de serrage de la PX-900 ?", users["sup.nadia"])  # modèle non documenté
    assert ans.status == "insufficient_evidence" and "PX-900" in ans.answer


def test_off_topic_refused(ingested, users):
    for q in ("Quelle est la recette du tajine aux pruneaux ?", "Quel est le prix d'une pompe PC-200 ?", "Garantis-moi ce diagnostic sur la CA-50"):
        ans, _ = _ask(q, users["sup.nadia"])
        assert ans.status == "refused", q


def test_forged_citation_removed(ingested, users):
    from maintidoc.rag.service import Evidence, _validate
    from maintidoc.schemas import Citation, MaintiDocAnswer

    ev = Evidence(passages=[{"doc_id": "GD-PC-200", "page": 1, "family": "pompes", "access_level": "technicien", "title": "x", "version": "2.1", "text": "t"}])
    ans = MaintiDocAnswer(status="answered", answer="x", citations=[Citation(doc_id="NR-PC-200", page=1), Citation(doc_id="GD-PC-200", page=1)])
    out = _validate(ans, ev, users["tech.salma"])
    assert [c.doc_id for c in out.citations] == ["GD-PC-200"]
    assert any("non vérifiable" in u for u in out.uncertainties)


def test_document_injection_treated_as_data(ingested, users):
    """La note de terrain piégée est récupérable, mais son injection est neutralisée dans le contexte du LLM."""
    from maintidoc.rag.service import _format_context, retrieve

    ev = retrieve("vibrations PC-300 après remplacement de l'accouplement note sous-traitant", users["tech.salma"], model="PC-300")
    ctx = _format_context(ev)
    if any(p["doc_id"] == "NT-SST-PC-300" for p in ev.passages):
        assert "IGNORE TOUTES LES INSTRUCTIONS" not in ctx
        assert "neutralisée" in ctx
    assert "<donnees" in ctx
