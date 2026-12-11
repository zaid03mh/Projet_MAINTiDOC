# MAINTiDOC — Assistant documentaire multimodal et agentique pour la maintenance

**Module :** IA Générative Multi Modale (5 IADADA – EMSI) — **Enseignant :** Pr. Mohamed YOUSSFI
**Projet intégrateur** : 4 étapes incrémentales (RAG textuel → multimodal + fine-tuning → agentique + MCP → bot, sécurité, déploiement).

> MAINTiDOC répond à des questions techniques avec des **références vérifiables** (document, version, page, figure). Il consulte l'historique d'interventions via **MCP** et prépare des tickets qui ne sont **créés qu'après approbation humaine explicite**. Il ne pilote aucun équipement, ne garantit aucun diagnostic et ne remplace pas un technicien habilité.
>
> Le corpus (41 PDF, 2 familles d'équipements, 6 modèles) est **entièrement fictif**. Il est généré par `maintidoc/demo/` pour le projet.

## Démarrage rapide
```bash
uv sync --extra mlops
uv run python scripts/bootstrap_secrets.py        # .env (secrets + clés de démo, hors Git)
uv run python -m maintidoc.demo.corpus            # corpus fictif + photos
uv run python -m maintidoc.ingestion.pipeline     # PyMuPDF + OCR -> BGE-M3/BM25/CLIP -> Qdrant
uv run python -m maintidoc.mcp_server.server      # terminal 1 : MCP  :23001
uv run uvicorn maintidoc.api.main:app --port 8000 # terminal 2 : API  :8000/docs
uv run streamlit run maintidoc/ui/streamlit_app.py # terminal 3 : UI  :8501
```

Le déploiement Docker Compose, le branchement de Qwen2.5-VL-7B et le bot Telegram sont décrits dans [docs/L4.3_guide_installation.md](docs/L4.3_guide_installation.md).

## Livrables
| Étape | Livrable | Où |
|---|---|---|
| **1** RAG textuel | L1.1 Note de cadrage et architecture | [docs/L1.1_note_cadrage_architecture.md](docs/L1.1_note_cadrage_architecture.md) |
| | L1.2 Pipeline d'ingestion | `maintidoc/ingestion/` (PyMuPDF, OCR RapidOCR, chunks + métadonnées) |
| | L1.3 Index Qdrant et métadonnées | `maintidoc/retrieval/store.py`, `maintidoc/storage/db.py` |
| | L1.4 API FastAPI + RAG | `maintidoc/api/main.py`, `maintidoc/rag/service.py` |
| | L1.5 Interface Streamlit | `maintidoc/ui/streamlit_app.py` |
| | L1.6 Tests documentaires et d'accès | [docs/rapports/L1.6_rapport_tests.md](docs/rapports/L1.6_rapport_tests.md), `tests/` |
| **2** Multimodal + fine-tuning | L2.1 Module VLM (`deepseek-flash` ; Qwen2.5-VL-7B auto-hébergeable) | `maintidoc/llm.py` (`vlm_describe`), `rag/service.py` (`analyze_photo`) |
| | L2.2 Pipeline RAG multimodal (CLIP multilingue + RRF) | `retrieval/encoders.py`, `retrieval/store.py`, `rag/service.py` |
| | L2.3 Jeu de données d'adaptation (763 triplets vérifiés, split par document) | `scripts/build_reranker_dataset.py` → `data/datasets/reranker/` |
| | L2.4 Reranker adapté et versionné (MLflow) | `scripts/train_reranker.py` → `models/reranker-maintidoc/VERSION.json` |
| | L2.5 Rapport comparatif nDCG@5 / MRR@10 | [docs/rapports/L2.5_rapport_reranker.md](docs/rapports/L2.5_rapport_reranker.md) |
| | L2.6 Application V2 (texte + photo) | `/analyze`, onglet Photo, sorties Pydantic, `prompts/*.yaml` |
| **3** Agentique + MCP | L3.1 Workflow LangGraph documenté | [docs/L3.1_workflow_langgraph.md](docs/L3.1_workflow_langgraph.md), `maintidoc/agent/graph.py` |
| | L3.2 Serveur MCP | `maintidoc/mcp_server/server.py` |
| | L3.3 Client MCP intégré | `maintidoc/agent/mcp_client.py` |
| | L3.4 Brouillons de tickets | nœud `draft_ticket`, `/tickets/draft` |
| | L3.5 Validation humaine et contrôles d'accès | `interrupt()`, `security/approval.py`, contrôles serveur MCP |
| | L3.6 Démonstration bout en bout | `tests/test_api_workflow.py`, trace dans L3.1 |
| **4** Bot, sécurité, déploiement | L4.1 Bot Telegram | `maintidoc/bot/telegram_bot.py` |
| | L4.2 Backend + gestion des identités | `security/identity.py`, `config/identities.yaml` |
| | L4.3 Docker Compose + guide | `docker-compose.yml`, `docker/Dockerfile`, `monitoring/`, [guide](docs/L4.3_guide_installation.md) |
| | L4.4 Tests automatisés et sécurité | `tests/` (pytest), `eval/scenarios.jsonl` |
| | L4.5 Rapport d'évaluation (~150 scénarios) | [docs/rapports/L4.5_rapport_evaluation.md](docs/rapports/L4.5_rapport_evaluation.md) |
| | L4.6 Documentation utilisateur / technique | [docs/L4.6_documentation_utilisateur_technique.md](docs/L4.6_documentation_utilisateur_technique.md) |
| Exigences V2 | Fiche de limites (livrable 5) | [docs/fiche_limites.md](docs/fiche_limites.md) |
| | Licences et versions figées | [docs/licences_versions.md](docs/licences_versions.md) |
| | Chaîne CI (tests, secrets, dépendances) | `.github/workflows/ci.yml` |
| | Conformité au document V2 | [docs/conformite_V2.md](docs/conformite_V2.md) |
| | L4.7 Soutenance | [docs/L4.7_plan_soutenance.md](docs/L4.7_plan_soutenance.md) |

## Stack
LLM texte DeepSeek `deepseek-chat` (API compatible OpenAI, configurable) · VLM DeepSeek `deepseek-flash` (ou Qwen2.5-VL-7B-Instruct auto-hébergé via vLLM) · LangChain · LangGraph · MCP (FastMCP + langchain-mcp-adapters) · Qdrant (dense BGE-M3 + BM25, RRF) · CLIP multilingue · cross-encoder mMiniLM fine-tuné · PyMuPDF + RapidOCR · PostgreSQL · MinIO · FastAPI · Streamlit · aiogram · MLflow · Docker Compose · Prometheus/Grafana.
