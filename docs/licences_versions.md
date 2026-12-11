# Licences et versions figées

Toutes les dépendances Python sont figées dans `uv.lock`, et les images Docker dans `docker-compose.yml` par étiquette de version. Les licences ci-dessous sont à **revérifier sur la fiche officielle** avant tout usage commercial.

## Modèles
| Rôle | Modèle | Licence | Remarque |
|---|---|---|---|
| VLM (cible, poids ouverts) | Qwen/Qwen2.5-VL-7B-Instruct | Apache-2.0 | Recommandé par le cahier des charges ; servi par vLLM (profil `gpu`) |
| LLM texte (déploiement actuel) | DeepSeek `deepseek-chat` (API) | Conditions d'utilisation DeepSeek | Service distant, non auto-hébergé |
| VLM (déploiement actuel) | DeepSeek `deepseek-flash` (API) | Conditions d'utilisation DeepSeek | Seul modèle DeepSeek du compte qui exploite réellement les images (test de contrôle) |
| Embeddings texte | BAAI/bge-m3 | MIT | 1024 dimensions |
| Recherche visuelle | sentence-transformers clip-ViT-B-32 + clip-ViT-B-32-multilingual-v1 | MIT / Apache-2.0 | Texte en français → image |
| Reranker de base | cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | Apache-2.0 | |
| Reranker adapté | models/reranker-maintidoc `1.0.0+bf8847dd9124` | Hérite du modèle de base | `VERSION.json` : hash du jeu de données + run MLflow |
| OCR | RapidOCR (ONNX) | Apache-2.0 | Local, sans service externe |

## Bibliothèques principales (extrait de `uv.lock`)
| Paquet | Version | Licence |
|---|---|---|
| langchain / langchain-openai | 1.6.0 / 1.8.8 | MIT |
| langgraph | 1.3.2 | MIT |
| mcp (SDK Python) | 1.30.0 | MIT |
| qdrant-client | 1.20.1 | Apache-2.0 |
| sentence-transformers | 6.3.0 | Apache-2.0 |
| torch (CPU sous Linux) | 2.15.0 | BSD-3-Clause |
| **pymupdf** | 2.2 | **AGPL-3.0** (ou licence commerciale Artifex) |
| rapidocr-onnxruntime | 1.4.4 | Apache-2.0 |
| fastapi | 0.167.0 | MIT |
| streamlit | 1.68.0 | Apache-2.0 |
| mlflow-skinny | 3.18.1 | Apache-2.0 |
| sqlalchemy | 2.1.10 | MIT |
| minio (client) | 7.2.20 | Apache-2.0 |
| aiogram | 3.34.0 | MIT |

## Services (Docker Compose)
| Service | Image | Licence |
|---|---|---|
| Qdrant | qdrant/qdrant:v1.15.4 | Apache-2.0 |
| PostgreSQL | postgres:16-alpine | PostgreSQL License |
| **MinIO** | minio/minio:RELEASE.2025-04-22T22-12-26Z | **AGPL-3.0** |
| vLLM | vllm/vllm-openai:v0.10.1 | Apache-2.0 |
| MLflow | ghcr.io/mlflow/mlflow:v3.1.1 | Apache-2.0 |
| Prometheus / Grafana | v3.5.0 / 12.1.0 | Apache-2.0 / AGPL-3.0 |

**Points d'attention :**
- **PyMuPDF**, **MinIO** et **Grafana** sont sous **AGPL-3.0**. C'est sans conséquence pour un usage interne ou académique. Une distribution du logiciel, ou son exposition comme service à des tiers, impose de publier le code ou d'acheter une licence commerciale.
- Alternatives possibles : `pypdf` / `pdfplumber` pour l'extraction, un stockage objet compatible S3 sous licence permissive.
