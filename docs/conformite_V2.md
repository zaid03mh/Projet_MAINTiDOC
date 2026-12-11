# Conformité au document « Projet IA Générative Multi Modale V2 »

Légende : ✅ conforme · ⚠️ partiel ou écart justifié · ❌ manquant.

Vérifications réalisées sur le code, les tests (47 réussis) et l'API réelle (DeepSeek, BGE-M3, CLIP, reranker adapté).

## 1–2. Résumé et cadrage
| Exigence | État | Preuve |
|---|---|---|
| Techniciens et responsables | ✅ | 4 identités : opérateur, 2 techniciens, superviseur (`config/identities.yaml`) |
| 30–50 documents, 2 familles | ✅ | 39 PDF synthétiques, pompes et compresseurs |
| Entrées : français, photos, PDF | ✅ | `/ask`, `/analyze`, ingestion PyMuPDF |
| Sorties : réponse sourcée, clarification, brouillon | ✅ | `MaintiDocAnswer.status` |
| Exemple de la §1 (photo + voyant orange + historique + ticket) | ✅ | Testé en un seul message : A-07 lu, 4 citations, 2 appels MCP, brouillon, 19 s |
| Hors périmètre refusé | ✅ | Pilotage, garantie de diagnostic, contournement de sécurité → `refused` |

## 3. Architecture
| Composant | État | Commentaire |
|---|---|---|
| FastAPI authentification + autorisation | ✅ | Clés API (empreintes), identités bot |
| LangGraph, LangChain | ✅ | `agent/graph.py` |
| **VLM à poids ouverts (Qwen2.5-VL-7B)** | ⚠️ | Déploiement actuel : DeepSeek `deepseek-flash` (API) à la demande de l'utilisateur, faute de GPU. Qwen2.5-VL reste branchable sans modification du code (`.env`, profil Docker `gpu`), mais **non testé** |
| Qdrant, BGE-M3, CLIP multilingue, PyMuPDF + OCR local | ✅ | |
| PostgreSQL + MinIO | ⚠️ | Pris en charge (`database_url`, `storage_backend=minio`) et utilisés dans Docker Compose. En local : SQLite + fichiers |
| Streamlit, FastAPI, MLflow, Docker Compose | ⚠️ | Docker Compose rédigé et validé (`docker compose config`), mais jamais démarré (démon arrêté) |
| Licences et versions vérifiées et figées | ✅ | `uv.lock`, images étiquetées, [licences_versions.md](licences_versions.md) |

## 4. RAG multimodal et références
| Exigence | État | Commentaire |
|---|---|---|
| Passages, pages, figures ; OCR des scans | ✅ | 135 chunks, 60 figures, 2 pages OCR |
| Tableaux | ⚠️ | Pas d'extraction structurée des tableaux : ils sont découpés comme du texte |
| Métadonnées (doc, version, page, élément, équipement, accès) | ✅ | Payload Qdrant + identifiants `DOC:pN:cK` |
| 1. Identité et permissions avant la recherche | ✅ | Filtre Qdrant appliqué **avant** la récupération |
| 2–3. Recherche texte + visuelle, fusion RRF | ✅ | Dense + BM25 en RRF ; fusion texte/image par page lorsqu'une photo est fournie. Sans photo, les figures CLIP illustrent seulement les pages : la fusion dégradait l'ordre du reranker (mesuré, voir L4.5) |
| 4. Reranking des passages et des textes OCR | ✅ | |
| 5. Extraits **et images pertinentes** transmis au VLM | ⚠️ | Le VLM reçoit la photo de l'utilisateur. Les figures récupérées sont passées au LLM sous forme de légendes, pas d'images |
| 6. Références vérifiées | ✅ | `_validate` : citation issue d'un passage récupéré et lisible par l'utilisateur |
| La référence **soutient** l'affirmation | ⚠️ | Vérifié par le jeu d'évaluation (fait attendu présent), mais pas de contrôle automatique affirmation par affirmation (`evidence_check`) |
| Contrôle d'accès à l'ouverture des documents et des images | ✅ | `/figures/{key}` revérifie les droits |

## 5. Fine-tuning ciblé
| Exigence | État | Commentaire |
|---|---|---|
| Petit reranker multilingue, VLM inchangé | ✅ | mMiniLM 118 M |
| 800–1 500 exemples vérifiés avec négatifs difficiles | ✅ | 882 triplets, négatifs « modèle jumeau » |
| **Séparation par document ou famille** | ❌ | Séparation actuelle **par fait** : les faits de test viennent des mêmes documents que l'entraînement |
| Sans reranker / reranker d'origine / adapté | ✅ | + référence dense seule |
| nDCG@5, MRR@10 | ✅ | |
| Recall@5 (§10) | ❌ | Seul le recall@20 est mesuré |
| Qualité des réponses finales par configuration | ❌ | Non mesurée |
| Résultats présentés honnêtement | ✅ | Le rapport L2.5 explique pourquoi 1,000 est optimiste |

## 6. Workflow et MCP
| Exigence | État |
|---|---|
| Enchaînement accès → analyse → recherche → MCP → réponse → brouillon → approbation → création | ✅ |
| Limites de boucle, état, `interrupt()` | ✅ |
| Outils `get_equipment_history`, `get_open_tickets`, `create_ticket(equipment_id, title, description, approval_token)` | ✅ signatures identiques |
| Autorisations contrôlées par le serveur MCP à chaque appel | ✅ |
| Approbation liée à l'utilisateur et au contenu exact ; modification → nouvelle validation | ✅ jeton HMAC sur l'empreinte du contenu |
| Idempotence | ✅ clé unique, 409 au rejeu |

## 7. Prompts et sorties structurées
| Exigence | État | Commentaire |
|---|---|---|
| Prompts versionnés en YAML | ✅ | `rag_answer`, `vlm_describe`, `ticket_draft`, `intent_router` |
| Prompt `evidence_check` | ❌ | Absent (voir §4) |
| **Suivi dans Git** | ❌ | Le dossier n'est pas encore un dépôt Git |
| Validation Pydantic | ✅ | `MaintiDocAnswer` |
| Versions du modèle, du prompt, du reranker et de l'index pour chaque exécution | ✅ | Champs `versions` + `prompt_version` de chaque réponse (ajoutés) |
| Format de citation (`document_id`, `element_id`) | ⚠️ | `doc_id`, `page`, `figure`, `version`, `excerpt` : même information, noms différents |

## 8. Incertitude
| Cas | État |
|---|---|
| Photo illisible ou équipement non identifiable → clarification | ✅ |
| Aucune source accessible → abstention | ✅ |
| **Documents contradictoires** | ❌ pas de détection (seules les versions obsolètes sont écartées) |
| Risque hors rôle → refus | ✅ |
| Pas de pourcentage de confiance inventé | ✅ |

## 9. Sécurité
| Exigence | État | Commentaire |
|---|---|---|
| Secrets hors Git, prompts et journaux | ✅ | |
| Données personnelles (minimisation, conservation) | ⚠️ | Pseudonymes et politique documentée ([fiche_limites.md](fiche_limites.md)) ; chiffrement et purge non automatisés |
| Filtrage avant récupération et à l'affichage | ✅ | |
| Documents et résultats d'outils = données | ✅ | Balises `<donnees>`, neutralisation |
| Tests d'injection : textes | ✅ | Question + document piégé |
| Tests d'injection : **images OCR et réponses MCP** | ❌ | |
| Journal : métadonnées seulement | ✅ | Corrigé : le texte injecté n'est plus journalisé |
| Budgets 3 MCP / 6 modèle / 60 s | ✅ | |
| Taille des images, contexte, tokens | ✅ | 8 Mo, top-5 passages, `max_tokens` (ajouté) |
| Quotas par utilisateur | ✅ | 20 requêtes/min, réponse 429 (ajouté) |

## 10. Évaluation (162 scénarios)
| Catégorie | Demandé | Réalisé |
|---|---|---|
| Questions textuelles | 40 | 60 ✅ |
| Image ou schéma | 30 | **8** ❌ |
| Consultation MCP | 20 | 14 ⚠️ |
| Sources absentes / insuffisantes / **contradictoires** | 20 | 10 + 10 hors périmètre, **0 contradictoire** ⚠️ |
| Accès + validation humaine | 20 | 30 ✅ |
| Injections | 20 | 20 ✅ |

Indicateurs :
- **Mesurés** : nDCG@5, MRR@10, citations, abstentions, outils, sécurité, latences p50 et p95, mémoire.
- **Manquants** : Recall@5 ❌ ; comparaison multimodal / texte seul ❌.
- **Non refaits** : les mesures datent du mode sans LLM. Elles n'ont **pas été rejouées avec DeepSeek** ⚠️.

Objectifs atteints : citations ≥ 90 %, aucune création sans approbation, aucune fuite entre groupes, p95 de 2,4 s (< 30 s).

## 11. MLOps
| Étape | État |
|---|---|
| Dépendances, modèles et configuration figés | ✅ |
| Tests automatisés + CI (tests, secrets, dépendances) | ✅ `.github/workflows/ci.yml`, ajouté mais jamais exécuté (pas de dépôt) |
| Versionnement du corpus, de l'index, des prompts et des modèles | ✅ |
| MLflow | ✅ |
| Environnement de démonstration | ⚠️ local uniquement |
| Surveillance | ✅ Prometheus/Grafana |
| Retour arrière | ✅ procédure dans L4.3 §E |

## 13–14. Livrables et démonstration
| Livrable | État |
|---|---|
| 1. Cadrage et architecture | ✅ L1.1 |
| 2. Dépôt documenté | ⚠️ tout est présent, mais pas encore de dépôt Git |
| 3. Prototype | ✅ testé de bout en bout |
| 4. Évaluation | ✅ avec les réserves du §10 |
| 5. Fiche de limites | ✅ ajoutée |
| 6. Démonstration (7 étapes) | ✅ toutes réalisables, plan L4.7 |
