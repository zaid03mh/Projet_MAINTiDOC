# Fiche de limites — MAINTiDOC (livrable 5)

## Usages autorisés
- Rechercher une information dans la documentation de maintenance **autorisée** pour l'utilisateur, avec une référence vérifiable (document, version, page, figure).
- Interpréter une photo de panneau ou de plaque comme **aide à l'identification** : code affiché, modèle, pictogramme.
- Consulter l'historique d'interventions et les tickets ouverts d'un équipement de son périmètre.
- Préparer un **brouillon** de ticket. Sa création n'a lieu qu'après relecture et approbation explicite de l'utilisateur.

## Usages interdits ou hors périmètre
- Piloter, démarrer, arrêter ou paramétrer un équipement. MAINTiDOC n'a aucun accès aux automates.
- Garantir un diagnostic : une ressemblance visuelle ou un code lu sur une photo ne suffit pas.
- Remplacer la consignation (LOTO), les procédures de sécurité ou un technicien habilité.
- Intervenir de façon autonome : aucune action n'est exécutée sans validation humaine.
- Répondre à des demandes sans rapport avec la maintenance (prix, contenus créatifs…).

## Équipements couverts
| Famille | Modèles | Équipements installés (démonstration) |
|---|---|---|
| Pompes centrifuges | PC-100, PC-200, PC-300 | PC-100-001, PC-200-001, PC-200-002, PC-300-001 |
| Compresseurs d'air à vis | CA-50, CA-75, CA-110 | CA-50-001, CA-75-001, CA-110-001 |

Corpus : 41 documents **synthétiques** (manuels, guides de dépannage, plans de maintenance, notices de réglage, schémas éclatés, procédures LOTO, bulletins, fiches scannées, 2 fiches fournisseur volontairement contradictoires). Utilisateurs, interventions et tickets sont **fictifs**. Tout autre modèle (ex. « PX-900 ») reçoit la réponse « preuves insuffisantes ».

## Conditions d'utilisation
- Chaque utilisateur s'authentifie avec une clé personnelle. Ses droits (familles d'équipements, niveau documentaire public / technicien / expert) limitent ce qu'il peut lire et faire.
- **Toujours vérifier la référence citée** avant d'agir, et appliquer la procédure de consignation.
- Une réponse « clarification » ou « preuves insuffisantes » est un résultat normal. L'assistant s'abstient plutôt que d'inventer.
- Limites techniques :
  - 3 appels MCP, 6 appels au modèle et 60 s par demande ;
  - image de 8 Mo au maximum ;
  - 20 requêtes par minute et par utilisateur.

## Risques résiduels connus
| Risque | Mesure en place | Limite |
|---|---|---|
| Réponse erronée malgré une source correcte | Citations vérifiées contre les passages récupérés ; rappel LOTO | La correspondance entre une affirmation et sa citation n'est pas vérifiée phrase par phrase par un second modèle |
| Documents contradictoires | Versions obsolètes exclues ; seule la version en vigueur est indexée | Pas de détection automatique de contradiction entre deux documents en vigueur |
| Injection de prompt | Détection, neutralisation, balises `<donnees>`, refus des actions | Liste de motifs : une formulation inédite peut passer la détection, mais pas l'approbation humaine |
| Fuite vers un fournisseur externe | Seuls les passages **autorisés** de l'utilisateur sont envoyés | Avec DeepSeek (API distante), la question, les passages et les **photos** quittent l'infrastructure. Qwen2.5-VL auto-hébergé est requis pour des données réelles |
| Mauvaise identification visuelle | OCR et VLM croisés ; clarification si le code ou le modèle est absent | Photo floue ou partielle : l'assistant demande une nouvelle photo |

## Données personnelles et conservation
- **Minimisation** : identifiants pseudonymes (`tech.salma`…), aucune donnée nominative réelle. Le journal d'audit ne stocke que des métadonnées : action, utilisateur, autorisé ou non, identifiant d'équipement. Il ne contient ni question, ni réponse, ni texte injecté.
- **Secrets** : uniquement dans `.env` (hors Git). Seules les empreintes SHA-256 des clés sont stockées.
- **Conservation recommandée en exploitation** :
  - journal d'audit : 12 mois ;
  - photos téléversées et points de reprise LangGraph : 30 jours ;
  - brouillons non approuvés : expiration du jeton après 15 min.
- **Chiffrement** : TLS via un reverse-proxy devant l'API et l'UI, et chiffrement du volume PostgreSQL/MinIO côté hébergeur. Ces deux mesures ne sont pas configurées dans le prototype local.
