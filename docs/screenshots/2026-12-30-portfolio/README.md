# Captures portfolio — CFO FinOps (run 2026-12-30)

Captures Playwright réalisées le 2026-12-29 au soir (EST) / 2026-12-30 UTC, sans trace réseau, sans HAR et sans journal sensible.

## Environnements

- **Captures 01 à 13** : application locale Windows existante, `http://127.0.0.1:8001` (PID 26028), **pas le pod Kubernetes**. Les données affichées sont les CSV locaux simulés du parcours (`SIMULATION`, `local CSV preview`). Aucun appel AWS/Athena, Power BI ou LLM/Groq n'a été déclenché.
- **Capture 14** : stack d'observabilité locale temporaire sous Docker Desktop : Prometheus `v2.55.1` avec la configuration du dépôt (`deploy/observability/prometheus.yml`), Grafana `11.4.0` avec le provisioning et le dashboard du dépôt (`finops-overview`), et un conteneur local temporaire `finops-api:local` exposé uniquement sur le réseau Docker dédié. Prometheus a scrapé `/metrics` toutes les 15 s ; 45 requêtes HTTP GET locales réelles ont été émises pendant environ 45 s. Aucun appel `/v1/ask` ni LLM/Groq/AWS/Power BI n'a été fait.

## Tableau des captures

| Fichier | Vue | Environnement | Données / nature | Limite |
|---|---|---|---|---|
| `01-welcome-guided.png` | Accueil, étape 1 « Welcome » en mode guidé | App locale Windows `127.0.0.1:8001` | Interface réelle ; nom d'affichage de démonstration `Finance Reviewer` ; validation locale | Aucun audio d'accueil lu ; nom non authentifié |
| `02-period-days.png` | Étape 2 « Period » → onglet Days (bloc A, semaine 2, 3 jours ouvrés) | App locale Windows | Interface + validation serveur locale (`Valid selection`) | Sélection seule, aucune analyse appliquée |
| `03-period-weeks.png` | Étape 2 → onglet Weeks (bloc A, semaines 3–4) | App locale Windows | Interface + validation serveur locale | Sélection seule |
| `04-period-months.png` | Étape 2 → onglet Months (bloc mensuel A) | App locale Windows | Interface + validation serveur locale ; rappel jour férié | Sélection seule |
| `05-preview-apply.png` | Étape 3 « Local preview & apply », semaines 3–4 | App locale Windows | Totaux calculés depuis les CSV locaux simulés ; aucun appel Athena/Power BI | Aperçu simulé, pas une exécution réelle |
| `06-dashboard-overview.png` | Étape 4 « Dashboard & simulation », page complète | App locale Windows | Dashboard financier simulé : KPI, simulation, sync, coûts, 3 graphiques, narration | PNG pleine page (2880×5493 px après échelle) |
| `07-dashboard-top.png` | Étape 4, haut de page (KPI + contrôles simulés + début module sync) | App locale Windows | KPI simulés : coût réel 17 324,00 USD, budget 16 031,00 USD, écart 1 292,89 USD | Vue viewport ; bas du module sync hors écran |
| `08-dashboard-charts.png` | Étape 4, panneau « Dashboard charts » dans la page | App locale Windows | Les 3 graphiques chargés : Top Cost Variance by Product, Top Cost by Service, Cost Vs Budget Trend ; CSV locaux | Simulation locale, pas un rapport Power BI |
| `09-charts-panel.png` | Zoom sur le panneau « Dashboard charts » | App locale Windows | Les 3 graphiques complets, valeurs visibles | Capture d'élément (1770×1263 px après échelle) |
| `10-narration-cfo.png` | Narration CFO générée, segment 1 « Vue d'ensemble » et début du texte complet | App locale Windows | Narration produite par le générateur local existant à partir du CSV simulé ; libellé `TEXT + LOCAL PIPER` | Aucun appel LLM/Groq ; lecture audio non validée |
| `11-narration-fulltext.png` | Narration CFO, texte intégral et note de simulation | App locale Windows | Générateur local existant ; segments 1 à 5 visibles dans la puce de navigation | Pas de validation d'audio Piper |
| `12-sync-athena-powerbi.png` | Module « Live Athena & Power BI synchronization » | App locale Windows | État réel affiché : `No live synchronization started.` ; aucune cible ni identifiant affiché | Aucun clic sur Preview/Execute/Check ; configuration cloud non vérifiée |
| `13-voice-conversation.png` | Étape 5 « Ask CFO » / conversation vocale | App locale Windows | Interface seulement : `Microphone off`, aucune question envoyée, aucune transcription ; statut hôte affiché (`Piper EN ready`, `Piper FR missing`) | Pas de validation micro/STT/TTS ; aucun enregistrement audio |
| `14-grafana-dashboard.png` | Dashboard Grafana provisionné `finops-overview`, plage « Last 5 minutes », mode kiosque | Prometheus + Grafana locaux temporaires (voir ci-dessus) | Métriques réellement collectées : débit HTTP par route, p95 HTTP, concurrence/saturation/capacité du harness, coût LLM à 0 USD/s (série initialisée à zéro) ; 5 panneaux sans trafic affichent réellement `No data` | Aucun trafic Ask/LLM/validation gates/V3 généré volontairement ; aucune courbe fabriquée ; services temporaires supprimés après capture |

## Vérification visuelle et confidentialité

- Les 14 PNG ont été ouverts et contrôlés visuellement : les 3 graphiques du dashboard financier sont rendus et lisibles, sans écran de chargement ni erreur visible ; les vues longues sont fournies en page complète ou en complément ciblé.
- Largeur de viewport 1920 px, hauteur portée à 1200 px pour éviter les coupures, `deviceScaleFactor: 1.5` → 2880×1800 px pour les vues standard ; exceptions indiquées dans le tableau (06, 09, 14).
- Aucun DOM n'a été modifié pour fabriquer une métrique, un succès ou une exécution ; seules des interactions d'interface réelles ont été utilisées, plus le paramétrage d'affichage normal de Grafana (`from=now-5m`, `to=now`, `kiosk`).
- Aucun secret, identifiant cloud, URL de cible, jeton ou donnée personnelle réelle n'apparaît dans les captures ; seul le nom de démonstration `Finance Reviewer` est affiché.
- Un message console 404 non bloquant (ressource navigateur, type favicon) a été observé sur l'application locale ; aucune erreur HTTP n'a été relevée sur les appels API suivis.
- Aucun fichier HAR, trace ou journal réseau n'est enregistré dans ce dossier. Grafana était en accès anonyme local, lié à `127.0.0.1:3300` ; les conteneurs et le réseau de capture ont été supprimés après la capture.
- Les captures 01 à 13 ne sont **pas** des preuves du déploiement Kubernetes ; la validation Kubernetes a été menée séparément (namespace/release de test supprimés après contrôle).


### 15 - V4 synthetic operational load

![Real Grafana capture](15-grafana-v4-synthetic-load.png)

Actual API/harness metrics scraped by Prometheus under a synthetic worker workload. See [measured evidence](15-grafana-v4-synthetic-load.json). No live inference, AWS, Power BI or real billing was measured. Screenshot 14 remains historical.
