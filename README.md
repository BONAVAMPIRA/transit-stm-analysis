# Analyse exploratoire du réseau STM — Montréal

Exploration quantitative des données GTFS de la Société de transport de Montréal (STM).
Six angles d'analyse — cartographie, statistiques inférentielles, détection d'anomalies,
modélisation prédictive et intégration IA — à partir d'un jour de semaine type sur le réseau.

---

## Résultats clés

- **8 962 arrêts** physiques, **229 lignes** (225 bus + 4 métro), **~75 000 voyages** un jour de semaine
- Test statistique Mann-Whitney U (centre vs périphérie) : **p = 3.80e-04** mais effet pratiquement négligeable (rank-biserial r = -0.051) — la heatmap montrait une densité d'arrêts plus élevée au centre, pas une fréquence par arrêt plus élevée
- **449 arrêts atypiques** détectés par Isolation Forest ; 66 confirmés par les deux méthodes (Z-score + IF)
- Modèle GradientBoosting : **R² = 0.57** (log scale), MAE = 86 passages/j — feature dominante : nombre de lignes desservant l'arrêt (importance 0.51)

## Ce que ce notebook démontre

| Compétence | Section |
|---|---|
| Manipulation de données (pandas, 8M+ lignes) | §2 — Chargement GTFS |
| Cartographie interactive (Folium, 4 cartes) | §3 — Cartographie |
| Tests d'hypothèses + power analysis | §4 — Analyse statistique |
| Détection d'anomalies (Z-score + Isolation Forest) | §5 — Anomalies |
| Modélisation prédictive (GBR + cross-validation) | §6 — Modèle prédictif |
| Intégration API Claude | §7 — Insights IA |

## Visualisations

![Analyse statistique — équité de desserte](outputs/analyse_statistique.png)

![Modèle prédictif — feature importance](outputs/modele_predictif.png)

Les cartes interactives (Folium HTML) sont générées localement à l'exécution du notebook :
- `carte_arrets.html` — 8 962 arrêts, bus et métro, avec tooltips fréquence
- `carte_densite.html` — heatmap de densité de service pondérée par passages quotidiens
- `carte_top10_lignes.html` — tracés des 10 lignes les plus fréquentes
- `carte_anomalies.html` — arrêts anomaux (rouge) vs normaux (gris)

## Stack

```
Python 3.10+
pandas, numpy           manipulation de données
scipy, statsmodels      tests statistiques, power analysis
scikit-learn            IsolationForest, GradientBoostingRegressor, cross-validation
folium                  cartes interactives
geopandas, shapely      géospatial
matplotlib, seaborn     visualisations statiques
requests                téléchargement GTFS automatique
anthropic               API Claude (section 7)
```

## Données

Les données GTFS STM sont téléchargées automatiquement à la première exécution
depuis `https://www.stm.info/sites/default/files/gtfs/gtfs_stm.zip`.
Elles sont stockées localement dans `data/gtfs_stm/` (dossier gitignored).

## Exécution

```bash
pip install -r requirements.txt
jupyter notebook notebooks/analyse_stm_montreal.ipynb
```

**Section IA (§7)** : nécessite la variable d'environnement `ANTHROPIC_API_KEY`.
Sans cette clé, le reste du notebook s'exécute normalement.

```bash
# Windows
set ANTHROPIC_API_KEY=sk-ant-...

# macOS/Linux
export ANTHROPIC_API_KEY=sk-ant-...
```

## Auteur

**Jaona Rabaonarison** — [jrabaona@gmail.com](mailto:jrabaona@gmail.com)

Analyste BI/BA — 6 ans d'expérience en consulting international (Banque Mondiale, BAD, UE).
Maîtrise en technologies de l'information, UQAM (spécialisation BI, 2023–2025).
