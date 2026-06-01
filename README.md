# Projet Text Mining

**Étudiant :** AMINE MIMIS  
**Encadrante :** Pr. EL ASRI Ikram  
**Module :** DATA_INE2_2026

Ce dépôt contient un projet complet de text mining réalisé sur un corpus réel, avec une chaîne de traitement reproductible depuis les données brutes jusqu’aux résultats finaux.

## Contenu du projet

- analyse et compréhension du corpus ;
- prétraitement du texte ;
- représentation des documents avec `Bag of Words`, `TF-IDF` et `n-grams` ;
- entraînement et comparaison de plusieurs modèles ;
- évaluation avec `accuracy`, `precision`, `recall` et `F1-score` ;
- visualisations pour l’interprétation des résultats ;
- schéma d’architecture du pipeline.

## Corpus utilisé

Le projet s’appuie sur le jeu de données public `20 Newsgroups` fourni par `scikit-learn`.

Les classes retenues sont :

- `alt.atheism`
- `comp.graphics`
- `rec.sport.baseball`
- `sci.med`

## Résultats principaux

- Nombre de documents : `3 756`
- Nombre de classes : `4`
- Meilleur modèle : `TF-IDF + LinearSVC`
- Accuracy : `92.69 %`
- Macro F1 : `92.80 %`

## Structure du dépôt

- `src/` : code Python du pipeline text mining ;
- `outputs/` : figures, métriques et résultats générés ;
- `assets/` : schéma d’architecture ;
- `presentation/` : support de présentation ;
- `report/` : rapport du projet ;
- `requirements.txt` : dépendances Python.

## Exécution

Créer l’environnement virtuel puis lancer le script principal :

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/text_mining_project.py
```

Les résultats sont écrits automatiquement dans `outputs/`.

## Remarque

Le projet a été conçu pour être clair, reproductible et directement exploitable pour une soutenance ou un dépôt Moodle.
