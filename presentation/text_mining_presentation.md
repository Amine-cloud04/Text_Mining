# Présentation - Projet Text Mining

## Slide 1 - Titre

- Projet Text Mining
- AMINE MIMIS
- DATA_INE2_2026
- Pr. EL ASRI Ikram

## Slide 2 - Objectif

- Manipuler des données textuelles réelles
- Construire un pipeline de text mining complet
- Comparer plusieurs représentations et modèles
- Interpréter les résultats de manière claire

## Slide 3 - Dataset

- Source : `20 Newsgroups`
- 4 classes : `alt.atheism`, `comp.graphics`, `rec.sport.baseball`, `sci.med`
- 3 756 documents
- Corpus globalement équilibré

## Slide 4 - Prétraitement

- Lowercasing
- Suppression des URLs, e-mails, chiffres et ponctuation
- Tokenisation
- Stopwords removal
- Stemming avec `PorterStemmer`

## Slide 5 - Représentation

- Bag of Words
- TF-IDF
- N-grams
- Objectif : transformer le texte brut en vecteurs exploitables par les modèles

## Slide 6 - Modèles testés

- `BoW + MultinomialNB`
- `TF-IDF + LogisticRegression`
- `TF-IDF + LinearSVC`

## Slide 7 - Résultats

- Meilleur modèle : `TF-IDF + LinearSVC`
- Accuracy : 92.69 %
- Macro F1 : 92.80 %
- Weighted F1 : 92.72 %

## Slide 8 - Visualisations

- Répartition des classes
- Distribution des longueurs de documents
- Comparaison des modèles
- Matrice de confusion
- Word cloud global
- Termes les plus discriminants

## Slide 9 - Architecture

- Corpus brut
- Nettoyage
- Représentation vectorielle
- Modélisation
- Évaluation
- Interprétation

## Slide 10 - Conclusion

- Pipeline robuste et reproductible
- Bonne performance sur un corpus réel
- Les modèles linéaires restent très compétitifs en text mining classique
- Pistes : embeddings, réglage d’hyperparamètres, extension du corpus
