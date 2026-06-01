# Projet Text Mining - Amine Mimis

## Dataset
- Samples: 3756
- Classes: 4
- Balance ratio: 1.24
- Average tokens: 83.4

## Model comparison
- BoW + MultinomialNB: accuracy=0.9176, macro_f1=0.9180, weighted_f1=0.9177
- TF-IDF + LogisticRegression: accuracy=0.9136, macro_f1=0.9148, weighted_f1=0.9139
- TF-IDF + LinearSVC: accuracy=0.9269, macro_f1=0.9280, weighted_f1=0.9272

## Best model
- TF-IDF + LinearSVC
- Accuracy: 0.9269
- Macro F1: 0.9280