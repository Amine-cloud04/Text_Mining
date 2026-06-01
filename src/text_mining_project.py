from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from nltk.stem import PorterStemmer
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from wordcloud import WordCloud


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
ASSETS = ROOT / "assets"
REPORT = ROOT / "report"
PRESENTATION = ROOT / "presentation"

CATEGORIES = [
    "alt.atheism",
    "comp.graphics",
    "rec.sport.baseball",
    "sci.med",
]

CUSTOM_STOPWORDS = {
    "subject",
    "re",
    "edu",
    "use",
    "would",
    "one",
    "like",
    "also",
    "get",
    "say",
    "could",
    "may",
    "many",
    "much",
    "make",
    "well",
    "good",
    "even",
    "way",
    "us",
    "really",
    "think",
    "know",
    "time",
}

STOP_WORDS = frozenset(ENGLISH_STOP_WORDS.union(CUSTOM_STOPWORDS))
STEMMER = PorterStemmer()
TOKEN_PATTERN = re.compile(r"[a-zA-Z]{2,}")


@dataclass
class ModelResult:
    name: str
    pipeline: Pipeline
    accuracy: float
    macro_f1: float
    weighted_f1: float
    precision: float
    recall: float
    report: dict


def ensure_directories() -> None:
    for directory in (OUTPUTS, ASSETS, REPORT, PRESENTATION):
        directory.mkdir(parents=True, exist_ok=True)


def normalize_text(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = TOKEN_PATTERN.findall(text)
    cleaned_tokens = [STEMMER.stem(token) for token in tokens if token not in STOP_WORDS]
    return cleaned_tokens


def identity(value: str) -> str:
    return value


def load_dataset() -> pd.DataFrame:
    dataset = fetch_20newsgroups(
        subset="all",
        categories=CATEGORIES,
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=42,
    )
    frame = pd.DataFrame({"text": dataset.data, "target": dataset.target})
    frame["label"] = frame["target"].map({index: name for index, name in enumerate(dataset.target_names)})
    frame["clean_tokens"] = frame["text"].map(normalize_text)
    frame["clean_text"] = frame["clean_tokens"].map(" ".join)
    frame["token_count"] = frame["clean_tokens"].map(len)
    frame["char_count"] = frame["text"].map(len)
    return frame


def summarize_dataset(frame: pd.DataFrame) -> dict:
    class_counts = frame["label"].value_counts().sort_index()
    summary = {
        "samples": int(len(frame)),
        "classes": int(frame["label"].nunique()),
        "class_counts": class_counts.to_dict(),
        "class_balance_ratio": float(class_counts.max() / class_counts.min()),
        "avg_tokens": float(frame["token_count"].mean()),
        "median_tokens": float(frame["token_count"].median()),
        "avg_chars": float(frame["char_count"].mean()),
        "missing_text_rows": int(frame["text"].isna().sum()),
    }
    return summary


def build_models() -> dict[str, Pipeline]:
    return {
        "BoW + MultinomialNB": Pipeline(
            [
                (
                    "vectorizer",
                    CountVectorizer(
                        tokenizer=normalize_text,
                        preprocessor=identity,
                        token_pattern=None,
                        lowercase=False,
                        min_df=3,
                        max_df=0.95,
                        ngram_range=(1, 1),
                    ),
                ),
                ("classifier", MultinomialNB(alpha=0.1)),
            ]
        ),
        "TF-IDF + LogisticRegression": Pipeline(
            [
                (
                    "vectorizer",
                    TfidfVectorizer(
                        tokenizer=normalize_text,
                        preprocessor=identity,
                        token_pattern=None,
                        lowercase=False,
                        min_df=3,
                        max_df=0.9,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(max_iter=4000, solver="lbfgs"),
                ),
            ]
        ),
        "TF-IDF + LinearSVC": Pipeline(
            [
                (
                    "vectorizer",
                    TfidfVectorizer(
                        tokenizer=normalize_text,
                        preprocessor=identity,
                        token_pattern=None,
                        lowercase=False,
                        min_df=3,
                        max_df=0.9,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                    ),
                ),
                ("classifier", LinearSVC()),
            ]
        ),
    }


def train_and_evaluate(frame: pd.DataFrame) -> tuple[list[ModelResult], dict]:
    X_train, X_test, y_train, y_test = train_test_split(
        frame["text"],
        frame["target"],
        test_size=0.2,
        random_state=42,
        stratify=frame["target"],
    )

    results: list[ModelResult] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for name, pipeline in build_models().items():
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        report = classification_report(y_test, predictions, target_names=sorted(frame["label"].unique()), output_dict=True)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )
        result = ModelResult(
            name=name,
            pipeline=pipeline,
            accuracy=accuracy_score(y_test, predictions),
            macro_f1=f1_score(y_test, predictions, average="macro"),
            weighted_f1=f1,
            precision=precision,
            recall=recall,
            report=report,
        )
        results.append(result)
        trained_pipelines[name] = pipeline

    best_result = max(results, key=lambda item: item.macro_f1)
    best_pipeline = trained_pipelines[best_result.name]
    best_vectorizer = best_pipeline.named_steps["vectorizer"]
    best_classifier = best_pipeline.named_steps["classifier"]
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    best_predictions = best_pipeline.predict(X_test)

    analysis = {
        "X_test": X_test,
        "y_test": y_test,
        "best_predictions": best_predictions,
        "best_result": best_result,
        "best_pipeline": best_pipeline,
        "best_vectorizer": best_vectorizer,
        "best_classifier": best_classifier,
    }
    return results, analysis


def save_dataset_plots(frame: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="talk")

    counts = frame["label"].value_counts().sort_index()
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="crest", dodge=False, legend=False)
    ax.set_title("Class Distribution")
    ax.set_xlabel("Category")
    ax.set_ylabel("Document count")
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(OUTPUTS / "class_distribution.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.histplot(frame["token_count"], bins=40, color="#2a9d8f")
    plt.title("Token Count Distribution")
    plt.xlabel("Tokens per document")
    plt.ylabel("Number of documents")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "document_length_distribution.png", dpi=200)
    plt.close()


def save_model_comparison(results: list[ModelResult]) -> None:
    comparison = pd.DataFrame(
        {
            "Model": [result.name for result in results],
            "Accuracy": [result.accuracy for result in results],
            "Macro F1": [result.macro_f1 for result in results],
            "Weighted F1": [result.weighted_f1 for result in results],
        }
    )
    comparison.to_csv(OUTPUTS / "model_comparison.csv", index=False)

    melted = comparison.melt(id_vars="Model", var_name="Metric", value_name="Score")
    plt.figure(figsize=(12, 6))
    ax = sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="viridis")
    ax.set_ylim(0, 1)
    ax.set_title("Model Comparison")
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(OUTPUTS / "model_comparison.png", dpi=200)
    plt.close()


def save_confusion_matrix(analysis: dict, frame: pd.DataFrame) -> None:
    cm = confusion_matrix(analysis["y_test"], analysis["best_predictions"])
    labels = sorted(frame["label"].unique())
    plt.figure(figsize=(8, 6))
    ax = sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    ax.set_title(f"Confusion Matrix - {analysis['best_result'].name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "confusion_matrix.png", dpi=200)
    plt.close()


def save_wordclouds(frame: pd.DataFrame) -> None:
    combined_text = " ".join(frame["clean_text"])
    wordcloud = WordCloud(width=1800, height=1000, background_color="white", colormap="mako").generate(combined_text)
    plt.figure(figsize=(14, 8))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title("Global Word Cloud")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "wordcloud_global.png", dpi=200)
    plt.close()


def save_top_terms(analysis: dict, frame: pd.DataFrame) -> None:
    classifier = analysis["best_classifier"]
    vectorizer = analysis["best_vectorizer"]
    if not hasattr(classifier, "coef_"):
        return

    feature_names = np.array(vectorizer.get_feature_names_out())
    classes = sorted(frame["label"].unique())
    coef = classifier.coef_
    if coef.shape[0] != len(classes):
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    for index, class_name in enumerate(classes):
        top_indices = np.argsort(coef[index])[-12:]
        axes[index].barh(feature_names[top_indices], coef[index][top_indices], color="#457b9d")
        axes[index].set_title(f"Top terms for {class_name}")
        axes[index].tick_params(axis="y", labelsize=10)
    plt.tight_layout()
    plt.savefig(OUTPUTS / "top_terms.png", dpi=200)
    plt.close()


def save_architecture_diagram() -> None:
    fig, ax = plt.subplots(figsize=(16, 4.5))
    ax.axis("off")

    boxes = [
        (0.03, 0.30, 0.16, 0.40, "Raw Corpus\n20 Newsgroups"),
        (0.22, 0.30, 0.16, 0.40, "Cleaning\nLowercase, stopwords,\nstemming"),
        (0.41, 0.30, 0.16, 0.40, "Representation\nBoW / TF-IDF /\nN-grams"),
        (0.60, 0.30, 0.16, 0.40, "Models\nNB / Logistic Regression /\nLinear SVM"),
        (0.79, 0.30, 0.16, 0.40, "Evaluation\nAccuracy, F1,\nConfusion matrix"),
    ]

    for x, y, width, height, text in boxes:
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            linewidth=2,
            edgecolor="#264653",
            facecolor="#e9f5f2",
        )
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=11, fontweight="bold", color="#1d3557")

    for start_x in [0.19, 0.38, 0.57, 0.76]:
        arrow = FancyArrowPatch((start_x, 0.5), (start_x + 0.03, 0.5), arrowstyle="->", mutation_scale=18, linewidth=2, color="#2a9d8f")
        ax.add_patch(arrow)

    ax.text(0.5, 0.83, "Text Mining Pipeline", ha="center", va="center", fontsize=18, fontweight="bold", color="#0b1320")
    fig.tight_layout()
    plt.savefig(ASSETS / "architecture.png", dpi=200, bbox_inches="tight")
    plt.close()


def build_results_payload(frame: pd.DataFrame, results: list[ModelResult], analysis: dict) -> dict:
    best_result = analysis["best_result"]
    best_cm = confusion_matrix(analysis["y_test"], analysis["best_predictions"]).tolist()
    payload = {
        "dataset": summarize_dataset(frame),
        "models": [
            {
                "name": result.name,
                "accuracy": result.accuracy,
                "macro_f1": result.macro_f1,
                "weighted_f1": result.weighted_f1,
                "precision": result.precision,
                "recall": result.recall,
            }
            for result in results
        ],
        "best_model": {
            "name": best_result.name,
            "accuracy": best_result.accuracy,
            "macro_f1": best_result.macro_f1,
            "weighted_f1": best_result.weighted_f1,
            "precision": best_result.precision,
            "recall": best_result.recall,
            "confusion_matrix": best_cm,
        },
        "class_labels": sorted(frame["label"].unique()),
        "top_vocabulary": Counter(" ".join(frame["clean_text"]).split()).most_common(25),
    }
    return payload


def write_results_files(payload: dict) -> None:
    with (OUTPUTS / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    model_table = pd.DataFrame(payload["models"])
    model_table.to_csv(OUTPUTS / "metrics_summary.csv", index=False)


def render_text_summary(payload: dict) -> str:
    dataset = payload["dataset"]
    best = payload["best_model"]
    models = payload["models"]
    lines = [
        "# Projet Text Mining - Amine Mimis",
        "",
        "## Dataset",
        f"- Samples: {dataset['samples']}",
        f"- Classes: {dataset['classes']}",
        f"- Balance ratio: {dataset['class_balance_ratio']:.2f}",
        f"- Average tokens: {dataset['avg_tokens']:.1f}",
        "",
        "## Model comparison",
    ]
    for model in models:
        lines.append(
            f"- {model['name']}: accuracy={model['accuracy']:.4f}, macro_f1={model['macro_f1']:.4f}, weighted_f1={model['weighted_f1']:.4f}"
        )
    lines.extend(
        [
            "",
            "## Best model",
            f"- {best['name']}",
            f"- Accuracy: {best['accuracy']:.4f}",
            f"- Macro F1: {best['macro_f1']:.4f}",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AMINE MIMIS text mining project.")
    parser.add_argument("--summary-only", action="store_true", help="Write only the results summary markdown.")
    args = parser.parse_args()

    ensure_directories()
    frame = load_dataset()
    save_dataset_plots(frame)
    results, analysis = train_and_evaluate(frame)
    save_model_comparison(results)
    save_confusion_matrix(analysis, frame)
    save_wordclouds(frame)
    save_top_terms(analysis, frame)
    save_architecture_diagram()

    payload = build_results_payload(frame, results, analysis)
    write_results_files(payload)

    summary_text = render_text_summary(payload)
    (OUTPUTS / "results_summary.md").write_text(summary_text, encoding="utf-8")

    if not args.summary_only:
        print(summary_text)


if __name__ == "__main__":
    main()
