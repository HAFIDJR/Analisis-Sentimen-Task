"""Fungsi evaluasi model yang dapat digunakan kembali untuk semua skema.

Urutan label selalu konsisten: Negatif (0), Netral (1), Positif (2).
Tidak ada nilai metrik yang di-hardcode; seluruh angka dihitung dari
prediksi model terhadap data aktual.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.utils import LABEL_COLORS, LABEL_NAMES

# Warna per kelas sesuai urutan Negatif, Netral, Positif untuk pewarnaan bar
LABEL_ORDER = ["Negatif", "Netral", "Positif"]


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Hitung metrik agregat (macro/weighted) dari prediksi terhadap label."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def per_class_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> pd.DataFrame:
    """Classification report per kelas sebagai DataFrame (untuk visualisasi)."""
    report_dict = classification_report(
        y_true, y_pred, target_names=LABEL_NAMES, output_dict=True, zero_division=0
    )
    rows = []
    for label in LABEL_ORDER:
        m = report_dict[label]
        rows.append(
            {
                "Kelas": label,
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-Score": m["f1-score"],
                "Support": int(m["support"]),
            }
        )
    return pd.DataFrame(rows)


def evaluate_pipeline(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    model_name: str,
    feature_extraction: str,
    split_label: str = "72:8:20",
    X_val=None,
    y_val=None,
    training_time_seconds: Optional[float] = None,
) -> Dict[str, object]:
    """Evaluasi pipeline sklearn pada train/val/test dan kembalikan satu baris hasil.

    Waktu pelatihan diteruskan dari pemanggil (diukur saat ``fit``). Apabila
    tidak diberikan, fungsi hanya mengukur waktu inferensi test set.
    Accuracy training dihitung pada data training asli (bukan hasil
    oversampling) dengan model yang sudah terpasang.
    """
    start = time.perf_counter()
    pred_test = model.predict(X_test)
    inference_seconds = time.perf_counter() - start

    pred_train = model.predict(X_train)
    metrics_test = compute_metrics(y_test, pred_test)
    metrics_train = compute_metrics(y_train, pred_train)

    metrics_val: Dict[str, float] = {}
    if X_val is not None and y_val is not None:
        metrics_val = compute_metrics(y_val, model.predict(X_val))

    result: Dict[str, object] = {
        "Model": model_name,
        "Feature Extraction": feature_extraction,
        "Split": split_label,
        "Train Accuracy": metrics_train["accuracy"],
        "Validation Accuracy": metrics_val.get("accuracy", np.nan),
        "Test Accuracy": metrics_test["accuracy"],
        "Precision Macro": metrics_test["precision_macro"],
        "Recall Macro": metrics_test["recall_macro"],
        "F1 Macro": metrics_test["f1_macro"],
        "F1 Weighted": metrics_test["f1_weighted"],
        "Balanced Accuracy": metrics_test["balanced_accuracy"],
        "Validation F1 Macro": metrics_val.get("f1_macro", np.nan),
        "Training Time": training_time_seconds if training_time_seconds is not None else np.nan,
        "Inference Time (test)": inference_seconds,
        "Overfitting Gap": metrics_train["accuracy"] - metrics_test["accuracy"],
        "_y_pred_test": pred_test,
        "_metrics_train": metrics_train,
    }
    return result


def print_evaluation_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    title: str = "Hasil Evaluasi",
    save_path: Optional[Path] = None,
) -> Dict[str, float]:
    """Cetak classification report lengkap dan kembalikan dict metriknya."""
    metrics = compute_metrics(y_true, y_pred)
    report_text = classification_report(
        y_true, y_pred, target_names=LABEL_NAMES, zero_division=0
    )
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    print(report_text)
    print(
        f"Accuracy            : {metrics['accuracy']:.4f}\n"
        f"Precision (macro)   : {metrics['precision_macro']:.4f}\n"
        f"Recall (macro)      : {metrics['recall_macro']:.4f}\n"
        f"F1-Score (macro)    : {metrics['f1_macro']:.4f}\n"
        f"F1-Score (weighted) : {metrics['f1_weighted']:.4f}\n"
        f"Balanced Accuracy   : {metrics['balanced_accuracy']:.4f}"
    )
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(report_text, encoding="utf-8")
    return metrics


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    title: str = "Confusion Matrix",
    normalize: bool = False,
    save_path: Optional[Path] = None,
    figsize=(6, 5),
):
    """Gambar confusion matrix (mentah atau ternormalisasi) sebagai heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    values = cm.astype(float)
    if normalize:
        row_sums = values.sum(axis=1, keepdims=True)
        values = np.divide(values, row_sums, out=np.zeros_like(values), where=row_sums > 0)
        fmt = ".2f"
        title = title.replace("Confusion Matrix", "Normalized Confusion Matrix")
    else:
        values = values.astype(int)
        fmt = "d"

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        values,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        ax=ax,
        cbar=False,
    )
    ax.set_xlabel("Label Prediksi")
    ax.set_ylabel("Label Aktual")
    ax.set_title(title)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    return fig


def plot_training_history(history, save_prefix: Optional[Path] = None):
    """Gambar kurva accuracy dan loss BiLSTM dari objek ``history`` Keras.

    Mengembalikan (fig_acc, fig_loss). Menggambarkan train vs validation
    untuk mendeteksi overfitting/underfitting.
    """
    acc_fig, acc_ax = plt.subplots(figsize=(8, 4.5))
    acc_ax.plot(history.history["accuracy"], label="Training Accuracy", color="#2ECC71")
    if "val_accuracy" in history.history:
        acc_ax.plot(history.history["val_accuracy"], label="Validation Accuracy", color="#F39C12")
    acc_ax.set_title("Training vs Validation Accuracy")
    acc_ax.set_xlabel("Epoch")
    acc_ax.set_ylabel("Accuracy")
    acc_ax.legend()
    acc_ax.grid(alpha=0.3)
    acc_fig.tight_layout()

    loss_fig, loss_ax = plt.subplots(figsize=(8, 4.5))
    loss_ax.plot(history.history["loss"], label="Training Loss", color="#E74C3C")
    if "val_loss" in history.history:
        loss_ax.plot(history.history["val_loss"], label="Validation Loss", color="#3498DB")
    loss_ax.set_title("Training vs Validation Loss")
    loss_ax.set_xlabel("Epoch")
    loss_ax.set_ylabel("Loss")
    loss_ax.legend()
    loss_ax.grid(alpha=0.3)
    loss_fig.tight_layout()

    if save_prefix is not None:
        save_prefix = Path(save_prefix)
        save_prefix.parent.mkdir(parents=True, exist_ok=True)
        acc_fig.savefig(str(save_prefix) + "_accuracy.png", dpi=200, bbox_inches="tight")
        loss_fig.savefig(str(save_prefix) + "_loss.png", dpi=200, bbox_inches="tight")
    plt.show()
    return acc_fig, loss_fig


def plot_model_comparison(comparison_df: pd.DataFrame, save_dir: Optional[Path] = None):
    """Buat panel visual perbandingan model dengan garis target 85% dan 92%."""

    def _save(fig, name):
        if save_dir is not None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            fig.savefig(Path(save_dir) / name, dpi=200, bbox_inches="tight")

    models = comparison_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.35

    # 1) Train vs Test accuracy dengan garis ambang
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, comparison_df["Train Accuracy"], width, label="Train Accuracy", color="#3498DB")
    ax.bar(x + width / 2, comparison_df["Test Accuracy"], width, label="Test Accuracy", color="#2ECC71")
    ax.axhline(0.85, color="#F39C12", linestyle="--", linewidth=1.5, label="Batas minimum 85%")
    ax.axhline(0.92, color="#E74C3C", linestyle=":", linewidth=1.5, label="Target 92%")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Perbandingan Training vs Testing Accuracy")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, "comparison_train_test_accuracy.png")
    plt.show()

    # 2) Macro F1 dan metrik lain
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, comparison_df["Precision Macro"], width, label="Precision Macro", color="#9B59B6")
    ax.bar(x, comparison_df["Recall Macro"], width, label="Recall Macro", color="#1ABC9C")
    ax.bar(x + width, comparison_df["F1 Macro"], width, label="F1 Macro", color="#2ECC71")
    ax.axhline(0.85, color="#F39C12", linestyle="--", linewidth=1.5, label="Batas 85%")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Skor")
    ax.set_title("Perbandingan Precision, Recall, dan F1 Macro")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, "comparison_precision_recall_f1.png")
    plt.show()

    # 3) Training time (skala log-friendly: tampilkan apa adanya)
    if "Training Time" in comparison_df.columns:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(models, comparison_df["Training Time"].astype(float), color="#34495E")
        ax.set_ylabel("Waktu pelatihan (detik)")
        ax.set_title("Perbandingan Waktu Pelatihan")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        _save(fig, "comparison_training_time.png")
        plt.show()

    # 4) Overfitting gap
    if "Overfitting Gap" in comparison_df.columns:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(models, comparison_df["Overfitting Gap"].astype(float), color="#E67E22")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("Train Accuracy - Test Accuracy")
        ax.set_title("Overfitting Gap per Model")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        _save(fig, "comparison_overfitting_gap.png")
        plt.show()


def correctness_flags(comparison_df: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan indikator PASS/FAIL ambang 85% dan 92% ke tabel perbandingan."""
    out = comparison_df.copy()
    out["Test >= 85%"] = np.where(out["Test Accuracy"] >= 0.85, "PASS", "FAIL")
    out["Train & Test > 92%"] = np.where(
        (out["Train Accuracy"] > 0.92) & (out["Test Accuracy"] > 0.92), "PASS", "FAIL"
    )
    return out
