"""
demo.py – One-shot runnable demo using RAVDESS.

Steps
-----
1. Download RAVDESS Speech-only audio from Zenodo (if not already present).
2. Extract hand-crafted features for all samples.
3. Train SVM, Random Forest, and XGBoost.
4. Build and train CNN, BiLSTM, and CNN-LSTM (reduced epochs for speed).
5. Print comparison table and save all plots to outputs/plots/.

Usage
-----
  cd speech_emotion_recognition
  python demo.py

GPU is used automatically if TensorFlow detects one.
"""

import sys
import os
import zipfile
import urllib.request
from pathlib import Path

# Make src/ importable
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import DataConfig, TrainConfig, PathConfig, AudioConfig
from data_loader import RAVDESSLoader, build_dataset
from feature_extraction import FeatureExtractor
from models import build_svm, build_rf, build_xgb, build_cnn, build_lstm, build_cnn_lstm, DEVICE
print(f"Device: {DEVICE}")
from trainer import train_traditional, eval_traditional, train_deep, eval_deep, split_data
from evaluator import full_report, compare_models, print_report, get_confusion_matrix
from visualizer import (
    plot_waveforms, plot_mel_spectrograms, plot_mfccs,
    plot_class_distribution, plot_confusion_matrix,
    plot_training_curves, plot_model_comparison,
    plot_roc_curves, plot_tsne, plot_feature_importance,
    plot_feature_distributions,
)

PathConfig.makedirs()

# ---------------------------------------------------------------------------
# 1. Download RAVDESS (if needed)
# ---------------------------------------------------------------------------
RAVDESS_URL = (
    "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"
)
RAVDESS_ZIP  = DataConfig.RAVDESS_ROOT / "Audio_Speech_Actors_01-24.zip"
RAVDESS_ROOT = DataConfig.RAVDESS_ROOT


def download_ravdess():
    RAVDESS_ROOT.mkdir(parents=True, exist_ok=True)
    if any(RAVDESS_ROOT.rglob("*.wav")):
        print("RAVDESS already downloaded.")
        return

    print(f"Downloading RAVDESS (~220 MB) …\n  {RAVDESS_URL}")
    urllib.request.urlretrieve(RAVDESS_URL, RAVDESS_ZIP, reporthook=_progress)
    print("\nExtracting …")
    with zipfile.ZipFile(RAVDESS_ZIP, "r") as z:
        z.extractall(RAVDESS_ROOT)
    RAVDESS_ZIP.unlink(missing_ok=True)
    print("Done.\n")


def _progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    pct = min(downloaded / total_size * 100, 100)
    bar = int(pct / 2)
    print(f"\r  [{'#'*bar}{' '*(50-bar)}] {pct:.1f}%", end="", flush=True)


# ---------------------------------------------------------------------------
# 2. Helper: load one sample per emotion for visual plots
# ---------------------------------------------------------------------------
def get_sample_audios(loader: RAVDESSLoader) -> dict[str, np.ndarray]:
    from data_loader import load_wav
    samples = {}
    for emo in DataConfig.TARGET_EMOTIONS:
        sub = loader.df[loader.df["emotion"] == emo]
        if len(sub) == 0:
            continue
        row = sub.iloc[0]
        samples[emo] = load_wav(row["audio_path"])
    return samples


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  Speech Emotion Recognition – Demo (RAVDESS)")
    print("=" * 60)

    # --- Download ---
    download_ravdess()

    # --- Load dataset ---
    loader = RAVDESSLoader(RAVDESS_ROOT)
    print(f"\nRAVDESS loaded: {len(loader)} samples")
    print(loader.df["emotion"].value_counts().to_string())

    # --- Audio visualisations ---
    print("\nGenerating audio visualisations …")
    sample_audios = get_sample_audios(loader)
    plot_waveforms(sample_audios)
    plot_mel_spectrograms(sample_audios)
    plot_mfccs(sample_audios)
    print("  Saved waveforms, mel spectrograms, MFCCs.")

    # --- Feature extraction ---
    fx = FeatureExtractor()

    print("\nExtracting hand-crafted features …")
    X_hc, y_hc = build_dataset(loader, fx, mode="handcrafted")
    print(f"  Hand-crafted features: {X_hc.shape}")

    print("Extracting mel spectrograms (CNN) …")
    X_cnn, y_cnn = build_dataset(loader, fx, mode="cnn")
    print(f"  CNN input: {X_cnn.shape}")

    print("Extracting MFCC sequences (LSTM/CNN-LSTM) …")
    X_seq, y_seq = build_dataset(loader, fx, mode="lstm")
    print(f"  Sequence input: {X_seq.shape}")

    # --- Class distribution ---
    plot_class_distribution(y_hc)

    # --- t-SNE on hand-crafted features ---
    print("\nGenerating t-SNE visualisation …")
    plot_tsne(X_hc, y_hc)

    # --- Feature distributions ---
    mfcc_names = [f"MFCC_{i}_mean" for i in range(40)] + [f"MFCC_{i}_std" for i in range(40)]
    plot_feature_distributions(X_hc, y_hc, feature_names=mfcc_names, top_k=6)

    # --- Splits ---
    X_tr, X_val, X_te, y_tr, y_val, y_te = split_data(X_hc, y_hc)
    X_cnn_tr, X_cnn_val, X_cnn_te, y_cnn_tr, y_cnn_val, y_cnn_te = split_data(X_cnn, y_cnn)
    X_seq_tr, X_seq_val, X_seq_te, y_seq_tr, y_seq_val, y_seq_te = split_data(X_seq, y_seq)

    all_results = []

    # -------------------------------------------------------------------
    # Traditional ML
    # -------------------------------------------------------------------
    print("\n" + "=" * 40)
    print("  TRADITIONAL MACHINE LEARNING")
    print("=" * 40)

    for name, model in [("SVM", build_svm()), ("Random Forest", build_rf()), ("XGBoost", build_xgb())]:
        print(f"\nTraining {name} …")
        _, fitted = train_traditional(model, X_tr, y_tr, model_name=name, cv=True)
        eval_res  = eval_traditional(fitted, X_te, y_te)
        y_prob_ml = fitted.predict_proba(X_te) if hasattr(fitted, "predict_proba") else None
        metrics   = full_report(y_te, eval_res["y_pred"], y_prob_ml, model_name=name)
        print_report(metrics)
        all_results.append(metrics)

        cm = get_confusion_matrix(y_te, eval_res["y_pred"])
        plot_confusion_matrix(cm, model_name=name)
        if y_prob_ml is not None:
            plot_roc_curves(y_te, y_prob_ml, model_name=name)

    # Feature importance for RF
    rf_pipe = build_rf()
    rf_pipe.fit(X_tr, y_tr)
    plot_feature_importance(rf_pipe)

    # -------------------------------------------------------------------
    # Deep Learning (reduced epochs for demo speed)
    # -------------------------------------------------------------------
    print("\n" + "=" * 40)
    print("  DEEP LEARNING")
    print("=" * 40)

    original_epochs = TrainConfig.EPOCHS
    TrainConfig.EPOCHS = 30  # faster demo

    # CNN
    print("\nTraining CNN …")
    cnn = build_cnn()
    dl_res, cnn_fitted = train_deep(cnn, X_cnn_tr, y_cnn_tr, X_cnn_val, y_cnn_val, "CNN")
    cnn_eval = eval_deep(cnn_fitted, X_cnn_te, y_cnn_te)
    cnn_metrics = full_report(y_cnn_te, cnn_eval["y_pred"], cnn_eval["y_prob"], "CNN")
    print_report(cnn_metrics)
    all_results.append(cnn_metrics)
    plot_confusion_matrix(get_confusion_matrix(y_cnn_te, cnn_eval["y_pred"]), "CNN")
    plot_roc_curves(y_cnn_te, cnn_eval["y_prob"], "CNN")
    plot_training_curves(dl_res["history"], "CNN")

    # BiLSTM
    print("\nTraining BiLSTM …")
    lstm = build_lstm()
    dl_res, lstm_fitted = train_deep(lstm, X_seq_tr, y_seq_tr, X_seq_val, y_seq_val, "BiLSTM")
    lstm_eval = eval_deep(lstm_fitted, X_seq_te, y_seq_te)
    lstm_metrics = full_report(y_seq_te, lstm_eval["y_pred"], lstm_eval["y_prob"], "BiLSTM")
    print_report(lstm_metrics)
    all_results.append(lstm_metrics)
    plot_confusion_matrix(get_confusion_matrix(y_seq_te, lstm_eval["y_pred"]), "BiLSTM")
    plot_training_curves(dl_res["history"], "BiLSTM")

    # CNN-LSTM
    print("\nTraining CNN-LSTM …")
    cnn_lstm = build_cnn_lstm()
    dl_res, cl_fitted = train_deep(cnn_lstm, X_seq_tr, y_seq_tr, X_seq_val, y_seq_val, "CNN-LSTM")
    cl_eval = eval_deep(cl_fitted, X_seq_te, y_seq_te)
    cl_metrics = full_report(y_seq_te, cl_eval["y_pred"], cl_eval["y_prob"], "CNN-LSTM")
    print_report(cl_metrics)
    all_results.append(cl_metrics)
    plot_confusion_matrix(get_confusion_matrix(y_seq_te, cl_eval["y_pred"]), "CNN-LSTM")
    plot_training_curves(dl_res["history"], "CNN-LSTM")

    TrainConfig.EPOCHS = original_epochs

    # -------------------------------------------------------------------
    # Final comparison
    # -------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  FINAL MODEL COMPARISON")
    print("=" * 60)
    df_cmp = compare_models(all_results)
    print(df_cmp.to_string())
    plot_model_comparison(df_cmp)

    # Save CSV
    csv_path = PathConfig.RESULTS_DIR / "model_comparison.csv"
    df_cmp.to_csv(csv_path)
    print(f"\nResults saved to: {csv_path}")
    print(f"Plots saved to  : {PathConfig.PLOT_DIR}")
    print("\nDemo complete!")


if __name__ == "__main__":
    main()
