"""
=============================================================================
 Skin Cancer (Melanoma) Detection
 Traditional ML Classifiers using Handcrafted ABCD Features
 Dataset: HAM10000 (Tschandl et al., 2018)
=============================================================================

 Models Trained:
   1. Support Vector Machine (SVM)
   2. Random Forest (RF)
   3. K-Nearest Neighbors (KNN)
   4. Naive Bayes (Gaussian NB)
   5. XGBoost (Gradient Boosting)

 Features Extracted (Handcrafted ABCD Criteria):
   A - Asymmetry Index
   B - Border Irregularity
   C - Color Variance
   D - Diameter / Dimension Score

 Evaluation Metrics:
   Accuracy, Precision, Recall, F1-Score, AUC (ROC)
=============================================================================
"""

import os
import sys
import numpy as np
from PIL import Image

# ─── scikit-learn ───────────────────────────────────────────────────────────
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────────────────────────────────────
# 1.  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
DATASET_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "archive",
    "Skin_Classification _for best Results",
    "organized_skin_lession"
)
BENIGN_DIR    = os.path.join(DATASET_DIR, "benign")
MALIGNANT_DIR = os.path.join(DATASET_DIR, "malignant")

# Maximum images per class to keep training time fast (set to None for all)
MAX_SAMPLES_PER_CLASS = 500
IMG_SIZE = (128, 128)          # Resize all images to this before feature extraction


# ─────────────────────────────────────────────────────────────────────────────
# 2.  HANDCRAFTED ABCD FEATURE EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────
def extract_abcd_features(img_path):
    """
    Extracts four handcrafted clinical ABCD features from a skin lesion image.

    Returns:
        np.ndarray of shape (4,): [asymmetry, border_irregularity, color_variance, diameter]
        or None on failure.
    """
    try:
        img = Image.open(img_path).convert("RGB").resize(IMG_SIZE, Image.Resampling.LANCZOS)
        img_np = np.array(img)

        # ── Segmentation via green-channel adaptive threshold ──────────────
        green = img_np[:, :, 1].astype(float)
        mean_g = np.mean(green)
        mask = (green < mean_g - 15).astype(np.uint8)
        if np.sum(mask) < 50:
            mask = (green < mean_g).astype(np.uint8)
        area = max(np.sum(mask), 1)

        y_idx, x_idx = np.where(mask > 0)
        if len(y_idx) == 0:
            return None
        min_y, max_y = y_idx.min(), y_idx.max()
        min_x, max_x = x_idx.min(), x_idx.max()
        h = max_y - min_y + 1
        w = max_x - min_x + 1
        cropped = mask[min_y:max_y+1, min_x:max_x+1]

        # ── A: Asymmetry ───────────────────────────────────────────────────
        mismatch_h = np.sum(np.abs(cropped - np.fliplr(cropped)))
        mismatch_v = np.sum(np.abs(cropped - np.flipud(cropped)))
        asymmetry = float(min(1.0, ((mismatch_h + mismatch_v) / (4.0 * area)) * 1.5))

        # ── B: Border Irregularity (1 − circularity) ──────────────────────
        pad = np.pad(mask, 1, constant_values=0)
        nbr = pad[2:, 1:-1] + pad[:-2, 1:-1] + pad[1:-1, 2:] + pad[1:-1, :-2]
        perimeter = max(np.sum((mask > 0) & (nbr < 4)), 1)
        circularity = (4.0 * np.pi * area) / (perimeter ** 2)
        border_irr = float(min(1.0, max(0.0, 1.0 - circularity) * 1.8))

        # ── C: Color Variance ──────────────────────────────────────────────
        lesion_px = img_np[mask > 0]
        if len(lesion_px) == 0:
            lesion_px = img_np.reshape(-1, 3)
        mean_std = float((np.std(lesion_px[:, 0]) +
                          np.std(lesion_px[:, 1]) +
                          np.std(lesion_px[:, 2])) / 3.0)
        color_var = float(min(1.0, mean_std / 75.0))

        # ── D: Diameter / Dimension ────────────────────────────────────────
        aspect = max(w / h, h / w)
        size_s = min(1.0, (w * h) / (110.0 * 110.0))
        diameter = float(min(1.0, 0.6 * size_s + 0.4 * min(1.0, (aspect - 1.0) / 2.0)))

        return np.array([asymmetry, border_irr, color_var, diameter], dtype=np.float32)

    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 3.  LOAD DATASET & EXTRACT FEATURES
# ─────────────────────────────────────────────────────────────────────────────
def load_dataset():
    print("\n[1/4] Loading dataset and extracting handcrafted ABCD features ...")
    X, y = [], []

    VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

    for label, folder in [(0, BENIGN_DIR), (1, MALIGNANT_DIR)]:
        label_name = "Benign" if label == 0 else "Malignant"
        if not os.path.isdir(folder):
            print(f"  ERROR: Folder not found: {folder}")
            sys.exit(1)

        files = [f for f in os.listdir(folder)
                 if os.path.splitext(f)[1].lower() in VALID_EXT]

        if MAX_SAMPLES_PER_CLASS:
            files = files[:MAX_SAMPLES_PER_CLASS]

        print(f"  Processing {len(files)} {label_name} images ...", end="", flush=True)
        count = 0
        for fname in files:
            feats = extract_abcd_features(os.path.join(folder, fname))
            if feats is not None:
                X.append(feats)
                y.append(label)
                count += 1
                if count % 100 == 0:
                    print(f" {count}", end="", flush=True)
        print(f"  -> {count} features extracted.")

    return np.array(X), np.array(y)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  TRAIN & EVALUATE
# ─────────────────────────────────────────────────────────────────────────────
def train_and_evaluate(X, y):
    print("\n[2/4] Splitting into train / test sets (80% / 20%) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Feature scaling (important for SVM and KNN)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print("[3/4] Training 5 classifiers ...")

    classifiers = {
        "SVM (RBF kernel)":      SVC(probability=True, kernel="rbf",  C=10, gamma="scale", random_state=42),
        "Random Forest":         RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
        "K-Nearest Neighbors":   KNeighborsClassifier(n_neighbors=7, metric="euclidean"),
        "Naive Bayes":           GaussianNB(),
        "XGBoost (Grad. Boost)": GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.1, random_state=42),
    }

    results = {}
    for name, clf in classifiers.items():
        print(f"  Training {name} ...", end=" ", flush=True)
        # Use scaled features for SVM and KNN; unscaled for tree-based models
        if name in ("SVM (RBF kernel)", "K-Nearest Neighbors", "Naive Bayes"):
            clf.fit(X_train_s, y_train)
            y_pred  = clf.predict(X_test_s)
            y_proba = clf.predict_proba(X_test_s)[:, 1]
        else:
            clf.fit(X_train, y_train)
            y_pred  = clf.predict(X_test)
            y_proba = clf.predict_proba(X_test)[:, 1]

        results[name] = {
            "Accuracy":  round(accuracy_score(y_test,  y_pred)                              * 100, 2),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0)             * 100, 2),
            "Recall":    round(recall_score(y_test,    y_pred, zero_division=0)             * 100, 2),
            "F1-Score":  round(f1_score(y_test,        y_pred, zero_division=0)             * 100, 2),
            "AUC":       round(roc_auc_score(y_test,   y_proba),                                    4),
            "CM":        confusion_matrix(y_test, y_pred),
            "model":     clf,
        }
        print("Done.")

    return results, y_test


# ─────────────────────────────────────────────────────────────────────────────
# 5.  PRINT RESULTS TABLE
# ─────────────────────────────────────────────────────────────────────────────
def print_results(results):
    print("\n[4/4] Results\n")
    print("=" * 82)
    print(f"{'Model':<28} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1-Score':>10} {'AUC':>7}")
    print("-" * 82)
    for name, r in results.items():
        print(f"{name:<28} {r['Accuracy']:>8.2f}% {r['Precision']:>9.2f}% "
              f"{r['Recall']:>7.2f}% {r['F1-Score']:>9.2f}% {r['AUC']:>7.4f}")
    print("=" * 82)

    print("\n-- Confusion Matrices ------------------------------------------------------------------")
    for name, r in results.items():
        cm = r["CM"]
        tn, fp, fn, tp = cm.ravel()
        print(f"\n  {name}")
        print(f"    Predicted:   Benign   Malignant")
        print(f"    Benign:       {tn:>5}   {fp:>9}")
        print(f"    Malignant:    {fn:>5}   {tp:>9}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 82)
    print("  Skin Cancer Detection — Traditional ML Training Script")
    print("  HAM10000 Dataset (Tschandl et al., 2018)")
    print("  Features: Handcrafted ABCD Criteria")
    print("=" * 82)

    X, y = load_dataset()
    print(f"\n  Total samples: {len(X)}  |  Benign: {(y==0).sum()}  |  Malignant: {(y==1).sum()}")

    if len(X) < 10:
        print("ERROR: Not enough samples extracted. Check dataset path and image files.")
        sys.exit(1)

    results, y_test = train_and_evaluate(X, y)
    print_results(results)

    print("\n[DONE] Training complete. Copy the table above into your MS Word report.")
    print("   Dataset: HAM10000 — Tschandl P, Rosendahl C, Kittler H (2018).")
