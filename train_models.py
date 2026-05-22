"""
train_models.py — Standalone script to pre-train and persist all ML models.

Run this once before starting the server to avoid cold-start training delay:
    python train_models.py
"""

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

from app.ml.predictor import model_store, get_eval_metrics
import json

print("=" * 60)
print("  AI Startup Idea Validator -- Model Training Script")
print("=" * 60)

print("\n[1/3] Initializing model store and training classifiers...")
model_store.initialize()

print("\n[2/3] Fetching evaluation metrics...")
metrics = get_eval_metrics()

print("\n[3/3] Training Complete! Model Performance Summary:")
print("-" * 60)
for model_name, m in metrics.items():
    print(f"\n[MODEL] {model_name}")
    print(f"   Accuracy  : {m['accuracy']:.4f}")
    print(f"   Precision : {m['precision']:.4f}")
    print(f"   Recall    : {m['recall']:.4f}")
    print(f"   F1 Score  : {m['f1']:.4f}")
    print(f"   CV Mean   : {m['cv_mean']:.4f} +/- {m['cv_std']:.4f}")
    print(f"   Confusion Matrix:")
    for row in m['confusion_matrix']:
        print(f"       {row}")

print("\n[OK] All models trained and persisted to models_store/")
print("     You can now start the API server: python run.py")
