# RUN THIS CELL AT THE END OF YOUR EXISTING NOTEBOOK
# PURPOSE: Export the already-trained notebook objects and test predictions.
# This does NOT retrain models or change your existing preprocessing/model workflow.

import os
import joblib
import numpy as np

os.makedirs("heatwave_artifacts", exist_ok=True)

# Save the exact trained models already created in this notebook.
cnn_model.save("heatwave_artifacts/cnn_model.keras")
lgb_model.booster_.save_model("heatwave_artifacts/lightgbm_model.txt")
hybrid_lgb_model.booster_.save_model("heatwave_artifacts/hybrid_lightgbm_model.txt")
hybrid_feature_extractor.save("heatwave_artifacts/hybrid_cnn_feature_extractor.keras")

# Save the fitted training scaler, feature order, and existing test evaluation outputs.
artifact_bundle = {
    "scaler": scaler,
    "feature_columns": feature_columns,
    "cnn_threshold": float(cnn_threshold),
    "lightgbm_threshold": float(lgb_threshold),
    "hybrid_threshold": float(hybrid_threshold),
    "y_test": np.asarray(y_test_final).astype(int),
    "test_dates": [str(x)[:10] for x in test_dates_final],
    "cnn_test_prob": np.asarray(cnn_test_prob).astype(float),
    "lightgbm_test_prob": np.asarray(lgb_test_prob).astype(float),
    "hybrid_test_prob": np.asarray(hybrid_test_prob).astype(float),
    "cnn_test_pred": np.asarray(cnn_test_pred).astype(int),
    "lightgbm_test_pred": np.asarray(lgb_test_pred).astype(int),
    "hybrid_test_pred": np.asarray(hybrid_test_pred).astype(int)
}
joblib.dump(artifact_bundle, "heatwave_artifacts/notebook_artifacts.joblib")

print("Notebook artifacts exported successfully.")
print("Copy the complete heatwave_artifacts folder into the backend folder.")
