HEATWAVE PREDICTION FRONTEND — React + Vite

IMPORTANT PROJECT RULE
The frontend calls the existing CNN, LightGBM and hybrid models trained in your notebook. No new ML model or alternate training pipeline is introduced.

WHAT IS INCLUDED
- React + Vite responsive dashboard
- Dataset upload and next-day probability prediction
- Interactive model comparison chart for Accuracy, Precision, Recall, F1, ROC-AUC and Average Precision
- Confusion-count comparison and metric explanations
- Method page explaining the exact 7-day × 18-feature / 126 + 32 = 158 feature workflow
- Flask API adapter that loads notebook-exported model/scaler artifacts
- Notebook export cell script

FIRST REQUIRED STEP
The uploaded notebook currently contains trained objects in memory but does not save the fitted scaler, CNN, LightGBM, hybrid model, or the test probabilities as reusable files. Run notebook_integration/EXPORT_NOTEBOOK_ARTIFACTS.py at the end of the same notebook session. This only saves the existing objects and already-computed test outputs; it does not train anything again.

Then copy the generated heatwave_artifacts folder into backend/heatwave_artifacts.

RUN
Backend terminal:
  cd backend
  python -m venv .venv
  .venv\Scripts\activate
  pip install -r requirements.txt
  python app.py

Frontend terminal:
  cd frontend
  npm install
  npm run dev

Open the local URL printed by Vite (normally http://localhost:5173).

CSV INPUT FOR PREDICTION
The uploaded CSV must contain consecutive daily rows with DATE, or YEAR and DOY, plus the same 16 weather measurement columns used by the notebook. DOY_sin and DOY_cos are recreated from DOY if absent. The API requires at least 8 daily records to build the notebook's seven-day input window and predict the following target date.

IMPORTANT
- Calibration is displayed as a planned/not-confirmed stage. The notebook uploaded does not contain completed Platt/isotonic calibration models.
- Test-set metrics are taken from the notebook's actual saved predictions and selected thresholds, not invented values.
- Keep the notebook as the source of truth. If model training or preprocessing is changed, re-export artifacts.
