BACKEND SETUP
1. Run the notebook through its final prediction/evaluation cells.
2. Run notebook_integration/EXPORT_NOTEBOOK_ARTIFACTS.py in the same notebook kernel (or paste its contents into a final notebook cell).
3. Copy the generated heatwave_artifacts folder into this backend folder.
4. In a terminal in this backend folder:
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   python app.py
5. Keep this terminal running. API is http://127.0.0.1:5000.

This is only an API adapter around the already-trained notebook objects. It does not retrain models or replace the notebook's data preparation/model workflow.
