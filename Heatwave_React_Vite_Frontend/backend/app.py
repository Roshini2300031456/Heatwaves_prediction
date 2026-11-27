from flask import Flask, request, jsonify
from flask_cors import CORS
import os, joblib, numpy as np, pandas as pd
import lightgbm as lgb
from tensorflow import keras
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix

app = Flask(__name__)
CORS(app)
ART = os.path.join(os.path.dirname(__file__), "heatwave_artifacts")
bundle = None
cnn = extractor = None
lgb_model = hybrid_lgb = None

def load_artifacts():
    global bundle, cnn, extractor, lgb_model, hybrid_lgb
    required = ["notebook_artifacts.joblib","cnn_model.keras","hybrid_cnn_feature_extractor.keras","lightgbm_model.txt","hybrid_lightgbm_model.txt"]
    missing = [x for x in required if not os.path.exists(os.path.join(ART,x))]
    if missing:
        raise FileNotFoundError("Missing notebook exports: " + ", ".join(missing))
    bundle = joblib.load(os.path.join(ART,"notebook_artifacts.joblib"))
    cnn = keras.models.load_model(os.path.join(ART,"cnn_model.keras"))
    extractor = keras.models.load_model(os.path.join(ART,"hybrid_cnn_feature_extractor.keras"))
    lgb_model = lgb.Booster(model_file=os.path.join(ART,"lightgbm_model.txt"))
    hybrid_lgb = lgb.Booster(model_file=os.path.join(ART,"hybrid_lightgbm_model.txt"))

def ready():
    return all(x is not None for x in [bundle,cnn,extractor,lgb_model,hybrid_lgb])

@app.get("/api/health")
def health():
    return jsonify({"ready":ready(),"service":"notebook-model-adapter"})

@app.get("/api/metadata")
def metadata():
    if not ready(): return jsonify({"features":[]})
    return jsonify({"features":bundle["feature_columns"],"sequence_days":7,"features_per_day":len(bundle["feature_columns"])})

@app.get("/api/comparison")
def comparison():
    if not ready(): return jsonify({"models":[]})
    y=bundle["y_test"]
    entries=[]
    for key,name in [("cnn","CNN"),("lightgbm","LightGBM"),("hybrid","CNN + LightGBM")]:
        prob=bundle[f"{key}_test_prob"]; pred=bundle[f"{key}_test_pred"]
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        metrics={
          "Accuracy":float(accuracy_score(y,pred)),
          "Precision":float(precision_score(y,pred,zero_division=0)),
          "Recall":float(recall_score(y,pred,zero_division=0)),
          "F1-score":float(f1_score(y,pred,zero_division=0)),
          "ROC-AUC":float(roc_auc_score(y,prob)) if len(np.unique(y))>1 else None,
          "Average Precision":float(average_precision_score(y,prob))
        }
        entries.append({"model":name,"metrics":metrics,"confusion":{"TP":int(tp),"FP":int(fp),"FN":int(fn),"TN":int(tn)}})
    return jsonify({"models":entries,"thresholds":{"CNN":bundle["cnn_threshold"],"LightGBM":bundle["lightgbm_threshold"],"Hybrid":bundle["hybrid_threshold"]},"test_samples":len(y),"test_heatwave_days":int(y.sum())})

@app.post("/api/predict")
def predict():
    if not ready(): return jsonify({"error":"Backend model artifacts are not loaded. Run the notebook export cell and copy its heatwave_artifacts folder."}),503
    if "file" not in request.files: return jsonify({"error":"Upload a CSV file."}),400
    try:
        df=pd.read_csv(request.files["file"])
        required=bundle["feature_columns"]
        # Recreate the notebook's seasonal features from YEAR and DOY.
        if "DOY_sin" in required and "DOY_sin" not in df.columns:
            if "DOY" not in df: raise ValueError("CSV must include DOY to create seasonal features.")
            df["DOY_sin"]=np.sin(2*np.pi*df["DOY"].astype(float)/365.25)
        if "DOY_cos" in required and "DOY_cos" not in df.columns:
            if "DOY" not in df: raise ValueError("CSV must include DOY to create seasonal features.")
            df["DOY_cos"]=np.cos(2*np.pi*df["DOY"].astype(float)/365.25)
        missing=[c for c in required if c not in df.columns]
        if missing: raise ValueError("Missing required weather columns: "+", ".join(missing))
        if "DATE" in df: dates=pd.to_datetime(df["DATE"])
        elif "YEAR" in df and "DOY" in df:
            dates=pd.to_datetime(df["YEAR"].astype(int).astype(str),format="%Y")+pd.to_timedelta(df["DOY"].astype(int)-1,unit="D")
        else: raise ValueError("CSV needs DATE, or both YEAR and DOY columns.")
        df=df.assign(_date=dates).sort_values("_date").reset_index(drop=True)
        if df["_date"].duplicated().any(): raise ValueError("CSV contains duplicate dates.")
        if len(df)<8: raise ValueError("At least 8 consecutive daily records are required to predict the day after the first seven.")
        gaps=df["_date"].diff().dt.days
        if (gaps.iloc[1:]!=1).any(): raise ValueError("Dates must be consecutive daily records, as required by the notebook's 7-day sequence logic.")
        values=df[required].apply(pd.to_numeric,errors="coerce")
        if values.isna().any().any(): raise ValueError("Weather feature columns contain missing or non-numeric values.")
        scaled=bundle["scaler"].transform(values)
        X=np.array([scaled[i-7:i] for i in range(7,len(scaled))])
        target_dates=df["_date"].iloc[7:].dt.strftime("%Y-%m-%d").tolist()
        which=request.form.get("model","all")
        series=[]
        if which in ["all","cnn"]:
            probs=cnn.predict(X,verbose=0).ravel()
            series.append({"model":"CNN","values":[{"target_date":d,"probability":float(p)} for d,p in zip(target_dates,probs)]})
        if which in ["all","lightgbm"]:
            probs=lgb_model.predict(X.reshape(len(X),-1))
            series.append({"model":"LightGBM","values":[{"target_date":d,"probability":float(p)} for d,p in zip(target_dates,probs)]})
        if which in ["all","hybrid"]:
            learned=extractor.predict(X,verbose=0)
            combined=np.concatenate([X.reshape(len(X),-1),learned],axis=1)
            probs=hybrid_lgb.predict(combined)
            series.append({"model":"CNN + LightGBM","values":[{"target_date":d,"probability":float(p)} for d,p in zip(target_dates,probs)]})
        primary=series[0]["values"]
        return jsonify({"rows_processed":len(df),"predictions":primary,"series":series,"note":"The notebook's existing fitted scaler and trained models were used. These are model probabilities, not calibrated probabilities unless a calibration model is implemented and exported."})
    except Exception as e:
        return jsonify({"error":str(e)}),400

if __name__=="__main__":
    try:
        load_artifacts()
        print("Loaded trained notebook artifacts.")
    except Exception as e:
        print("Model artifacts not loaded:",e)
    app.run(host="127.0.0.1",port=5000,debug=True)
