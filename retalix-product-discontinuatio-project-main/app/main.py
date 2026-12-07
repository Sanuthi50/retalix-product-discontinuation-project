import json, sys, time, uuid
from functools import lru_cache
from threading import Lock
from pathlib import Path
from typing import List, Literal
import joblib, pandas as pd
from fastapi import FastAPI
from fastapi import Request as HTTPRequest
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import csv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "notebooks"))            # ml_utils.py (needed to load the saved pipeline)
from notebooks.ml_utils import add_features

CFG = json.loads((ROOT / "models" / "deployed_model.json").read_text())
MODEL = joblib.load(ROOT / "models" / CFG["model_file"])
LOG = ROOT / "logs" / "api_requests.csv"            # monitoring input
LOG_LOCK = Lock()
app = FastAPI(title="Retalix discontinuation-risk API", version=CFG["version"])


class Product(BaseModel):                           # input schema, validated automatically
    SalePriceIncVAT: float = Field(..., ge=0, allow_inf_nan=False)
    ForecastPerWeek: float = Field(..., ge=0, allow_inf_nan=False)
    ActualsPerWeek: float = Field(..., ge=0, allow_inf_nan=False)
    WeeksOut: int = Field(..., ge=-24, le=-1)
    Seasonal: bool
    DIorDOM: Literal["DI", "DOM"]
    HierarchyLevel2: int


class Request(BaseModel):
    products: List[Product] = Field(..., min_length=1, max_length=2000)


templates = Jinja2Templates(directory=ROOT / "templates")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
app.mount("/charts", StaticFiles(directory=ROOT / "reports"), name="charts")

MODEL_NAMES = {"logreg": "Logistic regression", "hist_gradient_boosting": "Histogram gradient boosting"}
METRICS = {"ap": "Test AP", "f1": "F1", "precision": "Precision", "recall": "Recall",
           "accuracy": "Accuracy", "roc_auc": "ROC AUC", "cv_ap": "Grouped CV AP"}


def model_label(name):
    return MODEL_NAMES.get(name, name.replace("_", " ").capitalize())


def page(request, template, **context):
    return templates.TemplateResponse(request=request, name=template, context={
        "deployment": CFG, "model_name": model_label(CFG["model"]), **context})


@lru_cache(maxsize=1)
def catalogue_example():
    # This snapshot has whole-number weekly volumes in the original catalogue.
    raw = ROOT / "data" / "raw"
    try:
        with (raw / "CatalogueDiscontinuation.csv").open(newline="") as stream:
            snapshot = next((row for row in csv.DictReader(stream)
                             if row["ProductKey"] == "8108" and row["CatEdition"] == "92"
                             and row["WeeksOut"] == "-2"), None)
        if snapshot is None:
            return None
        with (raw / "ProductDetails.csv").open(newline="") as stream:
            details = next((row for row in csv.DictReader(stream)
                            if row["ProductKey"] == snapshot["ProductKey"]), None)
    except FileNotFoundError:
        return None
    if details is None:
        return None
    return {
        "SalePriceIncVAT": snapshot["SalePriceIncVAT"],
        "ForecastPerWeek": float(snapshot["ForecastPerWeek"]),
        "ActualsPerWeek": float(snapshot["ActualsPerWeek"]),
        "weeks": -int(snapshot["WeeksOut"]),
        "DIorDOM": details["DIorDOM"],
        "Seasonal": details["Seasonal"].lower(),
        "HierarchyLevel2": details["HierarchyLevel2"],
    }


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def prediction_page(request: HTTPRequest):
    return page(request, "predict.html", example=catalogue_example())


@app.get("/comparison", response_class=HTMLResponse, include_in_schema=False)
def comparison_page(request: HTTPRequest):
    version = CFG["version"]
    report = ROOT / "reports" / f"model_comparison_{version}.csv"
    cv = {}
    if report.exists():
        with report.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            for record in reader:
                if record[reader.fieldnames[0]] == "CV AP":
                    cv = record
                    break
    rows = []
    baseline = None
    for path in sorted((ROOT / "models").glob(f"*_{version}_meta.json")):
        meta = json.loads(path.read_text())
        name = model_label(meta["model_name"])
        scores = dict(meta["test_metrics"])
        scores.setdefault("ap", scores.get("pr_auc"))
        if cv.get(name):
            scores["cv_ap"] = float(cv[name].split()[0])
        rows.append((name, scores))
        baseline = meta.get("baseline_status_rule") or baseline
    if baseline:
        rows.append(("Catalogue status rule", baseline))
    return page(request, "index.html", rows=rows, metrics=METRICS)


@app.get("/report", response_class=HTMLResponse, include_in_schema=False)
def report_page(request: HTTPRequest):
    charts = sorted((ROOT / "reports").glob("*.png"))
    return page(request, "report.html", charts=charts)

@app.get("/health")
def health():
    return {"status": "ok", "model": CFG["model"], "version": CFG["version"]}


@app.post("/predict")
def predict(req: Request):
    t0 = time.perf_counter()
    df = pd.DataFrame([p.model_dump() for p in req.products])
    df["Seasonal"] = df["Seasonal"].astype("int8")
    df["HierarchyLevel2"] = df["HierarchyLevel2"].astype(str)
    X = add_features(df)                            # same derived features as training
    proba = MODEL.predict_proba(X[CFG["features"]])[:, 1]
    flag = proba >= CFG["threshold"]
    ms = round((time.perf_counter() - t0) * 1000, 1)

    batch_id = uuid.uuid4().hex
    log = df.assign(probability=proba, flag=flag, batch=batch_id,
                    ts=pd.Timestamp.now().isoformat(timespec="seconds"), latency_ms=ms)
    with LOG_LOCK:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        log.to_csv(LOG, mode="a", header=not LOG.exists() or LOG.stat().st_size == 0, index=False)
    return {"model_version": CFG["version"], "batch_id": batch_id, "latency_ms": ms,
            "predictions": [{"discontinuation_probability": round(float(p), 4), "discontinue": bool(f)}
                            for p, f in zip(proba, flag)]}


