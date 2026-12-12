"""Local demonstration of one-hour traffic prediction on westbound I-94."""
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import json
import logging
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, model_validator
from threadpoolctl import threadpool_limits

logger = logging.getLogger(__name__)
OUT = Path(__file__).resolve().parent / "deployment"
manifest = json.loads((OUT / "versions.json").read_text(encoding="utf8"))
version = manifest["selected"]
record = next(row for row in manifest["versions"] if row["version"] == version)
path = OUT / (version + ".joblib")
if sha256(path.read_bytes()).hexdigest() != record["sha256"]:
    raise RuntimeError("Model differs from version manifest")
model = joblib.load(path)
logger.info("Loaded hourly model %s", version)
app = FastAPI(title="I-94 hourly volume simulation", version=version)


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hour: datetime
    vehicles: int = Field(strict=True, ge=0, le=2147483647)


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    readings: list[Reading] = Field(min_length=6, max_length=6)

    @model_validator(mode="after")
    def check_time(self):
        hours = [r.hour for r in self.readings]
        if any(h.tzinfo or h.minute or h.second or h.microsecond for h in hours):
            raise ValueError("Use local timestamps on the hour without a UTC offset")
        if any(b-a != timedelta(hours=1) for a, b in zip(hours, hours[1:])):
            raise ValueError("Provide six consecutive hours, oldest first")
        if hours[-1] >= datetime(9999, 12, 31, 23):
            raise ValueError("Target hour outside supported calendar")
        return self


@app.post("/predict")
def forecast(request: Request):
    target = request.readings[-1].hour + timedelta(hours=1)
    angle = target.hour * 2 * np.pi / 24
    values = [r.vehicles for r in request.readings] + [
        np.sin(angle), np.cos(angle), target.weekday() >= 5]
    with threadpool_limits(limits=2):
        predicted = model.predict(np.array([values], dtype=np.float32))[0]
    logger.info("Forecast completed with %s", version)
    return dict(target_hour=target, vehicles_per_hour=round(max(0.,float(predicted)), 2),
                version=version, run_id=record["run_id"])


@app.get("/monitor")
def monitoring():
    with (OUT / "monitor.csv").open(encoding="utf8") as handle:
        rows = list(csv.DictReader(handle))
    return dict(version=version, historical=[r for r in rows if r["scenario"]=="observed"],
                simulations=[r for r in rows if r["scenario"]!="observed"])
