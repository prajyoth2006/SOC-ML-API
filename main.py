from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib

app = FastAPI()

model = joblib.load("soc_model.pkl")

class SOCInput(BaseModel):
    BSI: float
    B8: float
    B4: float
    B3: float
    B2: float
    B12: float
    B11: float
    MSAVI: float
    NDVI: float
    SAVI: float
    S1_VH: float
    S1_VV: float
    S1_VV_minus_VH: float
    ET: float
    LST: float
    Elevation: float
    Slope: float
    Aspect: float

@app.post("/predict")
def predict_soc(data: SOCInput):

    X = np.array([[
        data.BSI, data.B8, data.B4, data.B3, data.B2,
        data.B12, data.B11,
        data.MSAVI, data.NDVI, data.SAVI,
        data.S1_VH, data.S1_VV, data.S1_VV_minus_VH,
        data.ET, data.LST,
        data.Elevation, data.Slope, data.Aspect
    ]])

    log_pred = model.predict(X)[0]
    soc = np.expm1(log_pred)

    return {
        "predicted_SOC": round(float(soc), 3)
    }

# for render
# uvicorn main:app --host 0.0.0.0 --port 8000
