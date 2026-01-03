from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib
import os
import json
import ee

# ==================================================
# GOOGLE EARTH ENGINE INITIALIZATION
# ==================================================
if "GOOGLE_APPLICATION_CREDENTIALS_JSON" in os.environ:
    creds = json.loads(os.environ["GOOGLE_APPLICATION_CREDENTIALS_JSON"])
    ee.Initialize(
        ee.ServiceAccountCredentials(
            creds["client_email"],
            key_data=json.dumps(creds)
        ),
        project="soc-map-integration"
    )
    print("Earth Engine initialized using SERVICE ACCOUNT (Render)")
else:
    ee.Initialize(project="soc-map-integration")
    print("Earth Engine initialized using LOCAL USER AUTH")

# ==================================================
# FASTAPI APP
# ==================================================
app = FastAPI(title="SOC Prediction API")

# ==================================================
# LOAD ML MODEL
# ==================================================
model = joblib.load("soc_model.pkl")

# ==================================================
# INPUT MODELS
# ==================================================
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


class LatLonInput(BaseModel):
    lat: float
    lon: float


# ==================================================
# HELPER FUNCTION (SAFE VALUES)
# ==================================================
def safe(v, default=0.0):
    return v if v is not None else default


# ==================================================
# EARTH ENGINE FEATURE EXTRACTION
# ==================================================
def extract_from_latlon(lat: float, lon: float):

    point = ee.Geometry.Point([lon, lat])

    # ---------- SENTINEL-2 ----------
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(point)
        .filterDate("2023-01-01", "2023-12-31")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
        .select(["B2", "B3", "B4", "B8", "B11", "B12"])
        .median()
    )

    B2 = s2.select("B2")
    B3 = s2.select("B3")
    B4 = s2.select("B4")
    B8 = s2.select("B8")
    B11 = s2.select("B11")
    B12 = s2.select("B12")

    NDVI = s2.normalizedDifference(["B8", "B4"]).rename("NDVI")

    SAVI = s2.expression(
        "((NIR - RED) / (NIR + RED + 0.5)) * 1.5",
        {"NIR": B8, "RED": B4}
    ).rename("SAVI")

    MSAVI = s2.expression(
        "(2*NIR + 1 - sqrt((2*NIR + 1)**2 - 8*(NIR - RED))) / 2",
        {"NIR": B8, "RED": B4}
    ).rename("MSAVI")

    BSI = s2.expression(
        "((SWIR + RED) - (NIR + BLUE)) / ((SWIR + RED) + (NIR + BLUE))",
        {"SWIR": B11, "RED": B4, "NIR": B8, "BLUE": B2}
    ).rename("BSI")

    # ---------- SENTINEL-1 ----------
    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(point)
        .filterDate("2023-01-01", "2023-12-31")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .median()
    )

    S1_VV = s1.select("VV").rename("S1_VV")
    S1_VH = s1.select("VH").rename("S1_VH")
    S1_VV_minus_VH = S1_VV.subtract(S1_VH).rename("S1_VV_minus_VH")

    # ---------- MODIS ET ----------
    ET = (
        ee.ImageCollection("MODIS/061/MOD16A2")
        .filterDate("2022-01-01", "2023-12-31")
        .select("ET")
        .mean()
        .multiply(0.1)
        .unmask(0)
        .rename("ET")
    )

    # ---------- MODIS LST ----------
    LST = (
        ee.ImageCollection("MODIS/061/MOD11A2")
        .filterDate("2023-01-01", "2023-12-31")
        .select("LST_Day_1km")
        .mean()
        .multiply(0.02)
        .subtract(273.15)
        .rename("LST")
    )

    # ---------- TOPOGRAPHY ----------
    dem = ee.Image("USGS/SRTMGL1_003")
    Elevation = dem.select("elevation").rename("Elevation")
    Slope = ee.Terrain.slope(dem).rename("Slope")
    Aspect = ee.Terrain.aspect(dem).rename("Aspect")

    # ---------- MERGE ----------
    final_image = ee.Image.cat([
        B2, B3, B4, B8, B11, B12,
        NDVI, SAVI, MSAVI, BSI,
        S1_VH, S1_VV, S1_VV_minus_VH,
        ET, LST,
        Elevation, Slope, Aspect
    ])

    return final_image.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=point,
        scale=500,
        maxPixels=1e9
    ).getInfo()


# ==================================================
# EXISTING NUMERIC PREDICTION API
# ==================================================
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

    return {"predicted_SOC": round(float(soc), 3)}


# ==================================================
# LAT–LON PREDICTION API (EARTH ENGINE)
# ==================================================
@app.post("/predict-latlon")
def predict_soc_from_latlon(data: LatLonInput):

    p = extract_from_latlon(data.lat, data.lon)

    params_used = {
        "BSI": safe(p.get("BSI")),
        "B8": safe(p.get("B8")) / 10000,
        "B4": safe(p.get("B4")) / 10000,
        "B3": safe(p.get("B3")) / 10000,
        "B2": safe(p.get("B2")) / 10000,
        "B12": safe(p.get("B12")) / 10000,
        "B11": safe(p.get("B11")) / 10000,
        "MSAVI": safe(p.get("MSAVI")),
        "NDVI": safe(p.get("NDVI")),
        "SAVI": safe(p.get("SAVI")),
        "S1_VH": safe(p.get("S1_VH")),
        "S1_VV": safe(p.get("S1_VV")),
        "S1_VV_minus_VH": safe(p.get("S1_VV_minus_VH")),
        "ET": safe(p.get("ET")),
        "LST": safe(p.get("LST")) + 273.15,  # °C → Kelvin
        "Elevation": safe(p.get("Elevation")),
        "Slope": safe(p.get("Slope")),
        "Aspect": safe(p.get("Aspect"))
    }

    X = np.array([[*params_used.values()]])

    log_pred = model.predict(X)[0]
    soc = np.expm1(log_pred)

    return {
        "predicted_SOC": round(float(soc), 3),
        "source": "latlon",
        "parameters_used_for_model": params_used
    }


# ==================================================
# FOR RENDER
# ==================================================
# uvicorn main:app --host 0.0.0.0 --port 8000
