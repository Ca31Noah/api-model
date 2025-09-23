from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import onnxruntime as ort
import numpy as np
from PIL import Image
import io, os, pathlib, requests, logging

# ========= Config =========
CLASSES = ['angry', 'fear', 'happy', 'sad', 'sleepy', 'surprised']
MEAN_BGR = np.array([103.939, 116.779, 123.68], dtype=np.float32)

MODEL_DIR = pathlib.Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "model.onnx"
MODEL_URL = os.getenv("MODEL_URL", "").strip()  # opcional: URL pública para descargar el modelo en el arranque

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("dl-api")

def _download_model(url: str, dest: pathlib.Path):
    log.info(f"Descargando modelo desde {url} ...")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    log.info(f"Modelo guardado en {dest.resolve()} (size={dest.stat().st_size} bytes)")

# Descargar el modelo si no existe y hay MODEL_URL
if (not MODEL_PATH.exists()) and MODEL_URL:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _download_model(MODEL_URL, MODEL_PATH)

if not MODEL_PATH.exists():
    raise RuntimeError("No se encontró models/model.onnx. Sube el archivo o define MODEL_URL.")

# ========= App =========
app = FastAPI(title="DL Emotion API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Carga única del modelo
session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
inp_name = session.get_inputs()[0].name

def preprocess_to_nhwc(img: Image.Image) -> np.ndarray:
    img = img.convert('RGB').resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)  # RGB
    bgr = arr[:, :, ::-1]
    bgr -= MEAN_BGR
    x = bgr[None, ...]  # (1,224,224,3)
    return x

def preprocess_to_nchw(img: Image.Image) -> np.ndarray:
    img = img.convert('RGB').resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)  # RGB
    bgr = arr[:, :, ::-1] - MEAN_BGR
    x = np.transpose(bgr, (2, 0, 1))[None, ...]  # (1,3,224,224)
    return x

def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x, dtype=np.float32)
    return e / np.sum(e)

@app.get("/")
def root():
    return {"ok": True, "routes": ["/healthz", "/infer"], "classes": CLASSES}

@app.get("/healthz")
def healthz():
    return {"status": "ok", "model": str(MODEL_PATH), "input_name": inp_name}

@app.post("/infer")
async def infer(file: UploadFile):
    try:
        raw = await file.read()
        img = Image.open(io.BytesIO(raw))

        # Intento NHWC (1,224,224,3). Si el modelo espera NCHW, probamos alternativa.
        try:
            x = preprocess_to_nhwc(img)
            out = session.run(None, {inp_name: x})[0].squeeze()
        except Exception:
            x = preprocess_to_nchw(img)
            out = session.run(None, {inp_name: x})[0].squeeze()

        probs = softmax(out.astype(np.float32))
        idx = int(np.argmax(probs))
        label = CLASSES[idx] if 0 <= idx < len(CLASSES) else str(idx)
        confidence = float(probs[idx])
        return {"label": label, "confidence": confidence, "probs": probs.tolist(), "classes": CLASSES}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
