# Emotion Inference API

Servicio HTTP en Python que expone un modelo ONNX de clasificación de emociones faciales usando **FastAPI** y **ONNX Runtime**. El modelo se carga una sola vez al arrancar el proceso y se reutiliza en cada request. Está preparado para desplegarse en Render, pero se ejecuta igual en local.

Emociones reconocidas por el modelo: `angry`, `fear`, `happy`, `sad`, `sleepy`, `surprised`.

## Arquitectura

La aplicación es un único módulo (`app.py`) con tres responsabilidades:

1. **Arranque**: descarga opcional del modelo, creación de la sesión de ONNX Runtime y detección del layout de entrada.
2. **Preprocesado**: decodificación de la imagen con Pillow y transformaciones con NumPy.
3. **Inferencia**: ejecución del grafo ONNX, conversión a probabilidades y mapeo a las seis clases.

```
Cliente
  │  POST /emotion  (multipart/form-data, campo "image")
  ▼
FastAPI
  ├─ API key opcional  (header x-api-key)
  ├─ Pillow ── decodifica la imagen (400 si es inválida)
  ├─ NumPy  ── resize al tamaño del modelo → RGB a BGR
  │             → resta de la media Caffe BGR
  ├─ ONNX Runtime ── sesión única, cargada al arrancar
  ├─ Softmax (solo si la salida no es ya una distribución)
  └─ Mapeo a clases → JSON {label, probs, topk}
```

Secuencia de arranque (`import app`):

```
_download_model_if_needed()   # solo si MODEL_URL está definido y falta el archivo
_load_session()               # ort.InferenceSession sobre MODEL_PATH
_infer_layout()               # deduce NHWC o NCHW a partir del grafo
```

Si el modelo no existe y `MODEL_URL` está vacío, el proceso falla al importar el módulo: no hay sesión que servir.

## Stack de tecnologías

| Tecnología | Rol | Versión |
|---|---|---|
| Python | Lenguaje del servicio | No fijada en el repositorio |
| FastAPI | Framework HTTP y validación de requests/responses | No fijada (`fastapi` sin versión) |
| Uvicorn (`[standard]`) | Servidor ASGI | No fijada |
| ONNX Runtime | Ejecución del modelo ONNX | No fijada |
| NumPy | Preprocesado numérico | No fijada |
| Pillow | Decodificación y redimensionado de imágenes | No fijada |
| Requests | Descarga del modelo desde `MODEL_URL` | No fijada |
| python-multipart | Soporte de formularios multipart (subida de archivos) | No fijada |

`requirements.txt` lista las dependencias **sin versiones fijadas**, por lo que una instalación nueva resuelve las últimas versiones compatibles disponibles.

## Estructura del proyecto

```
api-model/
├─ app.py                            # API FastAPI, preprocesado e inferencia
├─ requirements.txt                  # dependencias (sin versiones fijadas)
├─ render.yaml                       # definición de servicio para Render
├─ client.http                       # ejemplos HTTP (desactualizados, ver más abajo)
├─ models/
│  ├─ emociones_resnet50.onnx         # modelo ONNX (~45 MB)
│  └─ emociones_resnet50_2.onnx       # modelo ONNX (~46 MB) — usado por defecto
├─ LICENSE                           # licencia MIT
└─ .gitignore                        # ignora .venv/ y Thumbs.db
```

- `MODEL_PATH` apunta por defecto a `models/emociones_resnet50_2.onnx`. Ambos modelos están versionados en el repositorio.
- El repositorio no documenta en qué difieren los dos modelos; solo el nombre del archivo sugiere dos variantes del mismo clasificador.
- También hay un archivo compilado `__pycache__/app.cpython-310.pyc` versionado en Git.

## Requisitos previos

- Python 3 (el repositorio no declara una versión mínima).
- `pip`.
- Un modelo `.onnx`: ya viene incluido en `models/`, o bien una URL pública directa para usar `MODEL_URL`.
- Opcional: una cuenta en Render para el despliegue.

## Instalación

```bash
git clone https://github.com/Ca31Noah/api-model.git
cd api-model

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

`.gitignore` ya excluye `.venv/`.

## Configuración

Todas las variables son opcionales y se leen al importar `app.py`.

| Variable | Valor por defecto | Uso |
|---|---|---|
| `MODEL_PATH` | `models/emociones_resnet50_2.onnx` | Ruta local del modelo ONNX. |
| `MODEL_URL` | `""` (vacío) | URL pública desde la que descargar el modelo si `MODEL_PATH` no existe. La descarga tiene un timeout de 60 s. |
| `ALLOWED_ORIGINS` | `*` | Orígenes CORS permitidos, separados por comas (por ejemplo `https://app.example.com,https://otro.example.com`). |
| `PORT` | `8000` | Puerto leído por la aplicación. El binding real lo realiza Uvicorn mediante `--port`. |
| `PLUGIN3101CARSOF` | `""` (vacío) | Si no está vacío, actúa como API key: los requests deben enviar el header `x-api-key` con ese valor. Con el valor por defecto no hay autenticación. |

> **Importante:** `render.yaml` declara la variable `EMOTION_API_KEY`, pero `app.py` **no** lee ese nombre: espera `PLUGIN3101CARSOF`. Si despliegas con el `render.yaml` actual, la clave generada por Render no protege el endpoint salvo que renombres la variable (o cambies el código, fuera del alcance de este documento).

## Ejecución en local

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Verificación:

```bash
curl http://localhost:8000/healthz
```

Documentación interactiva de FastAPI (generada automáticamente, ya que el código no la desactiva):

- Swagger UI: `http://localhost:8000/docs`
- OpenAPI: `http://localhost:8000/openapi.json`

## Uso de la API

### `GET /healthz`

Devuelve el estado del servicio y metadata del modelo cargado:

```json
{
  "ok": true,
  "model": "emociones_resnet50_2.onnx",
  "input": {
    "name": "<nombre del input ONNX>",
    "shape": [1, 224, 224, 3],
    "layout": "NHWC"
  },
  "classes": ["angry", "fear", "happy", "sad", "sleepy", "surprised"]
}
```

`input.shape` y `layout` (`NHWC` o `NCHW`) dependen del modelo real; los valores mostrados son ilustrativos. El layout se deduce de la forma del grafo: si la última dimensión es 1 o 3 se asume `NHWC`; si la segunda es 1 o 3, `NCHW`.

### `POST /emotion`

Clasifica una imagen enviada como **multipart/form-data** en el campo `image`.

```bash
curl -X POST http://localhost:8000/emotion -F "image=@face.jpg"
```

Si configuraste una API key:

```bash
curl -X POST http://localhost:8000/emotion \
  -H "x-api-key: TU_CLAVE" \
  -F "image=@face.jpg"
```

Respuesta (`EmotionResponse`):

```json
{
  "label": "happy",
  "probs": {
    "angry": 0.01,
    "fear": 0.02,
    "happy": 0.87,
    "sad": 0.05,
    "sleepy": 0.03,
    "surprised": 0.02
  },
  "topk": [["happy", 0.87], ["sad", 0.05]]
}
```

- `label`: clase con mayor probabilidad.
- `probs`: diccionario clase → probabilidad, en el orden de `EMOTION_CLASSES`.
- `topk`: las dos mejores clases como pares `[etiqueta, probabilidad]`.
- Los valores numéricos del ejemplo son ilustrativos.

Comportamiento y validaciones:

- Si `PLUGIN3101CARSOF` está definido y el header `x-api-key` no coincide → `401` (`Invalid API key`).
- Si el contenido no es una imagen que Pillow pueda abrir → `400` (`Invalid image file`).
- No hay límite explícito de tamaño de archivo en el código.
- La imagen se redimensiona al tamaño de entrada del modelo (`224×224` si el grafo no lo especifica), se convierte de RGB a BGR y se le resta la media Caffe `[103.939, 116.779, 123.68]` **sin** escalar los píxeles a `0..1`.
- Si el modelo devuelve más de seis salidas, las clases extra se descartan; si devuelve menos, `probs` contiene solo las clases mapeadas.

### Consumir desde el frontend

```js
const form = new FormData();
form.append("image", blobOrFile);

const res = await fetch("https://TU-SERVICIO.onrender.com/emotion", {
  method: "POST",
  headers: { "x-api-key": "TU_CLAVE" }, // solo si configuraste la clave
  body: form,
});
const data = await res.json(); // { label, probs, topk }
```

CORS está habilitado con `allow_credentials=True`, `allow_methods=["*"]` y `allow_headers=["*"]`.

### Sobre `client.http`

El archivo incluido está desactualizado respecto al código:

- Usa `POST /infer`, pero el endpoint real es `POST /emotion`.
- Envía el campo `file`, pero el campo esperado es `image`.
- No incluye el header `x-api-key`.

Ejemplo corregido:

```http
### Health
GET http://localhost:8000/healthz

### Inferencia
POST http://localhost:8000/emotion
Content-Type: multipart/form-data; boundary=----Boundary

------Boundary
Content-Disposition: form-data; name="image"; filename="face.jpg"
Content-Type: image/jpeg

< ./face.jpg
------Boundary--
```

## Despliegue en Render

### Opción A: desde la interfaz de Render

1. Sube el repositorio a **GitHub** (privado o público).
2. En https://render.com → **New** → **Web Service** → conecta el repositorio.
3. Configura:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - **Plan**: Free (el servicio se suspende por inactividad).
4. El modelo ya está en `models/`, así que no necesitas `MODEL_URL`. Si prefieres no versionarlo, define `MODEL_URL` con un enlace público directo al `.onnx` (se descarga al arrancar).
5. Deploy. La URL tendrá la forma `https://<nombre>.onrender.com`.

### Opción B: con `render.yaml`

`render.yaml` define un servicio web llamado `emotion-inference`:

| Campo | Valor |
|---|---|
| `runtime` | `python` |
| `plan` | `free` |
| `region` | `oregon` |
| `buildCommand` | `pip install -r requirements.txt` |
| `startCommand` | `uvicorn app:app --host 0.0.0.0 --port $PORT` |
| `envVars` | `EMOTION_API_KEY` (generada) y `ALLOWED_ORIGINS` (`https://TU_MOODLE`) |

Antes de desplegar, ajusta:

- `ALLOWED_ORIGINS` al dominio real de tu frontend.
- La variable de la API key: renómbrala a `PLUGIN3101CARSOF` para que `app.py` la tome en cuenta.
- La línea comentada de `MODEL_URL` solo es necesaria si no subes el modelo al repositorio.

### Notas de operación

- El plan gratuito duerme tras un periodo de inactividad: la primera petición puede tardar por el *cold start* (además de la carga del modelo ONNX).
- El repositorio incluye dos modelos de ~45 MB cada uno, lo que aumenta el tamaño del clon y del build.
- Pon `ALLOWED_ORIGINS` en dominios explícitos en producción: con el valor `*` y `allow_credentials=True`, los navegadores rechazan la combinación.

## Limitaciones conocidas

- Las dependencias no tienen versión fija: una instalación futura puede traer cambios incompatibles.
- `client.http` y la sección de despliegue original usan nombres que no coinciden con el código (`/infer`, campo `file`).
- `render.yaml` usa `EMOTION_API_KEY` mientras el código lee `PLUGIN3101CARSOF`.
- La API key se compara con `!=` (no en tiempo constante) y por defecto está deshabilitada.
- No hay límite de tamaño ni de tipo MIME para las imágenes subidas; solo se valida que Pillow pueda abrirlas.
- No hay tests automatizados ni `Dockerfile` en el repositorio.
- `app.py` lee `PORT` pero no lo usa para el binding; el puerto efectivo lo define Uvicorn.
- El layout y la forma de entrada se deducen del grafo en tiempo de arranque; un modelo con entrada no 4D aborta el arranque.
- Las clases están fijas en el código (seis emociones): un modelo con otro conjunto de salidas no se adapta automáticamente.
- El archivo `__pycache__/app.cpython-310.pyc` está versionado por error.

## Licencia

MIT. Copyright (c) 2025 Carlos Noah. Ver [LICENSE](LICENSE).
