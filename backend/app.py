import io
import os
import uuid
import json
import base64
import importlib.util
import urllib.request
import urllib.parse

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from ai.inference import RUN as AiRunner


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_ROOT = os.path.join(BASE_DIR, "output")
PROCESSED_ROOT = os.path.join(OUTPUT_ROOT, "processed")
CSV_ROOT = os.path.join(BASE_DIR, "data", "csvinputfiles")
NON_AI_ROOT = os.path.join(BASE_DIR, "non_ai")
BASE_PREFIX = "/api/processing-server"
MASKS_ROOT = os.path.join(BASE_DIR, "json_masks")

os.makedirs(OUTPUT_ROOT, exist_ok=True)
os.makedirs(PROCESSED_ROOT, exist_ok=True)
app.mount(f"{BASE_PREFIX}/processed", StaticFiles(directory=PROCESSED_ROOT), name="processed")

CSV_MAP = {
    "tblblue": "TBLBLUE.csv",
    "tblred": "TBLRED.csv",
    "tblgreen": "TBLGREEN.csv",
    "tbcopenedblue": "TBCOPENEDBLUE.csv",
    "tbcclosedblue": "TBCCLOSEDBLUE.csv",
}

PIPELINE_MAP = {
    "tblblue": os.path.join(NON_AI_ROOT, "poolbluetbl.py"),
    "tbcopenedblue": os.path.join(NON_AI_ROOT, "poolbluetbc.py"),
    "tbcclosedblue": os.path.join(NON_AI_ROOT, "poolbluetbc.py"),
    "tblred": os.path.join(NON_AI_ROOT, "poolredgreen.py"),
    "tblgreen": os.path.join(NON_AI_ROOT, "poolredgreen.py"),
}

_ai_runner = None
_pipeline_cache = {}

TRANSFORMS = [
    {"id": "ai_grid_tblblue", "name": "AI GRID"},
    {"id": "ai_rgb_tblblue", "name": "AI RGB"},
    {"id": "non_ai_tblblue", "name": "Non-AI TBL Blue"},
    {"id": "non_ai_tblred", "name": "Non-AI TBL Red"},
    {"id": "non_ai_tblgreen", "name": "Non-AI TBL Green"},
    {"id": "non_ai_tbcopenedblue", "name": "Non-AI TBC Opened Blue"},
    {"id": "non_ai_tbcclosedblue", "name": "Non-AI TBC Closed Blue"},
]


def _get_ai_runner():
    global _ai_runner
    if _ai_runner is None:
        _ai_runner = AiRunner(device="cpu", debugging=False)
    return _ai_runner


def _load_pipeline_module(module_key: str, module_path: str):
    if module_key in _pipeline_cache:
        return _pipeline_cache[module_key]

    spec = importlib.util.spec_from_file_location(module_key, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load pipeline module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if hasattr(module, "display_defective_images"):
        module.display_defective_images = lambda *_args, **_kwargs: None

    _pipeline_cache[module_key] = module
    return module


def _read_points_from_csv(csv_path: str):
    points = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        x_idx = next((i for i, h in enumerate(header) if h.strip().lower() == "x"), None)
        y_idx = next((i for i, h in enumerate(header) if h.strip().lower() == "y"), None)
        if x_idx is None or y_idx is None:
            raise ValueError("CSV must contain X and Y columns")
        for line in f:
            if not line.strip():
                continue
            row = [c.strip() for c in line.split(",")]
            try:
                x = int(float(row[x_idx]))
                y = int(float(row[y_idx]))
                points.append((x, y))
            except Exception:
                continue
    return points


def _mask_from_polygon(image_shape, polygon_points):
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    pts = np.array(polygon_points, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def _points_from_mask_json(mask_json: dict) -> list[tuple[int, int]]:
    if not isinstance(mask_json, dict):
        raise ValueError("maskJson must be a JSON object")

    if "points" in mask_json and isinstance(mask_json["points"], list):
        raw_points = mask_json["points"]
    else:
        shapes = mask_json.get("shapes") or []
        raw_points = None
        for shape in shapes:
            if shape.get("shape_type") == "polygon" and isinstance(shape.get("points"), list):
                raw_points = shape["points"]
                break
        if raw_points is None:
            raise ValueError("maskJson has no polygon points")

    points = []
    for pair in raw_points:
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        points.append((int(float(pair[0])), int(float(pair[1]))))

    if not points:
        raise ValueError("maskJson contains no valid points")
    return points


def _select_output_image(output_dir: str, fallback_path: str):
    defective_dir = os.path.join(output_dir, "output", "defective_grid")
    final_dir = os.path.join(output_dir, "output", "final_results")

    for search_dir in (defective_dir, final_dir):
        if os.path.isdir(search_dir):
            pngs = sorted(
                f for f in os.listdir(search_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            )
            if pngs:
                return os.path.join(search_dir, pngs[0])

    return fallback_path


def _encode_png(image_bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode output image.")
    return encoded.tobytes()


def _upscale_image(image_bgr: np.ndarray, scale: int = 2) -> np.ndarray:
    if scale <= 1:
        return image_bgr
    h, w = image_bgr.shape[:2]
    return cv2.resize(image_bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)


def _annotate_image(image_bgr: np.ndarray, text: str) -> np.ndarray:
    if not text:
        return image_bgr
    annotated = image_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    x, y = 10, 25
    cv2.putText(annotated, text, (x, y), font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(annotated, text, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return annotated


def _annotate_multiline_red(image_bgr: np.ndarray, lines: list[str], start_xy=(10, 45), color=(0, 0, 255)) -> np.ndarray:
    if not lines:
        return image_bgr
    annotated = image_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    thickness = 1
    x, y = start_xy
    line_height = 14
    for line in lines:
        cv2.putText(annotated, line, (x, y), font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(annotated, line, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
        y += line_height
    return annotated


def _wrap_text(text: str, max_len: int = 80) -> list[str]:
    if not text:
        return []
    words = text.split()
    lines = []
    current = []
    for word in words:
        next_len = len(" ".join(current + [word]))
        if next_len > max_len and current:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return lines


def _format_json_lines(meta: object) -> list[str]:
    if meta is None:
        return []
    pretty = json.dumps(meta, indent=2, ensure_ascii=True)
    return pretty.splitlines()


def _save_processed_image(image_bgr: np.ndarray, transform_id: str) -> str:
    filename = f"{transform_id}-{uuid.uuid4().hex}.png"
    out_path = os.path.join(PROCESSED_ROOT, filename)
    ok = cv2.imwrite(out_path, image_bgr)
    if not ok:
        raise RuntimeError("Failed to write processed image.")
    return filename


def _build_response(request: Request, transform_id: str, filename: str, name: str) -> JSONResponse:
    pathname = f"processed/{filename}"
    base = str(request.base_url).rstrip("/")
    url = f"{base}{BASE_PREFIX}/{pathname}"
    return JSONResponse(
        {
            "id": transform_id,
            "name": name,
            "url": url,
            "pathname": pathname,
            "contentType": "image/png",
        }
    )


def _read_bytes_from_path(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _load_source_image_bytes(image_url: str, request: Request) -> bytes:
    parsed = urllib.parse.urlparse(image_url)

    if parsed.scheme in {"http", "https"}:
        with urllib.request.urlopen(image_url, timeout=30) as resp:
            return resp.read()

    if parsed.scheme == "file":
        local_path = urllib.request.url2pathname(parsed.path)
        return _read_bytes_from_path(local_path)

    if image_url.startswith("/") and request.headers.get("origin"):
        origin = request.headers["origin"].rstrip("/")
        with urllib.request.urlopen(f"{origin}{image_url}", timeout=30) as resp:
            return resp.read()

    if os.path.isabs(image_url) and os.path.isfile(image_url):
        return _read_bytes_from_path(image_url)

    if image_url.startswith("data:"):
        header, _, data = image_url.partition(",")
        if ";base64" in header:
            return base64.b64decode(data)
        return urllib.parse.unquote_to_bytes(data)

    raise ValueError("Failed to fetch source image")


@app.get(f"{BASE_PREFIX}/health")
async def health():
    return {"ok": True}


@app.get(f"{BASE_PREFIX}/transforms")
async def transforms():
    return {"transforms": TRANSFORMS}


@app.get(f"{BASE_PREFIX}/masks")
async def list_masks():
    if not os.path.isdir(MASKS_ROOT):
        return {"masks": []}
    masks = sorted(
        f for f in os.listdir(MASKS_ROOT)
        if f.lower().endswith(".json")
    )
    return {"masks": masks}


@app.get(f"{BASE_PREFIX}/masks/{{mask_name}}")
async def get_mask(mask_name: str):
    if ".." in mask_name or "/" in mask_name or "\\" in mask_name:
        return JSONResponse({"error": "Invalid mask name"}, status_code=400)
    mask_path = os.path.join(MASKS_ROOT, mask_name)
    if not os.path.isfile(mask_path):
        return JSONResponse({"error": "Mask not found"}, status_code=404)
    try:
        with open(mask_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload
    except Exception:
        return JSONResponse({"error": "Failed to read mask"}, status_code=500)


@app.post(f"{BASE_PREFIX}/transform")
async def transform(request: Request):
    body = await request.json()
    image_url = body.get("imageUrl")
    transform_id = body.get("transformId")
    mask_json = body.get("maskJson")
    mask_json_url = body.get("maskJsonUrl")

    if not image_url:
        return JSONResponse({"error": "Missing imageUrl"}, status_code=400)
    if not transform_id or transform_id not in {t["id"] for t in TRANSFORMS}:
        return JSONResponse({"error": "Invalid transformId"}, status_code=400)

    try:
        source_bytes = _load_source_image_bytes(image_url, request)
    except Exception:
        return JSONResponse({"error": "Failed to fetch source image"}, status_code=400)

    image_bgr = cv2.imdecode(np.frombuffer(source_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image_bgr is None:
        return JSONResponse({"error": "Failed to fetch source image"}, status_code=400)

    try:
        run_id = uuid.uuid4().hex
        run_dir = os.path.join(OUTPUT_ROOT, run_id)
        os.makedirs(run_dir, exist_ok=True)
        input_path = os.path.join(run_dir, f"input_{run_id}.jpg")
        with open(input_path, "wb") as f:
            f.write(source_bytes)

        if transform_id.startswith("ai_"):
            image_type = "tblblue"
            csv_path = os.path.join(CSV_ROOT, CSV_MAP[image_type])
            if transform_id == "ai_grid_tblblue":
                if mask_json_url and not mask_json:
                    try:
                        mask_bytes = _load_source_image_bytes(mask_json_url, request)
                        mask_json = json.loads(mask_bytes.decode("utf-8"))
                    except Exception:
                        return JSONResponse({"error": "Failed to fetch maskJson"}, status_code=400)
                if not mask_json:
                    return JSONResponse({"error": "Missing maskJson"}, status_code=400)
                points = _points_from_mask_json(mask_json)
                mask = _mask_from_polygon(image_bgr.shape, points)
                approach_id = 0
            else:
                mask = np.ones(image_bgr.shape[:2], dtype=np.uint8) * 255
                approach_id = 1
            runner = _get_ai_runner()
            polygons = runner.get_prediction(
                approach=approach_id,
                image=image_bgr,
                convert_to_RGB=True,
                mask=mask,
            )
            result_bgr = runner.overlay_polygons_with_labels(image_bgr, polygons, label_text=True)
        else:
            image_type = transform_id.replace("non_ai_", "")
            if image_type not in CSV_MAP:
                raise ValueError("Invalid transformId")
            csv_path = os.path.join(CSV_ROOT, CSV_MAP[image_type])
            module_path = PIPELINE_MAP[image_type]
            pipeline = _load_pipeline_module(f"{image_type}_pipeline", module_path)

            output_base = os.path.join(run_dir, "output")
            pipeline.clear_output_folder(output_base)
            success, threshold = pipeline.run_code1(run_dir, input_path, csv_path)
            if success:
                success = pipeline.run_code2(run_dir, threshold)
            if success:
                success = pipeline.run_code3(run_dir)
            if success:
                success = pipeline.run_code4(run_dir)
            output_path = _select_output_image(run_dir, input_path)
            result_bgr = cv2.imread(output_path)
            if result_bgr is None:
                raise RuntimeError("Processing failed")
            json_path = os.path.join(run_dir, "output", "defective_grid", "defect_results.json")
            if os.path.isfile(json_path):
                with open(json_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                result_bgr = _annotate_multiline_red(
                    result_bgr,
                    _format_json_lines(meta),
                    color=(0, 255, 0),
                )
    except Exception as e:
        return JSONResponse({"error": str(e) or "Processing failed"}, status_code=500)

    transform_name = next((t["name"] for t in TRANSFORMS if t["id"] == transform_id), transform_id)
    result_bgr = _upscale_image(result_bgr, scale=2)
    result_bgr = _annotate_image(result_bgr, transform_name)
    filename = _save_processed_image(result_bgr, transform_id)
    return _build_response(request, transform_id, filename, transform_name)


@app.post("/infer")
async def infer(
    request: Request,
    image: UploadFile = File(...),
    image_type: str = Form(...),
    approach: str = Form(...),
    ai_mode: str = Form("grid"),
    include_metadata: bool = Form(False),
):
    image_type = image_type.strip().lower()
    approach = approach.strip().lower()
    ai_mode = ai_mode.strip().lower()
    form = await request.form()
    mask_json_raw = form.get("mask_json")

    if image_type not in CSV_MAP:
        raise HTTPException(status_code=400, detail=f"Unsupported image_type: {image_type}")
    if approach not in {"ai", "non_ai"}:
        raise HTTPException(status_code=400, detail=f"Unsupported approach: {approach}")
    if ai_mode not in {"grid", "rgb"}:
        raise HTTPException(status_code=400, detail=f"Unsupported ai_mode: {ai_mode}")

    contents = await image.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    run_id = uuid.uuid4().hex
    run_dir = os.path.join(OUTPUT_ROOT, run_id)
    os.makedirs(run_dir, exist_ok=True)
    input_path = os.path.join(run_dir, image.filename or f"input_{run_id}.jpg")
    with open(input_path, "wb") as f:
        f.write(contents)

    csv_path = os.path.join(CSV_ROOT, CSV_MAP[image_type])
    if not os.path.isfile(csv_path):
        raise HTTPException(status_code=500, detail=f"CSV not found: {csv_path}")

    if approach == "ai":
        image_bgr = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise HTTPException(status_code=400, detail="Failed to decode image.")

        if ai_mode == "grid":
            if image_type == "tblblue" and mask_json_raw:
                try:
                    mask_json = json.loads(mask_json_raw)
                    points = _points_from_mask_json(mask_json)
                except Exception as e:
                    raise HTTPException(status_code=400, detail=f"Invalid mask_json: {e}")
            else:
                points = _read_points_from_csv(csv_path)
            mask = _mask_from_polygon(image_bgr.shape, points)
            approach_id = 0
        else:
            mask = np.ones(image_bgr.shape[:2], dtype=np.uint8) * 255
            approach_id = 1

        runner = _get_ai_runner()
        polygons = runner.get_prediction(
            approach=approach_id,
            image=image_bgr,
            convert_to_RGB=True,
            mask=mask,
        )
        overlay = runner.overlay_polygons_with_labels(image_bgr, polygons, label_text=True)
        overlay = _upscale_image(overlay, scale=2)
        overlay = _annotate_image(overlay, f"{approach}:{image_type}:{ai_mode}")
        output_bytes = _encode_png(overlay)
        if include_metadata:
            return JSONResponse(
                {
                    "image_base64": base64.b64encode(output_bytes).decode("ascii"),
                    "metadata": polygons,
                }
            )
        return StreamingResponse(io.BytesIO(output_bytes), media_type="image/png")

    module_path = PIPELINE_MAP[image_type]
    if not os.path.isfile(module_path):
        raise HTTPException(status_code=500, detail=f"Pipeline script not found: {module_path}")

    module_key = f"{image_type}_pipeline"
    pipeline = _load_pipeline_module(module_key, module_path)

    output_base = os.path.join(run_dir, "output")
    pipeline.clear_output_folder(output_base)

    success, threshold = pipeline.run_code1(run_dir, input_path, csv_path)
    if success:
        success = pipeline.run_code2(run_dir, threshold)
    if success:
        success = pipeline.run_code3(run_dir)
    if success:
        success = pipeline.run_code4(run_dir)

    output_path = _select_output_image(run_dir, input_path)
    output_image = cv2.imread(output_path)
    if output_image is None:
        raise HTTPException(status_code=500, detail="Failed to read output image.")

    json_path = os.path.join(run_dir, "output", "defective_grid", "defect_results.json")
    if os.path.isfile(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        output_image = _annotate_multiline_red(
            output_image,
            _format_json_lines(meta),
            color=(0, 255, 0),
        )
    output_image = _upscale_image(output_image, scale=2)
    output_image = _annotate_image(output_image, f"{approach}:{image_type}")
    output_bytes = _encode_png(output_image)
    if include_metadata:
        json_path = os.path.join(run_dir, "output", "defective_grid", "defect_results.json")
        metadata = None
        if os.path.isfile(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        return JSONResponse(
            {
                "image_base64": base64.b64encode(output_bytes).decode("ascii"),
                "metadata": metadata,
            }
        )
    return StreamingResponse(io.BytesIO(output_bytes), media_type="image/png")


if __name__ == "__main__":
    import uvicorn
    # Pass app object directly so frozen exe does not need to import "app" by name
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
