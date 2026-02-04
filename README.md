# Pool Image Processing Application

This elctron application includes:

- A **FastAPI backend** (`application/backend/`)
- A **custom HTML/JS frontend** (`application/frontend/`)
- An **Electron main process** (`application/electron/`)

---

## Quick Start (Electron App - Development)

### Prerequisites
- **Ubuntu** (or Linux) with GUI
- **Python 3.12+**
- **Node.js 22 via nvm**
- **Yarn 4**

### Start backend (development)
```bash
cd backend
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

### Start Electron app (development)
```bash
cd ..
source ~/.nvm/nvm.sh
nvm use 22

# If ELECTRON_RUN_AS_NODE is set in your environment, unset it:
env -u ELECTRON_RUN_AS_NODE ./node_modules/electron/dist/electron .
```

---

## API Endpoints (FastAPI)

**Base prefix:** `/api/processing-server`

### Health
```
GET /api/processing-server/health
```
Returns `{"ok": true}`

### Available transforms
```
GET /api/processing-server/transforms
```
Returns a list of transform IDs and names.

### Apply transform (JSON)
```
POST /api/processing-server/transform
Content-Type: application/json

{
  "imageUrl": "data:image/png;base64,...",
  "transformId": "ai_rgb_tblblue",
  "maskJson": { ... } // optional
}
```
Response:
```json
{
  "id": "ai_rgb_tblblue",
  "name": "AI RGB",
  "url": "http://localhost:8000/api/processing-server/processed/...",
  "pathname": "processed/...",
  "contentType": "image/png"
}
```

### Legacy upload endpoint
```
POST /infer
Form fields:
  image: file
  image_type: tblblue|tblred|tblgreen|tbcopenedblue|tbcclosedblue
  approach: ai|non_ai
  ai_mode: grid|rgb
  include_metadata: true|false
  mask_json: (optional JSON string)
```

---

## Electron App Structure

```
application/
  backend/        # FastAPI backend (copied from api_service)
  frontend/       # HTML/CSS/JS app (replaces Streamlit)
  electron/       # Electron main process
  assets/         # App icon
  dist/           # Build outputs (AppImage, etc.)
```

---

## Build Distributable Binaries

### Bundle backend (required first)
```bash
cd .
yarn run pack-backend
```

This uses PyInstaller to bundle the backend:
```
application/backend/dist/api-server
```

---

## Windows installer: lessons learned

How to build a **single installer** that starts both the FastAPI backend and the Electron UI on the end user’s PC (no Python or Node installed there).

### What you get

- **One installer exe:** `dist/Pool Image Processing Setup 1.0.0.exe`. The user runs it once to install; launching the app then starts the backend server and the UI automatically.

### Build machine requirements (your PC)

| Requirement | Purpose |
|-------------|---------|
| **Python 3** (e.g. 3.12+) | Run and bundle the FastAPI backend with PyInstaller. |
| **Node.js** | Run Electron and electron-builder. |
| **Yarn** (or npm) | Install deps and run build scripts. |
| **PyInstaller** | `pip install pyinstaller` — bundles backend into `api-server.exe`. |
| **electron-builder** | Bundled via `yarn` / `npm` — builds the Windows app and NSIS installer. |

No Visual C++ or special SDK is required on the **build** machine for the app to build.

### End user / friend’s PC (what they need)

| Requirement | When |
|-------------|------|
| **Microsoft Visual C++ Redistributable (x64)** | **Only if** the app window opens but the API stays “disconnected” (backend fails to start). PyTorch in the bundled backend needs the VC++ runtime. One-time install: [vc_redist.x64.exe](https://aka.ms/vs/17/release/vc_redist.x64.exe). |
| **Python / Node** | **Not** required. Both are bundled inside the installer. |

So: **run the installer, then launch the app.** Install VC++ Redistributable only if the server doesn’t start.

### Backend (PyInstaller) — lessons learned

1. **Start the server from the exe**  
   In `backend/app.py`, add an entry point so the frozen exe runs Uvicorn:
   ```python
   if __name__ == "__main__":
       import uvicorn
       uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
   ```
   Use **`uvicorn.run(app, ...)`** (the app object), not `uvicorn.run("app:app", ...)`. In the frozen exe, importing by name `"app"` can fail; passing `app` works.

2. **Include all data the backend needs**  
   In `backend/api-server.spec`, list every folder the app reads at runtime in `datas`, e.g.:
   ```python
   datas=[('ai', 'ai'), ('non_ai', 'non_ai'), ('data', 'data'), ('Models', 'Models'), ('json_masks', 'json_masks')],
   ```
   If `Models` (or others) are missing, add them and put the folders under `backend/` so the spec paths are correct.

3. **Hidden imports**  
   If the backend imports something only at runtime (e.g. `matplotlib`), PyInstaller may omit it. Add it to `hiddenimports` in the spec:
   ```python
   hiddenimports=['matplotlib', 'matplotlib.pyplot'],
   ```

4. **Clean one-folder build**  
   To avoid “output directory not empty” errors, run:
   ```bash
   cd backend
   python -m PyInstaller api-server.spec -y
   ```

### Electron / installer — lessons learned

1. **How the server gets started**  
   The Electron main process (`electron/main.js`) starts the backend by spawning the bundled exe. When packaged, it looks for:
   - **Windows:** `resources/backend/api-server.exe`
   - So `package.json` must copy the PyInstaller output there, e.g.:
     ```json
     "extraResources": [{ "from": "backend/dist/api-server", "to": "backend" }]
     ```

2. **Code signing / symlink errors on Windows**  
   If electron-builder fails with “Cannot create symbolic link” when unpacking code-sign tools, disable signing for the build:
   ```json
   "win": { "target": "nsis", "signAndEditExecutable": false }
   ```
   You get an unsigned installer; the app still runs. For a signed installer you’d need a cert and possibly Developer Mode (symlinks) or a different build environment.

3. **NSIS vs “dir”**  
   - `"target": "nsis"` → single installer exe (`Pool Image Processing Setup 1.0.0.exe`). Best for giving the app to someone else.
   - `"target": "dir"` → unpacked app in `dist/win-unpacked/` (no installer). Useful for testing.

4. **Icon on Windows**  
   Using a single `icon` (e.g. SVG) for all platforms can make the Windows build fail when converting the icon. So far we’ve left the Windows build to use the default Electron icon; you can later add a Windows-specific `.ico` in `win.icon` if needed.

### Full clean Windows rebuild (summary)

```bash
# 1. Clean and rebuild backend (from repo root)
rm -rf dist backend/dist backend/build
cd backend
pip install -r requirements.txt pyinstaller
python -m PyInstaller api-server.spec -y
cd ..

# 2. Build installer
yarn install
yarn build:win
```

Output: **`dist/Pool Image Processing Setup 1.0.0.exe`**. Give that to your friend; they run it, install, then launch “Pool Image Processing”. Install VC++ Redistributable only if the server doesn’t start.

---

### Build Linux AppImage
```bash
cd .
yarn build:linux
```

Output:
```
dist/Pool Image Processing-1.0.0.AppImage
```

Run:
```bash
chmod +x "dist/Pool Image Processing-1.0.0.AppImage"
./"dist/Pool Image Processing-1.0.0.AppImage"
```

### Build Windows
```bash
cd .
yarn build:win
```

**Windows build notes**
- Build Windows binaries on a **Windows machine** for best results.
- You must also run `yarn run pack-backend` on Windows to generate a Windows-compatible backend executable.
- Output will be placed under `dist/` (typically an `.exe` or `nsis` installer).

**If the app starts but the backend/server does not** (window opens but API stays disconnected):
- The bundled backend (PyTorch) needs the **Microsoft Visual C++ Redistributable**.
- Install the x64 version: [vc_redist.x64.exe](https://aka.ms/vs/17/release/vc_redist.x64.exe), then restart the app.

### Build macOS
```bash
cd .
yarn build:mac
```

---

## Development Tips

### Node/Yarn setup
```bash
source ~/.nvm/nvm.sh
nvm use 22
yarn install
```

If install fails due to lockfile issues:
```bash
yarn install --mode update-lockfile
```

If Electron fails to launch because of an environment variable:
```bash
env -u ELECTRON_RUN_AS_NODE ./node_modules/electron/dist/electron .
```

### Backend port is in use
```bash
ss -ltnp | awk '/:8000/'
```

### CORS issues
The Electron backend uses:
```python
allow_origins=["*"]
```
to avoid CORS issues when loading the frontend locally.

---

## Transform IDs

From `GET /api/processing-server/transforms`:

- `ai_grid_tblblue`
- `ai_rgb_tblblue`
- `non_ai_tblblue`
- `non_ai_tblred`
- `non_ai_tblgreen`
- `non_ai_tbcopenedblue`
- `non_ai_tbcclosedblue`

---

## Required assets (models)

The backend expects model weights in:
```
backend/Models/
```

(e.g. `model_grid.pt`, `model_rgb.pt`). They may be committed in the repo or copied in before running the AI transforms.

---

## Notes

- The Electron frontend expects the backend at `http://localhost:8000`.
- The FastAPI backend writes processed images into `output/processed` and serves them under `/api/processing-server/processed/...`.
- For AI GRID, the API requires `maskJson`.
- For AI RGB, mask JSON is optional.
