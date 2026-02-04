const electron = require('electron');
const { app, BrowserWindow } = electron;
const path = require('path');
const { spawn } = require('child_process');

let mainWindow;
let backendProcess;

// Reduce GPU init errors in headless/VM environments
if (app && app.commandLine) {
  app.commandLine.appendSwitch('disable-gpu');
  app.commandLine.appendSwitch('disable-software-rasterizer');
}

function getBackendPath() {
  // Check if packaged (only available after app is ready)
  const isPackaged = app && app.isPackaged;
  if (!isPackaged) {
    // Development: run Python directly
    return null;
  }
  // Production: use bundled executable
  const resourcePath = process.resourcesPath;
  if (process.platform === 'win32') {
    return path.join(resourcePath, 'backend', 'api-server.exe');
  }
  return path.join(resourcePath, 'backend', 'api-server');
}

function startBackend() {
  return new Promise((resolve, reject) => {
    const backendPath = getBackendPath();
    
    if (!backendPath) {
      // Development mode - assume backend is running separately
      console.log('Development mode: expecting backend at http://localhost:8000');
      resolve();
      return;
    }

    console.log('Starting backend:', backendPath);
    backendProcess = spawn(backendPath, [], {
      stdio: ['pipe', 'pipe', 'pipe'],
    });

    backendProcess.stdout.on('data', (data) => {
      console.log(`Backend: ${data}`);
      if (data.toString().includes('Uvicorn running')) {
        resolve();
      }
    });

    backendProcess.stderr.on('data', (data) => {
      console.error(`Backend error: ${data}`);
    });

    backendProcess.on('error', (err) => {
      console.error('Failed to start backend:', err);
      reject(err);
    });

    // Give backend time to start
    setTimeout(resolve, 3000);
  });
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1400,
    height: 900,
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
    },
    title: 'Pool Image Processing',
  });

  mainWindow.loadFile(path.join(__dirname, '..', 'frontend', 'index.html'));

  if (!app.isPackaged) {
    mainWindow.webContents.openDevTools();
  }

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

app.whenReady().then(async () => {
  try {
    await startBackend();
  } catch (err) {
    console.error('Backend startup failed:', err);
  }
  createWindow();
});

app.on('window-all-closed', () => {
  if (backendProcess) {
    backendProcess.kill();
  }
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

app.on('activate', () => {
  if (mainWindow === null) {
    createWindow();
  }
});

app.on('quit', () => {
  if (backendProcess) {
    backendProcess.kill();
  }
});
