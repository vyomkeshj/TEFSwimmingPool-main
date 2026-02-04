const API_BASE = 'http://localhost:8000/api/processing-server';

// State
let tabs = [{ id: 1, name: 'Workspace 1' }];
let activeTabId = 1;
let tabCounter = 1;
let tabData = {}; // { tabId: { image, results, selectedTransforms, ... } }
let transforms = [];
let maskFiles = [];
let apiConnected = false;

// Initialize
document.addEventListener('DOMContentLoaded', async () => {
  await checkApiConnection();
  await fetchTransforms();
  await fetchMaskFiles();
  renderTabs();
  renderTabContent();
  
  document.getElementById('add-tab-btn').addEventListener('click', addTab);
  
  // Initialize scroll-based scrollbar tinting
  initScrollTint();
});

// Scroll-based scrollbar color tinting
function initScrollTint() {
  document.body.setAttribute('data-scroll-glow', 'true');
  let scrollTimeout;
  
  const updateScrollTint = () => {
    const scrollTop = window.scrollY || document.documentElement.scrollTop;
    const docHeight = document.documentElement.scrollHeight - window.innerHeight;
    const scrollPercent = docHeight > 0 ? (scrollTop / docHeight) * 100 : 0;
    
    // Remove all scroll classes
    document.body.classList.remove(
      'scroll-0', 'scroll-10', 'scroll-20', 'scroll-30', 'scroll-40',
      'scroll-50', 'scroll-60', 'scroll-70', 'scroll-80', 'scroll-90', 'scroll-100'
    );
    
    // Add appropriate class based on scroll position
    const tier = Math.min(100, Math.floor(scrollPercent / 10) * 10);
    document.body.classList.add(`scroll-${tier}`);
    
    // Update CSS custom property for smooth gradient interpolation
    document.documentElement.style.setProperty('--scroll-progress', `${scrollPercent}%`);
    
    // Add scrolling class for glow animation
    document.body.classList.add('is-scrolling');
    clearTimeout(scrollTimeout);
    scrollTimeout = setTimeout(() => {
      document.body.classList.remove('is-scrolling');
    }, 150);
  };
  
  window.addEventListener('scroll', updateScrollTint, { passive: true });
  updateScrollTint(); // Initial call
}

async function checkApiConnection(retryCount = 0) {
  const statusEl = document.getElementById('api-status');
  try {
    const resp = await fetch(`${API_BASE}/transforms`, { method: 'GET' });
    apiConnected = resp.ok;
  } catch (e) {
    apiConnected = false;
  }
  
  updateApiStatus();
  
  // Retry a few times if disconnected (backend might still be starting)
  if (!apiConnected && retryCount < 5) {
    setTimeout(() => checkApiConnection(retryCount + 1), 2000);
  }
}

function updateApiStatus() {
  const statusEl = document.getElementById('api-status');
  if (statusEl) {
    if (apiConnected) {
      statusEl.innerHTML = '<span class="status-dot"></span><span>API Connected</span>';
      statusEl.style.background = 'var(--success-bg)';
      statusEl.style.borderColor = 'rgba(0, 214, 143, 0.2)';
      statusEl.style.color = 'var(--success)';
    } else {
      statusEl.innerHTML = '<span class="status-dot" style="background: var(--error); animation: none;"></span><span>API Disconnected</span>';
      statusEl.style.background = 'var(--error-bg)';
      statusEl.style.borderColor = 'rgba(255, 92, 108, 0.2)';
      statusEl.style.color = 'var(--error)';
    }
  }
}

async function fetchTransforms() {
  try {
    const resp = await fetch(`${API_BASE}/transforms`);
    const data = await resp.json();
    transforms = data.transforms || [];
    // API responded successfully
    if (!apiConnected) {
      apiConnected = true;
      updateApiStatus();
    }
  } catch (e) {
    console.error('Failed to fetch transforms:', e);
    transforms = [
      { id: 'ai_grid_tblblue', name: 'AI GRID' },
      { id: 'ai_rgb_tblblue', name: 'AI RGB' },
      { id: 'non_ai_tblblue', name: 'Non-AI TBL Blue' },
      { id: 'non_ai_tblred', name: 'Non-AI TBL Red' },
      { id: 'non_ai_tblgreen', name: 'Non-AI TBL Green' },
      { id: 'non_ai_tbcopenedblue', name: 'Non-AI TBC Opened Blue' },
      { id: 'non_ai_tbcclosedblue', name: 'Non-AI TBC Closed Blue' },
    ];
  }
}

async function fetchMaskFiles() {
  try {
    const resp = await fetch(`${API_BASE}/masks`);
    const data = await resp.json();
    maskFiles = data.masks || [];
  } catch (e) {
    console.error('Failed to fetch mask files:', e);
    maskFiles = [];
  }
}

function getTabData(tabId) {
  if (!tabData[tabId]) {
    tabData[tabId] = {
      imageData: null,
      imageName: null,
      imageSize: null,
      results: [],
      selectedTransforms: transforms.map(t => t.id),
      showMetadata: false,
      maskChoice: 'None',
      isProcessing: false,
      processingIndex: 0,
    };
  }
  return tabData[tabId];
}

function addTab() {
  tabCounter++;
  const newTab = { id: tabCounter, name: `Workspace ${tabCounter}` };
  tabs.push(newTab);
  activeTabId = tabCounter;
  renderTabs();
  renderTabContent();
}

function closeTab(tabId) {
  if (tabs.length <= 1) return;
  tabs = tabs.filter(t => t.id !== tabId);
  delete tabData[tabId];
  if (activeTabId === tabId) {
    activeTabId = tabs[0].id;
  }
  renderTabs();
  renderTabContent();
}

function switchTab(tabId) {
  activeTabId = tabId;
  renderTabs();
  renderTabContent();
}

function renderTabs() {
  const container = document.getElementById('tabs-container');
  container.innerHTML = tabs.map(tab => `
    <button class="tab-btn ${tab.id === activeTabId ? 'active' : ''}" data-id="${tab.id}">
      <span>📁</span>
      ${escapeHtml(tab.name)}
      ${tabs.length > 1 ? `<span class="close" data-close="${tab.id}">✕</span>` : ''}
    </button>
  `).join('');
  
  container.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      if (e.target.classList.contains('close')) {
        closeTab(parseInt(e.target.dataset.close));
      } else {
        switchTab(parseInt(btn.dataset.id));
      }
    });
  });
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function isAiTransform(id) {
  return id.startsWith('ai_');
}

function getTransformType(id) {
  return isAiTransform(id) ? 'AI' : 'Non-AI';
}

function renderTabContent() {
  const data = getTabData(activeTabId);
  const activeTab = tabs.find(t => t.id === activeTabId) || { name: `Workspace ${activeTabId}` };
  const container = document.getElementById('tab-content');
  
  const hasAiGrid = data.selectedTransforms.includes('ai_grid_tblblue');
  const aiTransforms = transforms.filter(t => isAiTransform(t.id));
  const nonAiTransforms = transforms.filter(t => !isAiTransform(t.id));
  const successCount = data.results.filter(r => r.ok).length;
  const errorCount = data.results.filter(r => !r.ok).length;
  
  container.innerHTML = `
    <div class="tab-header">
      <input id="tab-name-input" class="tab-name-input tab-name-title" type="text" 
             value="${escapeHtml(activeTab.name)}" maxlength="32" placeholder="Workspace name..." />
      <button class="close-tab-btn" ${tabs.length <= 1 ? 'disabled' : ''}>
        ✕ Close Workspace
      </button>
    </div>
    
    <div class="main-layout">
      <div class="upload-section section-card">
        <div class="section-header">
          <div class="section-icon">🖼️</div>
          <h3>Source Image</h3>
        </div>
        
        <div class="drop-zone ${data.imageData ? 'has-image' : ''}" id="drop-zone">
          <input type="file" id="file-input" accept="image/png,image/jpeg,image/webp">
          ${data.imageData ? `
            <img src="${data.imageData}" class="preview-image" alt="Preview">
            <div class="drop-zone-overlay">
              <span>📤</span>
              <span>Drop to replace</span>
            </div>
            <div class="image-info">
              <div class="image-info-item">
                <span>📄</span>
                <span>${escapeHtml(data.imageName || 'Image')}</span>
              </div>
              ${data.imageSize ? `
                <div class="image-info-item">
                  <span>📐</span>
                  <span>${data.imageSize}</span>
                </div>
              ` : ''}
            </div>
          ` : `
            <div class="drop-zone-icon">📤</div>
            <p class="drop-zone-text">Drop an image here</p>
            <p class="drop-zone-hint">or click to browse • PNG, JPEG, WebP</p>
          `}
        </div>
      </div>
      
      <div class="transforms-section section-card">
        <div class="section-header">
          <div class="section-icon">⚡</div>
          <h3>Transforms</h3>
        </div>
        
        <div class="transform-actions">
          <button class="action-btn" id="select-all-btn">Select All</button>
          <button class="action-btn" id="select-none-btn">Select None</button>
          <button class="action-btn" id="select-ai-btn">AI Only</button>
          <button class="action-btn" id="select-nonai-btn">Non-AI Only</button>
        </div>
        
        <div class="transform-columns">
          ${aiTransforms.length > 0 ? `
            <div class="transform-group">
              <div class="transform-group-label">
                <span>AI Transforms</span>
                <span class="badge">${aiTransforms.length}</span>
              </div>
              <div class="transform-checkboxes">
                ${aiTransforms.map(t => renderTransformCheckbox(t, data)).join('')}
              </div>
            </div>
          ` : ''}
          
          ${nonAiTransforms.length > 0 ? `
            <div class="transform-group">
              <div class="transform-group-label">
                <span>Non-AI Transforms</span>
                <span class="badge">${nonAiTransforms.length}</span>
              </div>
              <div class="transform-checkboxes">
                ${nonAiTransforms.map(t => renderTransformCheckbox(t, data)).join('')}
              </div>
            </div>
          ` : ''}
        </div>
        
        ${hasAiGrid ? `
          <div class="mask-section">
            <label>🎭 AI GRID Mask Source</label>
            <select id="mask-select">
              <option value="None">None (no mask)</option>
              ${maskFiles.map(f => `<option value="${f}" ${data.maskChoice === f ? 'selected' : ''}>${f}</option>`).join('')}
            </select>
          </div>
        ` : ''}
        
        <button class="apply-btn" id="apply-btn" ${!data.imageData || data.isProcessing ? 'disabled' : ''}>
          ${data.isProcessing ? `
            <span class="spinner"></span>
            Processing ${data.processingIndex}/${data.selectedTransforms.length}...
          ` : `
            <span class="btn-icon">▶</span>
            Apply ${data.selectedTransforms.length} Transform${data.selectedTransforms.length !== 1 ? 's' : ''}
          `}
        </button>
        
        <div class="toggle-row">
          <label class="toggle-switch">
            <input type="checkbox" id="show-metadata" ${data.showMetadata ? 'checked' : ''}>
            <span class="toggle-slider"></span>
          </label>
          <span>Show API response payloads</span>
        </div>
      </div>
    </div>
    
    ${!data.imageData ? `
      <div class="info-msg">
        <span>ℹ️</span>
        <span>Upload an image to get started. Drag and drop or click the upload area above.</span>
      </div>
    ` : ''}
    
    ${data.imageData && data.selectedTransforms.length === 0 ? `
      <div class="warning-msg">
        <span>⚠️</span>
        <span>Select at least one transform to apply to your image.</span>
      </div>
    ` : ''}
    
    ${data.results.length > 0 ? `
      <div class="results-section">
        <div class="results-header">
          <h3>
            <span>📊</span>
            Results
            <span class="results-count">${data.results.length} transforms</span>
          </h3>
          <div class="results-actions">
            ${successCount > 0 ? `<span style="color: var(--success); font-size: 0.85rem;">✓ ${successCount} passed</span>` : ''}
            ${errorCount > 0 ? `<span style="color: var(--error); font-size: 0.85rem; margin-left: 12px;">✗ ${errorCount} failed</span>` : ''}
          </div>
        </div>
        <div class="results-grid">
          ${data.results.map((r, idx) => renderResultCard(r, idx, data)).join('')}
        </div>
      </div>
    ` : (data.imageData && data.selectedTransforms.length > 0 && !data.isProcessing ? `
      <div class="info-msg">
        <span>💡</span>
        <span>Ready to process. Click "Apply Transforms" to run the selected transforms on your image.</span>
      </div>
    ` : '')}
  `;
  
  // Event listeners
  setupEventListeners(data, activeTab);
}

function renderTransformCheckbox(t, data) {
  const isChecked = data.selectedTransforms.includes(t.id);
  
  return `
    <label class="transform-checkbox ${isChecked ? 'checked' : ''}">
      <input type="checkbox" value="${t.id}" ${isChecked ? 'checked' : ''}>
      <span class="transform-name">${t.name}</span>
    </label>
  `;
}

function renderResultCard(result, idx, data) {
  const transform = transforms.find(t => t.id === result.transformId);
  const name = transform?.name || result.transformId;
  const isSuccess = result.ok;
  const isAi = isAiTransform(result.transformId);
  
  return `
    <div class="result-card ${isSuccess ? 'success' : 'error'}">
      <div class="result-header">
        <div class="result-header-left">
          <span class="status-icon ${isSuccess ? 'success' : 'error'}">${isSuccess ? '✓' : '✗'}</span>
          <h4>${name}</h4>
          <span class="transform-type ${isAi ? 'ai' : ''}" style="margin-left: 8px;">${isAi ? 'AI' : 'Non-AI'}</span>
        </div>
        <span class="toggle">▼</span>
      </div>
      <div class="result-body">
        ${isSuccess ? `
          <img src="${result.data.url}" alt="${name}" class="previewable" 
               data-preview-src="${result.data.url}" data-preview-title="${name}">
          ${data.showMetadata ? `<pre>${JSON.stringify(result.data, null, 2)}</pre>` : ''}
        ` : `
          <div class="error-msg">⚠️ Transform failed to process</div>
          <pre>${JSON.stringify(result.error, null, 2)}</pre>
        `}
      </div>
    </div>
  `;
}

function setupEventListeners(data, activeTab) {
  const dropZone = document.getElementById('drop-zone');
  const fileInput = document.getElementById('file-input');
  
  dropZone.addEventListener('click', () => fileInput.click());
  dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener('change', (e) => handleFile(e.target.files[0]));
  
  // Transform checkboxes
  document.querySelectorAll('.transform-checkbox input').forEach(cb => {
    cb.addEventListener('change', () => {
      const data = getTabData(activeTabId);
      if (cb.checked) {
        data.selectedTransforms.push(cb.value);
      } else {
        data.selectedTransforms = data.selectedTransforms.filter(t => t !== cb.value);
      }
      renderTabContent();
    });
  });
  
  // Quick actions
  document.getElementById('select-all-btn')?.addEventListener('click', () => {
    const data = getTabData(activeTabId);
    data.selectedTransforms = transforms.map(t => t.id);
    renderTabContent();
  });
  
  document.getElementById('select-none-btn')?.addEventListener('click', () => {
    const data = getTabData(activeTabId);
    data.selectedTransforms = [];
    renderTabContent();
  });
  
  document.getElementById('select-ai-btn')?.addEventListener('click', () => {
    const data = getTabData(activeTabId);
    data.selectedTransforms = transforms.filter(t => isAiTransform(t.id)).map(t => t.id);
    renderTabContent();
  });
  
  document.getElementById('select-nonai-btn')?.addEventListener('click', () => {
    const data = getTabData(activeTabId);
    data.selectedTransforms = transforms.filter(t => !isAiTransform(t.id)).map(t => t.id);
    renderTabContent();
  });
  
  document.getElementById('apply-btn')?.addEventListener('click', applyTransforms);
  document.getElementById('show-metadata')?.addEventListener('change', (e) => {
    getTabData(activeTabId).showMetadata = e.target.checked;
    renderTabContent();
  });
  document.getElementById('mask-select')?.addEventListener('change', (e) => {
    getTabData(activeTabId).maskChoice = e.target.value;
  });
  
  document.querySelector('.close-tab-btn')?.addEventListener('click', () => closeTab(activeTabId));

  const tabNameInput = document.getElementById('tab-name-input');
  tabNameInput?.addEventListener('input', (e) => {
    const nextName = e.target.value.trim() || `Workspace ${activeTabId}`;
    const tab = tabs.find(t => t.id === activeTabId);
    if (tab) {
      tab.name = nextName;
      renderTabs();
    }
  });
  
  // Result card toggles
  document.querySelectorAll('.result-header').forEach(header => {
    header.addEventListener('click', () => {
      header.classList.toggle('collapsed');
      header.nextElementSibling.classList.toggle('hidden');
    });
  });

  // Image preview modal
  document.querySelectorAll('img.previewable').forEach(img => {
    img.addEventListener('click', () => {
      const title = img.dataset.previewTitle || '';
      openImageModal(img.dataset.previewSrc || img.src, title);
    });
  });
}

function handleFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    const data = getTabData(activeTabId);
    data.imageData = e.target.result;
    data.imageName = file.name;
    data.results = [];
    
    // Get image dimensions
    const img = new Image();
    img.onload = () => {
      data.imageSize = `${img.width} × ${img.height}`;
      renderTabContent();
    };
    img.src = e.target.result;
  };
  reader.readAsDataURL(file);
}

async function applyTransforms() {
  const data = getTabData(activeTabId);
  if (!data.imageData || data.selectedTransforms.length === 0) return;
  
  data.isProcessing = true;
  data.processingIndex = 0;
  data.results = [];
  renderTabContent();
  
  const results = [];
  
  for (let i = 0; i < data.selectedTransforms.length; i++) {
    const transformId = data.selectedTransforms[i];
    data.processingIndex = i + 1;
    
    // Update UI to show progress
    const applyBtn = document.getElementById('apply-btn');
    if (applyBtn) {
      applyBtn.innerHTML = `<span class="spinner"></span> Processing ${i + 1}/${data.selectedTransforms.length}...`;
    }
    
    try {
      const payload = {
        imageUrl: data.imageData,
        transformId: transformId,
      };
      
      // Add mask for AI GRID if selected
      if (transformId === 'ai_grid_tblblue' && data.maskChoice !== 'None') {
        try {
          const maskResp = await fetch(`${API_BASE}/masks/${encodeURIComponent(data.maskChoice)}`);
          if (maskResp.ok) {
            payload.maskJson = await maskResp.json();
          }
        } catch (err) {
          console.error('Failed to load mask JSON:', err);
        }
      }
      
      const resp = await fetch(`${API_BASE}/transform`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      
      if (resp.ok) {
        const respData = await resp.json();
        results.push({ transformId, ok: true, data: respData });
        // Mark API as connected on successful response
        if (!apiConnected) {
          apiConnected = true;
          updateApiStatus();
        }
      } else {
        const error = await resp.json().catch(() => ({ error: resp.statusText }));
        results.push({ transformId, ok: false, error });
      }
    } catch (e) {
      results.push({ transformId, ok: false, error: { error: e.message } });
    }
  }
  
  data.results = results;
  data.isProcessing = false;
  renderTabContent();
}

// Image modal logic
let modalScale = 1;
let modalOffsetX = 0;
let modalOffsetY = 0;
let isDragging = false;
let dragStartX = 0;
let dragStartY = 0;

function openImageModal(src, title = '') {
  const modal = document.getElementById('image-modal');
  const img = document.getElementById('image-modal-img');
  const viewport = document.getElementById('image-modal-viewport');
  const closeBtn = document.getElementById('image-modal-close');
  const titleEl = document.getElementById('image-modal-title');

  modalScale = 1;
  modalOffsetX = 0;
  modalOffsetY = 0;
  img.src = src;
  if (titleEl) titleEl.textContent = title;
  updateModalTransform();

  modal.classList.remove('hidden');

  const onBackdropClick = (e) => {
    if (e.target.classList.contains('image-modal-backdrop')) {
      closeImageModal();
    }
  };

  const onKeyDown = (e) => {
    if (e.key === 'Escape') closeImageModal();
    if (e.key === '0') { modalScale = 1; modalOffsetX = 0; modalOffsetY = 0; updateModalTransform(); }
    if (e.key === '+' || e.key === '=') { modalScale = Math.min(5, modalScale + 0.25); updateModalTransform(); }
    if (e.key === '-') { modalScale = Math.max(0.2, modalScale - 0.25); updateModalTransform(); }
  };

  const onWheel = (e) => {
    e.preventDefault();
    const delta = Math.sign(e.deltaY) * -0.15;
    modalScale = Math.min(5, Math.max(0.2, modalScale + delta));
    updateModalTransform();
  };

  const onMouseDown = (e) => {
    isDragging = true;
    dragStartX = e.clientX - modalOffsetX;
    dragStartY = e.clientY - modalOffsetY;
    viewport.classList.add('dragging');
  };

  const onMouseMove = (e) => {
    if (!isDragging) return;
    modalOffsetX = e.clientX - dragStartX;
    modalOffsetY = e.clientY - dragStartY;
    updateModalTransform();
  };

  const onMouseUp = () => {
    isDragging = false;
    viewport.classList.remove('dragging');
  };

  modal.addEventListener('click', onBackdropClick);
  closeBtn.addEventListener('click', closeImageModal);
  window.addEventListener('keydown', onKeyDown);
  viewport.addEventListener('wheel', onWheel, { passive: false });
  viewport.addEventListener('mousedown', onMouseDown);
  window.addEventListener('mousemove', onMouseMove);
  window.addEventListener('mouseup', onMouseUp);

  function closeImageModal() {
    modal.classList.add('hidden');
    modal.removeEventListener('click', onBackdropClick);
    closeBtn.removeEventListener('click', closeImageModal);
    window.removeEventListener('keydown', onKeyDown);
    viewport.removeEventListener('wheel', onWheel);
    viewport.removeEventListener('mousedown', onMouseDown);
    window.removeEventListener('mousemove', onMouseMove);
    window.removeEventListener('mouseup', onMouseUp);
  }
}

function updateModalTransform() {
  const img = document.getElementById('image-modal-img');
  if (!img) return;
  img.style.transform = `translate(-50%, -50%) translate(${modalOffsetX}px, ${modalOffsetY}px) scale(${modalScale})`;
}
