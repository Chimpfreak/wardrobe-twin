/**
 * WardrobeTwin — Vercel Live Demo Client
 *
 * Uses a direct, zero-dependency Gradio 4.x REST/SSE client with `credentials: "omit"`
 * against https://yisol-idm-vton.hf.space.
 *
 * Why direct `credentials: "omit"` instead of `@gradio/client` defaults:
 * `@gradio/client` hardcodes `credentials: "include"` on preflighted requests, which
 * browsers reject on `OPTIONS /upload` and `OPTIONS /queue/join` when the upstream
 * Space does not return `Access-Control-Allow-Credentials: true` on preflight.
 * Using `credentials: "omit"` passes every browser CORS check cleanly with zero
 * Vercel serverless timeout limits and zero server photo storage.
 */

const SPACE_BASE = "https://yisol-idm-vton.hf.space";

// In-memory session state (cleared on reset or page unload)
const state = {
  catalog: [],
  pendingGarmentFile: null,
  personFile: null,
  selectedCatalogIndex: -1,
  tryonFnIndex: null,
  isRunning: false,
};

// DOM References
const consentBar = document.getElementById("consent-bar");
const consentCheckbox = document.getElementById("consent-checkbox");
const consentPill = document.getElementById("consent-pill");

const statusBanner = document.getElementById("status-banner");
const statusText = document.getElementById("status-text");

const garmentDropzone = document.getElementById("garment-dropzone");
const garmentFileInput = document.getElementById("garment-file-input");
const garmentUploadPreview = document.getElementById("garment-upload-preview");
const garmentTagInput = document.getElementById("garment-tag-input");
const rawCropCheckbox = document.getElementById("raw-crop-checkbox");
const addCatalogBtn = document.getElementById("add-catalog-btn");
const clearCatalogBtn = document.getElementById("clear-catalog-btn");
const catalogGallery = document.getElementById("catalog-gallery");
const catalogSelect = document.getElementById("catalog-select");
const catalogCount = document.getElementById("catalog-count");

const personDropzone = document.getElementById("person-dropzone");
const personFileInput = document.getElementById("person-file-input");
const personUploadPreview = document.getElementById("person-upload-preview");

const captionInput = document.getElementById("caption-input");
const stepsSlider = document.getElementById("steps-slider");
const stepsValue = document.getElementById("steps-value");
const seedInput = document.getElementById("seed-input");
const autocropCheckbox = document.getElementById("autocrop-checkbox");
const hfTokenInput = document.getElementById("hf-token-input");
const generateBtn = document.getElementById("generate-btn");

const progressWrap = document.getElementById("progress-wrap");
const progressLabel = document.getElementById("progress-label");
const progressTimer = document.getElementById("progress-timer");

const outputFrameBody = document.getElementById("output-frame-body");
const outputPreviewImg = document.getElementById("output-preview-img");
const maskFrameBody = document.getElementById("mask-frame-body");
const maskPreviewImg = document.getElementById("mask-preview-img");
const downloadOutputLink = document.getElementById("download-output-link");

const telemBackend = document.getElementById("telem-backend");
const telemLatency = document.getElementById("telem-latency");
const telemConfig = document.getElementById("telem-config");
const telemMask = document.getElementById("telem-mask");

function showStatus(message, tone = "info") {
  statusText.textContent = message;
  statusBanner.className = `status-banner visible ${tone}`;
}

function updateConsentUI(highlightError = false) {
  if (consentCheckbox.checked) {
    consentBar.classList.remove("consent-alert");
    consentBar.classList.add("consent-confirmed");
    consentPill.textContent = "Consent Confirmed";
  } else {
    consentBar.classList.remove("consent-confirmed");
    consentBar.classList.toggle("consent-alert", highlightError);
    consentPill.textContent = highlightError ? "Consent Blocked" : "Consent Required";
  }
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Resize huge phone camera photos (>1280px) cleanly before upload to keep classroom Wi-Fi fast.
 */
async function normalizeUploadBlob(fileOrBlob, maxDim = 1280) {
  const bitmap = await createImageBitmap(fileOrBlob);
  const { width: w, height: h } = bitmap;
  if (w <= maxDim && h <= maxDim && fileOrBlob.size <= 1_500_000) {
    bitmap.close();
    return fileOrBlob;
  }
  const scale = Math.min(1, maxDim / Math.max(w, h));
  const tw = Math.max(1, Math.round(w * scale));
  const th = Math.max(1, Math.round(h * scale));
  const canvas = document.createElement("canvas");
  canvas.width = tw;
  canvas.height = th;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0, tw, th);
  bitmap.close();
  return new Promise((resolve) => canvas.toBlob((blob) => resolve(blob), "image/jpeg", 0.92));
}

/**
 * Simulates Setting 1 Baseline perturbed raw crop (±24px shift + subtle neutral blurred clutter)
 * right in HTML5 Canvas so it faithfully matches prepare_data.py without RGB color-blob artifacts.
 */
async function createPerturbedRawCropBlob(file, indexSeed) {
  const bitmap = await createImageBitmap(file);
  const w = bitmap.width;
  const h = bitmap.height;
  const rng = mulberry32(42 * 10000 + indexSeed);
  const shiftPx = Math.min(24, Math.round(Math.min(w, h) * 0.05));
  const dx = Math.round((rng() * 2 - 1) * shiftPx);
  const dy = Math.round((rng() * 2 - 1) * shiftPx);

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");

  // Slight zoom + shift avoids exposing blank borders (mirrors edge-padded shift in prepare_data.py)
  const pad = Math.abs(shiftPx) + 2;
  ctx.drawImage(bitmap, dx - pad, dy - pad, w + pad * 2, h + pad * 2);

  // Fine neutral luminance haze (matches full-res RGB noise after GaussianBlur(radius=6),
  // which averages out to neutral ~128 gray rather than colorful coarse RGB blocks)
  const noiseCanvas = document.createElement("canvas");
  const nw = Math.min(w, 256);
  const nh = Math.min(h, 256);
  noiseCanvas.width = nw;
  noiseCanvas.height = nh;
  const nctx = noiseCanvas.getContext("2d");
  const imgData = nctx.createImageData(nw, nh);
  for (let i = 0; i < imgData.data.length; i += 4) {
    const v = Math.floor(110 + rng() * 45);
    imgData.data[i] = v;
    imgData.data[i + 1] = v;
    imgData.data[i + 2] = v;
    imgData.data[i + 3] = 255;
  }
  nctx.putImageData(imgData, 0, 0);

  ctx.save();
  ctx.globalAlpha = 0.22;
  ctx.filter = "blur(4px)";
  ctx.drawImage(noiseCanvas, 0, 0, w, h);
  ctx.restore();

  bitmap.close();
  return new Promise((resolve) => canvas.toBlob((blob) => resolve(blob), "image/png"));
}

function renderCatalog() {
  catalogCount.textContent = `${state.catalog.length} ${state.catalog.length === 1 ? "item" : "items"}`;
  catalogSelect.innerHTML = "";

  if (state.catalog.length === 0) {
    catalogGallery.innerHTML =
      '<div class="catalog-empty">No garments saved yet. Confirm consent and add an item above.</div>';
    const emptyOpt = document.createElement("option");
    emptyOpt.value = "";
    emptyOpt.textContent = "-- Select a catalog garment --";
    catalogSelect.appendChild(emptyOpt);
    state.selectedCatalogIndex = -1;
    return;
  }

  catalogGallery.innerHTML = "";
  state.catalog.forEach((entry, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${idx}: ${entry.tag}`;
    if (idx === state.selectedCatalogIndex) opt.selected = true;
    catalogSelect.appendChild(opt);

    const card = document.createElement("button");
    card.type = "button";
    card.className = `catalog-card${idx === state.selectedCatalogIndex ? " selected" : ""}`;
    card.setAttribute("aria-label", `Select ${entry.tag}`);
    card.innerHTML = `
      <img src="${entry.previewUrl}" alt="${entry.tag}" />
      <span class="catalog-card-tag">${entry.tag}</span>
    `;
    card.addEventListener("click", () => {
      state.selectedCatalogIndex = idx;
      renderCatalog();
    });
    catalogGallery.appendChild(card);
  });
}

function wireDropzone(dropzoneEl, fileInputEl, previewImgEl, onFileSelected) {
  const handleFile = (file) => {
    if (!file || !file.type.startsWith("image/")) {
      showStatus("Please select a valid image file (PNG, JPG, or WEBP).", "error");
      return;
    }
    const url = URL.createObjectURL(file);
    if (previewImgEl.dataset.blobUrl) {
      URL.revokeObjectURL(previewImgEl.dataset.blobUrl);
    }
    previewImgEl.src = url;
    previewImgEl.dataset.blobUrl = url;
    dropzoneEl.classList.add("has-image");
    onFileSelected(file);
  };

  fileInputEl.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzoneEl.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzoneEl.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzoneEl.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzoneEl.classList.remove("drag-over");
    });
  });

  dropzoneEl.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });
}

wireDropzone(garmentDropzone, garmentFileInput, garmentUploadPreview, (file) => {
  state.pendingGarmentFile = file;
  showStatus(`Loaded garment photo '${file.name}'. Click 'Add to Catalog' to save it in session memory.`, "info");
});

wireDropzone(personDropzone, personFileInput, personUploadPreview, (file) => {
  state.personFile = file;
  showStatus(`Loaded reference photo '${file.name}'. Ready to generate try-on preview.`, "info");
});

consentCheckbox.addEventListener("change", () => {
  updateConsentUI(false);
  if (consentCheckbox.checked) {
    showStatus("Consent confirmed. Session catalog uploads and try-on inference are unlocked.", "success");
  }
});

stepsSlider.addEventListener("input", () => {
  stepsValue.textContent = stepsSlider.value;
  telemConfig.textContent = `${stepsSlider.value} / ${seedInput.value || 42}`;
});

seedInput.addEventListener("input", () => {
  telemConfig.textContent = `${stepsSlider.value} / ${seedInput.value || 42}`;
});

catalogSelect.addEventListener("change", () => {
  state.selectedCatalogIndex = catalogSelect.value === "" ? -1 : Number(catalogSelect.value);
  renderCatalog();
});

addCatalogBtn.addEventListener("click", async () => {
  if (!consentCheckbox.checked) {
    updateConsentUI(true);
    showStatus("Rejected: Consent must be confirmed before adding an image to the session catalog.", "error");
    return;
  }
  if (!state.pendingGarmentFile) {
    showStatus("Please upload a garment or outfit crop image first.", "error");
    return;
  }

  let blobToStore = state.pendingGarmentFile;
  let tag = (garmentTagInput.value || "").trim() || `Item ${state.catalog.length + 1}`;
  const simulateRaw = rawCropCheckbox.checked;

  if (simulateRaw) {
    blobToStore = await createPerturbedRawCropBlob(state.pendingGarmentFile, state.catalog.length);
    if (!tag.toLowerCase().includes("(raw crop)")) {
      tag = `${tag} (raw crop)`;
    }
  }

  const previewUrl = URL.createObjectURL(blobToStore);
  state.catalog.push({
    tag,
    blob: blobToStore,
    previewUrl,
    isRawCrop: simulateRaw,
  });
  state.selectedCatalogIndex = state.catalog.length - 1;
  garmentTagInput.value = "";
  renderCatalog();
  showStatus(`Saved '${tag}' to in-memory session catalog (${state.catalog.length} item(s)).`, "success");
});

clearCatalogBtn.addEventListener("click", () => {
  state.catalog.forEach((entry) => URL.revokeObjectURL(entry.previewUrl));
  state.catalog = [];
  state.selectedCatalogIndex = -1;
  renderCatalog();
  showStatus("Cleared session catalog from browser memory.", "info");
});

/* ---------------- Direct Gradio 4.x CORS-Clean Client (credentials: "omit") ---------------- */

function buildAuthHeaders(token) {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function resolveTryonFnIndex(token) {
  if (state.tryonFnIndex !== null) {
    return state.tryonFnIndex;
  }
  const resp = await fetch(`${SPACE_BASE}/config`, {
    method: "GET",
    mode: "cors",
    credentials: "omit",
    headers: buildAuthHeaders(token),
  });
  if (!resp.ok) {
    throw new Error(`Could not connect to yisol/IDM-VTON Space (HTTP ${resp.status}).`);
  }
  const cfg = await resp.json();
  const idx = Array.isArray(cfg.dependencies)
    ? cfg.dependencies.findIndex((dep) => dep && dep.api_name === "tryon")
    : -1;
  state.tryonFnIndex = idx >= 0 ? idx : 2;
  return state.tryonFnIndex;
}

async function uploadImagesToSpace(personBlob, garmentBlob, token) {
  const form = new FormData();
  form.append("files", personBlob, "person.jpg");
  form.append("files", garmentBlob, "garment.jpg");

  const resp = await fetch(`${SPACE_BASE}/upload`, {
    method: "POST",
    mode: "cors",
    credentials: "omit",
    headers: buildAuthHeaders(token),
    body: form,
  });
  if (!resp.ok) {
    const errBody = await resp.text().catch(() => "");
    throw new Error(`Upload to IDM-VTON Space failed (HTTP ${resp.status}): ${errBody.slice(0, 160)}`);
  }
  const paths = await resp.json();
  if (!Array.isArray(paths) || paths.length < 2) {
    throw new Error("Unexpected upload response from IDM-VTON Space.");
  }
  return paths;
}

function resolveFileUrl(item) {
  if (!item) return null;
  if (typeof item === "string") {
    return item.startsWith("http") ? item : `${SPACE_BASE}/file=${item}`;
  }
  if (item.url) return item.url;
  if (item.path) return `${SPACE_BASE}/file=${item.path}`;
  return null;
}

async function runIdmVtonTryon({ personBlob, garmentBlob, caption, autoCrop, steps, seed, token, onProgress }) {
  onProgress("Connecting to yisol/IDM-VTON Space...");
  const fnIndex = await resolveTryonFnIndex(token);

  onProgress("Uploading garment & reference photos...");
  const [normPerson, normGarment] = await Promise.all([
    normalizeUploadBlob(personBlob),
    normalizeUploadBlob(garmentBlob),
  ]);
  const [personPath, garmentPath] = await uploadImagesToSpace(normPerson, normGarment, token);

  const sessionHash = Math.random().toString(36).slice(2, 13);
  const joinPayload = {
    data: [
      {
        background: { path: personPath, orig_name: "person.jpg", meta: { _type: "gradio.FileData" } },
        layers: [],
        composite: null,
      },
      { path: garmentPath, orig_name: "garment.jpg", meta: { _type: "gradio.FileData" } },
      caption,
      true,
      autoCrop,
      steps,
      seed,
    ],
    event_data: null,
    fn_index: fnIndex,
    trigger_id: null,
    session_hash: sessionHash,
  };

  onProgress("Joining A10G ZeroGPU queue...");
  const joinResp = await fetch(`${SPACE_BASE}/queue/join`, {
    method: "POST",
    mode: "cors",
    credentials: "omit",
    headers: {
      "Content-Type": "application/json",
      ...buildAuthHeaders(token),
    },
    body: JSON.stringify(joinPayload),
  });
  if (!joinResp.ok) {
    const errBody = await joinResp.text().catch(() => "");
    throw new Error(`Failed to join IDM-VTON queue (HTTP ${joinResp.status}): ${errBody.slice(0, 180)}`);
  }

  const sseResp = await fetch(
    `${SPACE_BASE}/queue/data?session_hash=${encodeURIComponent(sessionHash)}`,
    {
      method: "GET",
      mode: "cors",
      credentials: "omit",
      headers: {
        Accept: "text/event-stream",
        ...buildAuthHeaders(token),
      },
    }
  );
  if (!sseResp.ok || !sseResp.body) {
    throw new Error(`Could not open IDM-VTON result stream (HTTP ${sseResp.status}).`);
  }

  const reader = sseResp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith("data:")) continue;
        const jsonStr = line.slice(5).trim();
        if (!jsonStr) continue;

        let ev;
        try {
          ev = JSON.parse(jsonStr);
        } catch {
          continue;
        }

        if (ev.msg === "estimation") {
          const rank = typeof ev.rank === "number" ? ev.rank + 1 : 1;
          const total = ev.queue_size || rank;
          onProgress(`Queued on A10G ZeroGPU (position ${rank} of ${total})...`);
        } else if (ev.msg === "process_starts") {
          onProgress("Running SCHP auto-mask, DensePose & IDM-VTON on A10G GPU...");
        } else if (ev.msg === "process_completed") {
          if (!ev.success) {
            const msg = ev.output?.error || ev.title || "Remote IDM-VTON Space returned an error.";
            throw new Error(msg);
          }
          const outData = ev.output?.data || [];
          return {
            outputUrl: resolveFileUrl(outData[0]),
            maskUrl: resolveFileUrl(outData[1]),
          };
        } else if (ev.msg === "queue_full") {
          throw new Error("The public yisol/IDM-VTON ZeroGPU queue is currently full. Try again in a moment.");
        }
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }

  throw new Error("Connection closed before IDM-VTON returned an output image.");
}

generateBtn.addEventListener("click", async () => {
  if (state.isRunning) return;

  if (!consentCheckbox.checked) {
    updateConsentUI(true);
    showStatus("Consent not confirmed. Upload and try-on inference are blocked.", "error");
    return;
  }
  if (!state.personFile) {
    showStatus("Please upload a full-body reference photo before generating a preview.", "error");
    return;
  }
  if (state.selectedCatalogIndex < 0 || !state.catalog[state.selectedCatalogIndex]) {
    showStatus("Please add and select a garment from the Session Catalog first.", "error");
    return;
  }

  const entry = state.catalog[state.selectedCatalogIndex];
  const caption = (captionInput.value || "").trim() || "upper body garment";
  const steps = Math.max(20, Math.min(40, Number(stepsSlider.value) || 20));
  const seed = Number.isFinite(Number(seedInput.value)) ? Math.trunc(Number(seedInput.value)) : 42;
  const autoCrop = autocropCheckbox.checked;
  const token = (hfTokenInput.value || "").trim();

  state.isRunning = true;
  generateBtn.disabled = true;
  generateBtn.textContent = "Generating Try-On...";
  progressWrap.classList.add("active");
  progressLabel.textContent = "Connecting to yisol/IDM-VTON Space...";

  const t0 = performance.now();
  const timerId = window.setInterval(() => {
    progressTimer.textContent = `${((performance.now() - t0) / 1000).toFixed(1)}s`;
  }, 100);

  try {
    const { outputUrl, maskUrl } = await runIdmVtonTryon({
      personBlob: state.personFile,
      garmentBlob: entry.blob,
      caption,
      autoCrop,
      steps,
      seed,
      token,
      onProgress: (msg) => {
        progressLabel.textContent = msg;
      },
    });

    const elapsedSec = (performance.now() - t0) / 1000;
    if (!outputUrl) {
      throw new Error("IDM-VTON returned an empty output response.");
    }

    outputPreviewImg.src = outputUrl;
    outputFrameBody.classList.add("has-output");
    downloadOutputLink.href = outputUrl;
    downloadOutputLink.classList.add("visible");

    if (maskUrl) {
      maskPreviewImg.src = maskUrl;
      maskFrameBody.classList.add("has-output");
    }

    telemBackend.textContent = "IDM-VTON (A10G)";
    telemLatency.textContent = `${elapsedSec.toFixed(2)} s`;
    telemConfig.textContent = `${steps} / ${seed}`;
    telemMask.textContent = "Auto SCHP + DP";

    showStatus(
      `Generated preview for '${entry.tag}' (caption='${caption}', steps=${steps}, seed=${seed}) in ${elapsedSec.toFixed(2)}s.`,
      "success"
    );
  } catch (err) {
    const rawMsg = err?.message || String(err);
    if (rawMsg.toLowerCase().includes("quota")) {
      showStatus(
        `Hugging Face ZeroGPU free quota paused: ${rawMsg}. Paste a free HF_TOKEN in Advanced Settings or show your saved Checkpoint 1 pilot grids.`,
        "error"
      );
    } else {
      showStatus(`Try-on inference error: ${rawMsg}`, "error");
    }
  } finally {
    window.clearInterval(timerId);
    progressWrap.classList.remove("active");
    state.isRunning = false;
    generateBtn.disabled = false;
    generateBtn.textContent = "Generate Try-On Preview";
  }
});

// Initialize UI state
updateConsentUI(false);
renderCatalog();
