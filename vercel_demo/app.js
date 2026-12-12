/**
 * WardrobeTwin — Vercel Live Demo Client
 *
 * Multi-backend IDM-VTON runner:
 * - Auto Failover: tries official yisol/IDM-VTON, then automatically fails over to
 *   verified IDM-VTON mirror Nymbo/Virtual-Try-On if quota/queue blocks the primary Space.
 * - Custom HF Space URL: paste any running IDM-VTON Space URL or `owner/space-name`.
 * - Replicate API (`cuuupid/idm-vton`): dedicated GPU with zero queue via `/api/replicate`.
 *
 * Uses direct Gradio 4.x REST/SSE with `credentials: "omit"` for clean browser CORS.
 */

const HF_SPACES = {
  yisol: { label: "yisol/IDM-VTON", base: "https://yisol-idm-vton.hf.space" },
  nymbo: { label: "Nymbo/IDM-VTON", base: "https://nymbo-virtual-try-on.hf.space" },
};

// In-memory session state (cleared on reset or page unload)
const state = {
  catalog: [],
  pendingGarmentFile: null,
  personFile: null,
  selectedCatalogIndex: -1,
  fnIndexCache: {},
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

const backendSelect = document.getElementById("backend-select");
const customSpaceGroup = document.getElementById("custom-space-group");
const customSpaceUrlInput = document.getElementById("custom-space-url-input");
const replicateTokenGroup = document.getElementById("replicate-token-group");
const replicateTokenInput = document.getElementById("replicate-token-input");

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

function updateBackendFields() {
  const mode = backendSelect.value;
  customSpaceGroup.style.display = mode === "custom_hf" ? "block" : "none";
  replicateTokenGroup.style.display = mode === "replicate" ? "block" : "none";
}

function normalizeSpaceBaseUrl(rawInput) {
  let val = (rawInput || "").trim().replace(/\/+$/, "");
  if (!val) {
    throw new Error("Please enter a Hugging Face Space URL (e.g., https://nymbo-virtual-try-on.hf.space) or owner/space.");
  }
  if (/^https?:\/\//i.test(val)) {
    // Convert https://huggingface.co/spaces/owner/space -> https://owner-space.hf.space
    const hfMatch = val.match(/huggingface\.co\/spaces\/([^/]+)\/([^/?#]+)/i);
    if (hfMatch) {
      const slug = `${hfMatch[1]}-${hfMatch[2]}`.toLowerCase().replace(/[^a-z0-9-]/g, "-");
      return `https://${slug}.hf.space`;
    }
    return val;
  }
  if (val.includes("/")) {
    const [owner, space] = val.split("/");
    const slug = `${owner}-${space}`.toLowerCase().replace(/[^a-z0-9-]/g, "-");
    return `https://${slug}.hf.space`;
  }
  return `https://${val}`;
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

function blobToDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("Failed to encode image as data URI."));
    reader.readAsDataURL(blob);
  });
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

  const pad = Math.abs(shiftPx) + 2;
  ctx.drawImage(bitmap, dx - pad, dy - pad, w + pad * 2, h + pad * 2);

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

backendSelect.addEventListener("change", updateBackendFields);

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

async function resolveTryonFnIndex(spaceBase, token) {
  if (state.fnIndexCache[spaceBase] !== undefined) {
    return state.fnIndexCache[spaceBase];
  }
  const resp = await fetch(`${spaceBase}/config`, {
    method: "GET",
    mode: "cors",
    credentials: "omit",
    headers: buildAuthHeaders(token),
  });
  if (!resp.ok) {
    throw new Error(`Could not connect to ${spaceBase} (HTTP ${resp.status}).`);
  }
  const cfg = await resp.json();
  const idx = Array.isArray(cfg.dependencies)
    ? cfg.dependencies.findIndex((dep) => dep && dep.api_name === "tryon")
    : -1;
  state.fnIndexCache[spaceBase] = idx >= 0 ? idx : 2;
  return state.fnIndexCache[spaceBase];
}

async function uploadImagesToSpace(spaceBase, personBlob, garmentBlob, token) {
  const form = new FormData();
  form.append("files", personBlob, "person.jpg");
  form.append("files", garmentBlob, "garment.jpg");

  const resp = await fetch(`${spaceBase}/upload`, {
    method: "POST",
    mode: "cors",
    credentials: "omit",
    headers: buildAuthHeaders(token),
    body: form,
  });
  if (!resp.ok) {
    const errBody = await resp.text().catch(() => "");
    throw new Error(`Upload to ${spaceBase} failed (HTTP ${resp.status}): ${errBody.slice(0, 160)}`);
  }
  const paths = await resp.json();
  if (!Array.isArray(paths) || paths.length < 2) {
    throw new Error(`Unexpected upload response from ${spaceBase}.`);
  }
  return paths;
}

function resolveFileUrl(spaceBase, item) {
  if (!item) return null;
  if (typeof item === "string") {
    return item.startsWith("http") ? item : `${spaceBase}/file=${item}`;
  }
  if (item.url) return item.url;
  if (item.path) return `${spaceBase}/file=${item.path}`;
  return null;
}

async function runHfSpaceIdmVton({
  spaceBase,
  spaceLabel,
  personBlob,
  garmentBlob,
  caption,
  autoCrop,
  steps,
  seed,
  token,
  onProgress,
}) {
  onProgress(`Connecting to ${spaceLabel}...`);
  const fnIndex = await resolveTryonFnIndex(spaceBase, token);

  onProgress(`Uploading garment & reference photos to ${spaceLabel}...`);
  const [personPath, garmentPath] = await uploadImagesToSpace(spaceBase, personBlob, garmentBlob, token);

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

  onProgress(`Joining ${spaceLabel} GPU queue...`);
  const joinResp = await fetch(`${spaceBase}/queue/join`, {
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
    throw new Error(`Failed to join ${spaceLabel} queue (HTTP ${joinResp.status}): ${errBody.slice(0, 180)}`);
  }

  const sseResp = await fetch(
    `${spaceBase}/queue/data?session_hash=${encodeURIComponent(sessionHash)}`,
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
    throw new Error(`Could not open ${spaceLabel} result stream (HTTP ${sseResp.status}).`);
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
          onProgress(`${spaceLabel}: queued (position ${rank} of ${total})...`);
        } else if (ev.msg === "process_starts") {
          onProgress(`${spaceLabel}: running SCHP auto-mask, DensePose & IDM-VTON...`);
        } else if (ev.msg === "process_completed") {
          if (!ev.success) {
            const msg = ev.output?.error || ev.title || `${spaceLabel} returned an error.`;
            throw new Error(msg);
          }
          const outData = ev.output?.data || [];
          return {
            outputUrl: resolveFileUrl(spaceBase, outData[0]),
            maskUrl: resolveFileUrl(spaceBase, outData[1]),
            backendLabel: `${spaceLabel} (A10G)`,
            maskLabel: "Auto SCHP + DP",
          };
        } else if (ev.msg === "queue_full") {
          throw new Error(`${spaceLabel} queue is currently full.`);
        }
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }

  throw new Error(`Connection closed before ${spaceLabel} returned an output image.`);
}

/* ---------------- Replicate Dedicated API via Vercel Serverless Proxy ---------------- */

async function runReplicateIdmVton({ personBlob, garmentBlob, caption, autoCrop, steps, seed, token, onProgress }) {
  onProgress("Encoding photos for Replicate (cuuupid/idm-vton)...");
  const [human_img, garm_img] = await Promise.all([blobToDataUrl(personBlob), blobToDataUrl(garmentBlob)]);

  onProgress("Running dedicated GPU inference via /api/replicate...");
  const resp = await fetch("/api/replicate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      human_img,
      garm_img,
      garment_des: caption,
      steps,
      seed,
      crop: autoCrop,
      token,
    }),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || `Replicate proxy failed (HTTP ${resp.status}).`);
  }
  return {
    outputUrl: data.outputUrl,
    maskUrl: null,
    backendLabel: "Replicate IDM-VTON",
    maskLabel: "Auto Upper-Body",
  };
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
  const hfToken = (hfTokenInput.value || "").trim();
  const repToken = (replicateTokenInput.value || "").trim();
  const mode = backendSelect.value;

  state.isRunning = true;
  generateBtn.disabled = true;
  generateBtn.textContent = "Generating Try-On...";
  progressWrap.classList.add("active");
  progressLabel.textContent = "Preparing garment & reference photos...";

  const t0 = performance.now();
  const timerId = window.setInterval(() => {
    progressTimer.textContent = `${((performance.now() - t0) / 1000).toFixed(1)}s`;
  }, 100);

  try {
    const [normPerson, normGarment] = await Promise.all([
      normalizeUploadBlob(state.personFile),
      normalizeUploadBlob(entry.blob),
    ]);

    let result;
    if (mode === "replicate") {
      result = await runReplicateIdmVton({
        personBlob: normPerson,
        garmentBlob: normGarment,
        caption,
        autoCrop,
        steps,
        seed,
        token: repToken,
        onProgress: (m) => (progressLabel.textContent = m),
      });
    } else if (mode === "custom_hf") {
      const customBase = normalizeSpaceBaseUrl(customSpaceUrlInput.value);
      result = await runHfSpaceIdmVton({
        spaceBase: customBase,
        spaceLabel: "Custom HF Space",
        personBlob: normPerson,
        garmentBlob: normGarment,
        caption,
        autoCrop,
        steps,
        seed,
        token: hfToken,
        onProgress: (m) => (progressLabel.textContent = m),
      });
    } else if (mode === "nymbo") {
      result = await runHfSpaceIdmVton({
        spaceBase: HF_SPACES.nymbo.base,
        spaceLabel: HF_SPACES.nymbo.label,
        personBlob: normPerson,
        garmentBlob: normGarment,
        caption,
        autoCrop,
        steps,
        seed,
        token: hfToken,
        onProgress: (m) => (progressLabel.textContent = m),
      });
    } else if (mode === "yisol") {
      result = await runHfSpaceIdmVton({
        spaceBase: HF_SPACES.yisol.base,
        spaceLabel: HF_SPACES.yisol.label,
        personBlob: normPerson,
        garmentBlob: normGarment,
        caption,
        autoCrop,
        steps,
        seed,
        token: hfToken,
        onProgress: (m) => (progressLabel.textContent = m),
      });
    } else {
      // Auto Failover: try primary yisol/IDM-VTON, fall back automatically to Nymbo/IDM-VTON
      try {
        result = await runHfSpaceIdmVton({
          spaceBase: HF_SPACES.yisol.base,
          spaceLabel: HF_SPACES.yisol.label,
          personBlob: normPerson,
          garmentBlob: normGarment,
          caption,
          autoCrop,
          steps,
          seed,
          token: hfToken,
          onProgress: (m) => (progressLabel.textContent = m),
        });
      } catch (primaryErr) {
        progressLabel.textContent = `yisol/IDM-VTON unavailable (${primaryErr.message.slice(0, 60)}); switching to Nymbo IDM-VTON mirror...`;
        result = await runHfSpaceIdmVton({
          spaceBase: HF_SPACES.nymbo.base,
          spaceLabel: HF_SPACES.nymbo.label,
          personBlob: normPerson,
          garmentBlob: normGarment,
          caption,
          autoCrop,
          steps,
          seed,
          token: hfToken,
          onProgress: (m) => (progressLabel.textContent = m),
        });
      }
    }

    const elapsedSec = (performance.now() - t0) / 1000;
    if (!result.outputUrl) {
      throw new Error("Inference backend returned an empty output image.");
    }

    outputPreviewImg.src = result.outputUrl;
    outputFrameBody.classList.add("has-output");
    downloadOutputLink.href = result.outputUrl;
    downloadOutputLink.classList.add("visible");

    if (result.maskUrl) {
      maskPreviewImg.src = result.maskUrl;
      maskFrameBody.classList.add("has-output");
    } else {
      maskFrameBody.classList.remove("has-output");
    }

    telemBackend.textContent = result.backendLabel;
    telemLatency.textContent = `${elapsedSec.toFixed(2)} s`;
    telemConfig.textContent = `${steps} / ${seed}`;
    telemMask.textContent = result.maskLabel;

    showStatus(
      `Generated preview via ${result.backendLabel} for '${entry.tag}' (steps=${steps}, seed=${seed}) in ${elapsedSec.toFixed(2)}s.`,
      "success"
    );
  } catch (err) {
    const rawMsg = err?.message || String(err);
    if (rawMsg.toLowerCase().includes("quota")) {
      showStatus(
        `ZeroGPU free quota paused: ${rawMsg}. Switch the Inference API dropdown to Replicate API, paste a Custom HF Space URL, or add a free HF_TOKEN in Advanced Settings.`,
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
updateBackendFields();
renderCatalog();
