/**
 * WardrobeTwin — Vercel Live Demo Client
 * Connects directly from the browser to the official yisol/IDM-VTON ZeroGPU Space
 * via @gradio/client (no Vercel serverless timeout limits, zero server photo retention).
 */

import { Client } from "https://cdn.jsdelivr.net/npm/@gradio/client@1.14.1/+esm";

const SPACE_ID = "yisol/IDM-VTON";

// In-memory session state (cleared on reset or page unload)
const state = {
  catalog: [],
  pendingGarmentFile: null,
  personFile: null,
  selectedCatalogIndex: -1,
  client: null,
  clientTokenKey: "",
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

/**
 * Deterministic mulberry32 PRNG matching our fixed seed=42 philosophy for client-side raw-crop simulation.
 */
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
 * Simulates Setting 1 Baseline perturbed raw crop (±24px shift + blurred background clutter, alpha=0.25)
 * right in HTML5 Canvas so it mirrors prepare_data.py live in the browser.
 */
async function createPerturbedRawCropBlob(file, indexSeed) {
  const bitmap = await createImageBitmap(file);
  const w = bitmap.width;
  const h = bitmap.height;
  const rng = mulberry32(42 * 10000 + indexSeed);
  const shiftPx = 24;
  const dx = Math.round((rng() * 2 - 1) * shiftPx);
  const dy = Math.round((rng() * 2 - 1) * shiftPx);

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");

  // Fill soft neutral edge backdrop, then draw shifted garment
  ctx.fillStyle = "#dad8d2";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(bitmap, dx, dy, w, h);

  // Generate low-res noise tile and upscale smoothly to simulate Gaussian-blurred clutter
  const noiseCanvas = document.createElement("canvas");
  const nw = Math.max(24, Math.round(w / 14));
  const nh = Math.max(24, Math.round(h / 14));
  noiseCanvas.width = nw;
  noiseCanvas.height = nh;
  const nctx = noiseCanvas.getContext("2d");
  const imgData = nctx.createImageData(nw, nh);
  for (let i = 0; i < imgData.data.length; i += 4) {
    imgData.data[i] = Math.floor(40 + rng() * 180);
    imgData.data[i + 1] = Math.floor(40 + rng() * 180);
    imgData.data[i + 2] = Math.floor(40 + rng() * 180);
    imgData.data[i + 3] = 255;
  }
  nctx.putImageData(imgData, 0, 0);

  ctx.save();
  ctx.globalAlpha = 0.25;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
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

async function getSpaceClient() {
  const token = (hfTokenInput.value || "").trim();
  if (state.client && state.clientTokenKey === token) {
    return state.client;
  }
  const options = token ? { hf_token: token } : undefined;
  state.client = await Client.connect(SPACE_ID, options);
  state.clientTokenKey = token;
  return state.client;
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

  state.isRunning = true;
  generateBtn.disabled = true;
  generateBtn.textContent = "Generating Try-On...";
  progressWrap.classList.add("active");
  progressLabel.textContent = "Connecting to yisol/IDM-VTON (A10G ZeroGPU)...";

  const t0 = performance.now();
  const timerId = window.setInterval(() => {
    progressTimer.textContent = `${((performance.now() - t0) / 1000).toFixed(1)}s`;
  }, 100);

  try {
    const client = await getSpaceClient();
    progressLabel.textContent = "Running SCHP auto-mask, DensePose & 20-step SDXL try-on...";

    const result = await client.predict("/tryon", {
      dict: {
        background: state.personFile,
        layers: [],
        composite: null,
      },
      garm_img: entry.blob,
      garment_des: caption,
      is_checked: true,
      is_checked_crop: autoCrop,
      denoise_steps: steps,
      seed: seed,
    });

    const elapsedSec = (performance.now() - t0) / 1000;
    const [outItem, maskItem] = result.data || [];
    const outUrl = typeof outItem === "string" ? outItem : outItem?.url;
    const maskUrl = typeof maskItem === "string" ? maskItem : maskItem?.url;

    if (!outUrl) {
      throw new Error("IDM-VTON returned an empty output response.");
    }

    outputPreviewImg.src = outUrl;
    outputFrameBody.classList.add("has-output");
    downloadOutputLink.href = outUrl;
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
