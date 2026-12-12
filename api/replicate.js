/**
 * Vercel Serverless Proxy for Replicate's cuuupid/idm-vton (exact yisol/IDM-VTON model).
 *
 * Uses REPLICATE_API_TOKEN from Vercel Environment Variables by default, or an optional
 * user-supplied token from the request body (never logged or stored).
 */

const REPLICATE_MODEL_URL = "https://api.replicate.com/v1/models/cuuupid/idm-vton";
const REPLICATE_PREDICTIONS_URL = "https://api.replicate.com/v1/predictions";

async function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

module.exports = async function handler(req, res) {
  if (req.method !== "POST") {
    res.status(405).json({ error: "Method not allowed. Use POST." });
    return;
  }

  try {
    const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body || {};
    const token = (body.token || process.env.REPLICATE_API_TOKEN || "").trim();
    if (!token) {
      res.status(400).json({
        error:
          "Missing Replicate API token. Set REPLICATE_API_TOKEN in Vercel Environment Variables or paste it in the Replicate API Token field.",
      });
      return;
    }

    const { human_img, garm_img, garment_des = "upper body garment", steps = 20, seed = 42, crop = false } = body;
    if (!human_img || !garm_img) {
      res.status(400).json({ error: "Both human_img and garm_img data URIs are required." });
      return;
    }

    const authHeaders = {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    };

    // Resolve latest cuuupid/idm-vton version dynamically so it never goes stale
    const modelResp = await fetch(REPLICATE_MODEL_URL, { headers: authHeaders });
    if (!modelResp.ok) {
      const txt = await modelResp.text();
      res.status(modelResp.status).json({ error: `Replicate model lookup failed: ${txt.slice(0, 200)}` });
      return;
    }
    const modelInfo = await modelResp.json();
    const versionId = modelInfo?.latest_version?.id;
    if (!versionId) {
      res.status(502).json({ error: "Could not resolve latest version for cuuupid/idm-vton on Replicate." });
      return;
    }

    // Create prediction (Prefer: wait=50 returns directly when completed within 50s)
    const createResp = await fetch(REPLICATE_PREDICTIONS_URL, {
      method: "POST",
      headers: { ...authHeaders, Prefer: "wait=50" },
      body: JSON.stringify({
        version: versionId,
        input: {
          human_img,
          garm_img,
          garment_des: String(garment_des),
          category: "upper_body",
          crop: Boolean(crop),
          steps: Math.max(20, Math.min(40, Number(steps) || 20)),
          seed: Number.isFinite(Number(seed)) ? Math.trunc(Number(seed)) : 42,
        },
      }),
    });

    const prediction = await createResp.json();
    if (!createResp.ok) {
      res.status(createResp.status).json({
        error: prediction?.detail || prediction?.error || `Replicate prediction error (HTTP ${createResp.status})`,
      });
      return;
    }

    let current = prediction;
    const deadline = Date.now() + 52_000;
    while (
      current &&
      (current.status === "starting" || current.status === "processing") &&
      Date.now() < deadline
    ) {
      await sleep(1500);
      const pollResp = await fetch(current.urls.get, { headers: authHeaders });
      if (!pollResp.ok) break;
      current = await pollResp.json();
    }

    if (current?.status === "succeeded") {
      const out = Array.isArray(current.output) ? current.output[0] : current.output;
      res.status(200).json({ outputUrl: out, predictionId: current.id });
      return;
    }

    if (current?.status === "failed" || current?.status === "canceled") {
      res.status(502).json({ error: current.error || `Replicate prediction ${current.status}.` });
      return;
    }

    res.status(504).json({ error: "Replicate prediction timed out before completing." });
  } catch (err) {
    res.status(500).json({ error: err?.message || "Unexpected server error calling Replicate." });
  }
}
