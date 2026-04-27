/**
 * Segmentation service - calls the Flask backend for real inference,
 * falls back to client-side demo segmentation when backend is offline.
 */

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:5000";

export interface SegmentationClass {
  id: number;
  name: string;
  coverage: number;
  color: string;
}

export interface SegmentationResult {
  mask_image: string;
  overlay_image: string;
  classes: SegmentationClass[];
  inference_time_ms: number;
  image_size: { width: number; height: number };
  is_demo?: boolean;
}

// Class definitions matching the ML pipeline
const CLASS_DEFS = [
  { name: "Sky", color: [14, 165, 233] },
  { name: "Sand/Dune", color: [245, 158, 11] },
  { name: "Rock", color: [168, 162, 158] },
  { name: "Vegetation", color: [16, 185, 129] },
  { name: "Shadow", color: [17, 24, 39] },
  { name: "Debris", color: [75, 85, 99] },
];

/**
 * Check if the backend is available.
 */
export async function checkHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/api/health`, { method: "GET" });
    return res.ok;
  } catch {
    return false;
  }
}

/**
 * Send an image to the backend for segmentation.
 * Falls back to client-side demo if backend is offline.
 */
export async function segmentImage(input: File | string): Promise<SegmentationResult> {
  // Try backend first
  const backendAvailable = await checkHealth();

  if (backendAvailable) {
    return segmentViaBackend(input);
  }

  // Fallback: client-side demo segmentation
  return segmentClientSide(input);
}

async function segmentViaBackend(input: File | string): Promise<SegmentationResult> {
  let response: Response;

  if (input instanceof File) {
    const formData = new FormData();
    formData.append("image", input);
    response = await fetch(`${API_BASE}/api/segment`, {
      method: "POST",
      body: formData,
    });
  } else {
    response = await fetch(`${API_BASE}/api/segment`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: input }),
    });
  }

  if (!response.ok) {
    const err = await response.json().catch(() => ({ error: "Unknown error" }));
    throw new Error(err.error || `Server error: ${response.status}`);
  }

  return response.json();
}

/**
 * Client-side demo segmentation using canvas pixel analysis.
 * Generates a realistic segmentation based on color/position heuristics.
 */
async function segmentClientSide(input: File | string): Promise<SegmentationResult> {
  const startTime = performance.now();

  // Load image into canvas
  const img = await loadImage(input);
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d")!;
  canvas.width = img.width;
  canvas.height = img.height;
  ctx.drawImage(img, 0, 0);

  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const pixels = imageData.data;
  const w = canvas.width;
  const h = canvas.height;

  // Create mask array
  const mask = new Uint8Array(w * h);
  const classCounts = new Array(6).fill(0);

  // Simple heuristic segmentation based on color and position
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const r = pixels[idx];
      const g = pixels[idx + 1];
      const b = pixels[idx + 2];

      const yRatio = y / h;
      const brightness = (r + g + b) / 3;
      const saturation = Math.max(r, g, b) - Math.min(r, g, b);

      let classId = 1; // default: sand

      if (yRatio < 0.35 && b > r && b > 100 && brightness > 100) {
        // Sky: upper region, blue-ish, bright
        classId = 0;
      } else if (brightness < 50) {
        // Shadow: very dark
        classId = 4;
      } else if (g > r && g > b && saturation > 30 && g > 80) {
        // Vegetation: green dominant
        classId = 3;
      } else if (r > 100 && g > 80 && b < 120 && brightness > 100 && yRatio > 0.2) {
        // Sand: warm tones, mid-to-lower region
        classId = 1;
      } else if (brightness > 60 && brightness < 160 && saturation < 40) {
        // Rock: grayish, low saturation
        classId = 2;
      } else if (brightness < 80 && saturation < 30 && yRatio > 0.6) {
        // Debris: dark, low saturation, bottom
        classId = 5;
      }

      mask[y * w + x] = classId;
      classCounts[classId]++;
    }
  }

  // Generate colored mask
  const maskCanvas = document.createElement("canvas");
  const maskCtx = maskCanvas.getContext("2d")!;
  maskCanvas.width = w;
  maskCanvas.height = h;
  const maskImageData = maskCtx.createImageData(w, h);

  // Generate overlay
  const overlayCanvas = document.createElement("canvas");
  const overlayCtx = overlayCanvas.getContext("2d")!;
  overlayCanvas.width = w;
  overlayCanvas.height = h;
  overlayCtx.drawImage(img, 0, 0);
  const overlayImageData = overlayCtx.getImageData(0, 0, w, h);

  for (let i = 0; i < w * h; i++) {
    const classId = mask[i];
    const color = CLASS_DEFS[classId].color;
    const pi = i * 4;

    // Mask
    maskImageData.data[pi] = color[0];
    maskImageData.data[pi + 1] = color[1];
    maskImageData.data[pi + 2] = color[2];
    maskImageData.data[pi + 3] = 255;

    // Overlay (blend 50%)
    overlayImageData.data[pi] = Math.round(overlayImageData.data[pi] * 0.5 + color[0] * 0.5);
    overlayImageData.data[pi + 1] = Math.round(overlayImageData.data[pi + 1] * 0.5 + color[1] * 0.5);
    overlayImageData.data[pi + 2] = Math.round(overlayImageData.data[pi + 2] * 0.5 + color[2] * 0.5);
  }

  maskCtx.putImageData(maskImageData, 0, 0);
  overlayCtx.putImageData(overlayImageData, 0, 0);

  const maskDataUrl = maskCanvas.toDataURL("image/png");
  const overlayDataUrl = overlayCanvas.toDataURL("image/png");

  // Compute class distribution
  const totalPixels = w * h;
  const classes: SegmentationClass[] = [];
  for (let i = 0; i < 6; i++) {
    const coverage = (classCounts[i] / totalPixels) * 100;
    if (coverage > 0.1) {
      classes.push({
        id: i,
        name: CLASS_DEFS[i].name,
        coverage: Math.round(coverage * 10) / 10,
        color: `rgb(${CLASS_DEFS[i].color[0]},${CLASS_DEFS[i].color[1]},${CLASS_DEFS[i].color[2]})`,
      });
    }
  }
  classes.sort((a, b) => b.coverage - a.coverage);

  const inferenceTime = performance.now() - startTime;

  return {
    mask_image: maskDataUrl,
    overlay_image: overlayDataUrl,
    classes,
    inference_time_ms: Math.round(inferenceTime),
    image_size: { width: w, height: h },
    is_demo: true,
  };
}

function loadImage(input: File | string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = reject;

    if (input instanceof File) {
      const reader = new FileReader();
      reader.onload = (e) => {
        img.src = e.target?.result as string;
      };
      reader.readAsDataURL(input);
    } else {
      img.src = input;
    }
  });
}
