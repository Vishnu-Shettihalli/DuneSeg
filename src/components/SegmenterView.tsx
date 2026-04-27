/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "motion/react";
import {
  Upload,
  Trash2,
  Sparkles,
  Eye,
  EyeOff,
  Activity,
  MousePointer2,
  AlertCircle,
  CheckCircle2,
} from "lucide-react";
import {
  PieChart,
  Pie,
  Cell,
  ResponsiveContainer,
  Tooltip as RechartsTooltip,
} from "recharts";
import { SEGMENTATION_CLASSES } from "../types";
import { segmentImage, checkHealth, SegmentationResult } from "../services/segmentationService";

const SAMPLE_IMAGES = [
  {
    id: "arid-1",
    url: "https://images.unsplash.com/photo-1473580044384-7ba9967e16a0?q=80&w=1200&auto=format&fit=crop",
    label: "Death Valley",
  },
  {
    id: "arid-2",
    url: "https://images.unsplash.com/photo-1509316785289-025f54846b40?q=80&w=1200&auto=format&fit=crop",
    label: "Sahara Dunes",
  },
  {
    id: "arid-3",
    url: "https://images.unsplash.com/photo-1464952272811-49fd1b3ce570?q=80&w=1200&auto=format&fit=crop",
    label: "Red Rock Plateau",
  },
  {
    id: "arid-4",
    url: "https://images.unsplash.com/photo-1547234935-80c7145ec969?q=80&w=1200&auto=format&fit=crop",
    label: "Joshua Tree",
  },
];

export function SegmenterView() {
  const [image, setImage] = useState<string | null>(null);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [result, setResult] = useState<SegmentationResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [isDemoMode, setIsDemoMode] = useState(false);

  // Check backend health on mount
  useEffect(() => {
    checkHealth().then((online) => {
      setBackendOnline(online);
      setIsDemoMode(!online);
    });
  }, []);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      setImageFile(file);
      const reader = new FileReader();
      reader.onload = (event) => {
        setImage(event.target?.result as string);
        setResult(null);
        setError(null);
      };
      reader.readAsDataURL(file);
    }
  };

  const loadSample = async (url: string) => {
    setImage(url);
    setImageFile(null);
    setResult(null);
    setError(null);
  };

  const runSegmentation = async () => {
    if (!image) return;
    setIsProcessing(true);
    setError(null);

    try {
      let input: File | string;
      if (imageFile) {
        input = imageFile;
      } else {
        // For remote URLs, fetch and convert to base64 to avoid CORS canvas issues
        try {
          const res = await fetch(image);
          const blob = await res.blob();
          const dataUrl = await new Promise<string>((resolve) => {
            const reader = new FileReader();
            reader.onloadend = () => resolve(reader.result as string);
            reader.readAsDataURL(blob);
          });
          input = dataUrl;
        } catch {
          // If fetch fails due to CORS, use a cors proxy or show error
          setError("Cannot fetch remote image due to CORS. Please upload the image directly.");
          setIsProcessing(false);
          return;
        }
      }

      const segResult = await segmentImage(input);
      setResult(segResult);
      if (segResult.is_demo) setIsDemoMode(true);
    } catch (err: any) {
      setError(err.message || "Segmentation failed");
      console.error("Segmentation error:", err);
    } finally {
      setIsProcessing(false);
    }
  };

  const clearImage = () => {
    setImage(null);
    setImageFile(null);
    setResult(null);
    setError(null);
  };

  const pieData = result?.classes.map((cls) => ({
    name: cls.name,
    value: cls.coverage,
    color: cls.color,
  })) || [];

  return (
    <div className="grid grid-cols-1 xl:grid-cols-4 gap-8">
      {/* Main display area */}
      <div className="xl:col-span-3 space-y-6">
        {/* Status bar */}
        <div className="flex flex-wrap items-center justify-between gap-4 p-4 rounded-2xl bg-card-bg border border-border-main">
          <div className="flex items-center gap-4">
            <div className={`h-2 w-2 rounded-full ${backendOnline ? "bg-emerald-500" : "bg-amber-500"} animate-pulse`}></div>
            <p className="text-[10px] font-bold text-text-muted uppercase tracking-[0.2em]">
              {backendOnline ? "Backend: Online" : "Mode: Client-Side Demo"}
            </p>
          </div>
          <div className="flex items-center gap-2">
            {result && (
              <button
                onClick={() => setShowOverlay(!showOverlay)}
                className={`px-3 py-1.5 rounded flex items-center gap-2 text-[10px] font-bold uppercase tracking-widest transition-all ${showOverlay ? "bg-accent text-black" : "text-text-muted hover:text-text-main"}`}
              >
                {showOverlay ? <Eye size={14} /> : <EyeOff size={14} />}
                {showOverlay ? "Overlay" : "Original"}
              </button>
            )}
          </div>
        </div>

        {/* Image display */}
        <div className="relative aspect-video w-full rounded-3xl bg-app-bg border border-border-main flex flex-col items-center justify-center overflow-hidden group shadow-2xl">
          <AnimatePresence mode="wait">
            {!image ? (
              <motion.div
                key="empty"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="text-center p-12"
              >
                <div className="mx-auto h-20 w-20 bg-card-bg border border-border-main rounded-3xl shadow-[0_0_30px_rgba(6,182,212,0.1)] flex items-center justify-center text-accent mb-6">
                  <Upload size={32} />
                </div>
                <h3 className="font-heading text-2xl font-black text-text-main uppercase tracking-tight">
                  Upload an Image
                </h3>
                <p className="text-text-muted text-sm mt-3 max-w-sm mx-auto">
                  Upload a desert scene or select a sample below to run semantic segmentation.
                </p>
                <button
                  onClick={() => fileInputRef.current?.click()}
                  className="mt-8 px-8 py-3 bg-accent text-black text-[10px] font-black uppercase tracking-widest rounded shadow-[0_0_20px_rgba(6,182,212,0.3)] hover:brightness-110 active:scale-95 transition-all cursor-pointer"
                >
                  Select Image
                </button>
              </motion.div>
            ) : (
              <motion.div
                key="image"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="relative h-full w-full"
              >
                {/* Show overlay or original */}
                {result && showOverlay ? (
                  <img
                    src={result.overlay_image}
                    className="h-full w-full object-contain bg-black"
                    alt="Segmentation Overlay"
                  />
                ) : (
                  <img
                    src={image}
                    className="h-full w-full object-contain bg-black"
                    referrerPolicy="no-referrer"
                    crossOrigin="anonymous"
                    alt="Input"
                  />
                )}

                {/* Clear button */}
                <button
                  onClick={clearImage}
                  className="absolute top-4 right-4 h-10 w-10 flex items-center justify-center rounded-xl bg-black/50 backdrop-blur-xl border border-white/10 text-rose-500 hover:bg-rose-500/20 transition-all"
                >
                  <Trash2 size={18} />
                </button>

                {/* Info bar */}
                {result && (
                  <div className="absolute bottom-4 left-4 right-4 glass-panel p-3 rounded-xl flex items-center justify-between">
                    <div className="flex gap-6">
                      <MetaItem label="Inference" value={`${result.inference_time_ms}ms`} />
                      <MetaItem label="Classes" value={`${result.classes.length}`} />
                      <MetaItem label="Size" value={`${result.image_size.width}×${result.image_size.height}`} />
                      {result.is_demo && <MetaItem label="Mode" value="Demo" />}
                    </div>
                    <CheckCircle2 size={16} className="text-emerald-500" />
                  </div>
                )}

                {/* Processing overlay */}
                {isProcessing && (
                  <div className="absolute inset-0 bg-app-bg/60 backdrop-blur-sm flex items-center justify-center">
                    <div className="bg-card-bg border border-border-main px-10 py-6 rounded-2xl text-center space-y-4">
                      <div className="relative h-1 w-48 bg-border-main rounded-full overflow-hidden mx-auto">
                        <motion.div
                          className="absolute inset-0 bg-accent"
                          animate={{ x: [-200, 200] }}
                          transition={{ repeat: Infinity, duration: 1.5, ease: "linear" }}
                        />
                      </div>
                      <span className="block text-[10px] font-mono font-bold text-accent uppercase tracking-[0.2em] animate-pulse">
                        Running Segmentation...
                      </span>
                    </div>
                  </div>
                )}
              </motion.div>
            )}
          </AnimatePresence>
          <input
            type="file"
            className="hidden"
            ref={fileInputRef}
            onChange={handleFileUpload}
            accept="image/*"
          />
        </div>

        {/* Error display */}
        {error && (
          <div className="flex items-center gap-3 p-4 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-400 text-sm">
            <AlertCircle size={18} />
            <span>{error}</span>
          </div>
        )}

        {/* Sample images */}
        <div className="space-y-4">
          <h4 className="text-[10px] font-bold text-text-muted uppercase tracking-widest">
            Sample Images
          </h4>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {SAMPLE_IMAGES.map((sample) => (
              <button
                key={sample.id}
                onClick={() => loadSample(sample.url)}
                className={`relative group h-24 rounded-xl overflow-hidden border-2 transition-all ${
                  image === sample.url
                    ? "border-accent shadow-[0_0_15px_rgba(6,182,212,0.3)]"
                    : "border-border-main hover:border-accent/40"
                }`}
              >
                <img
                  src={sample.url}
                  className="h-full w-full object-cover grayscale transition-all group-hover:grayscale-0 group-hover:scale-110"
                  alt={sample.label}
                  referrerPolicy="no-referrer"
                />
                <div className="absolute bottom-2 left-2 text-[8px] font-bold text-white uppercase tracking-widest opacity-0 group-hover:opacity-100 transition-opacity drop-shadow-lg">
                  {sample.label}
                </div>
              </button>
            ))}
          </div>
        </div>

        {/* Mask-only view */}
        {result && (
          <div className="space-y-4">
            <h4 className="text-[10px] font-bold text-text-muted uppercase tracking-widest">
              Segmentation Mask
            </h4>
            <div className="rounded-xl overflow-hidden border border-border-main">
              <img
                src={result.mask_image}
                className="w-full h-auto object-contain bg-black"
                alt="Segmentation Mask"
              />
            </div>
          </div>
        )}
      </div>

      {/* Sidebar */}
      <div className="space-y-6">
        {/* Run button */}
        <div className="rounded-3xl border border-border-main bg-card-bg p-6 space-y-4 shadow-xl">
          <button
            disabled={!image || isProcessing}
            onClick={runSegmentation}
            className="w-full h-14 flex items-center justify-center gap-3 rounded-xl bg-accent text-black font-black text-xs uppercase tracking-widest shadow-[0_0_25px_rgba(6,182,212,0.4)] hover:scale-[1.02] active:scale-[0.98] disabled:opacity-30 disabled:shadow-none transition-all cursor-pointer"
          >
            {isProcessing ? (
              <Activity size={18} className="animate-spin" />
            ) : (
              <Sparkles size={18} fill="black" />
            )}
            Run Segmentation
          </button>
          <p className="text-[9px] text-text-muted text-center leading-relaxed font-medium">
            DeepLabV3+ with ResNet-50 backbone
            <br />
            {isDemoMode ? "Running client-side demo segmentation" : "Connected to inference server"}
          </p>
        </div>

        {/* Class legend */}
        <div className="rounded-3xl border border-border-main bg-card-bg overflow-hidden shadow-xl">
          <div className="p-5 border-b border-border-main flex items-center justify-between">
            <h4 className="text-[10px] font-bold text-text-muted uppercase tracking-widest">
              Class Legend
            </h4>
            <MousePointer2 size={12} className="text-accent" />
          </div>
          <div className="p-2 divide-y divide-border-main/50">
            {SEGMENTATION_CLASSES.map((cls) => (
              <div
                key={cls.id}
                className="flex items-center gap-4 p-3"
              >
                <div
                  className="h-4 w-4 rounded shadow-sm border border-white/10"
                  style={{ backgroundColor: cls.color }}
                ></div>
                <div className="flex-1">
                  <p className="text-[11px] font-bold text-text-main uppercase tracking-tight">
                    {cls.name}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Results chart */}
        {result && result.classes.length > 0 && (
          <div className="rounded-3xl border border-border-main bg-card-bg p-6 shadow-xl space-y-6">
            <h4 className="text-[10px] font-bold text-text-muted uppercase tracking-widest">
              Class Distribution
            </h4>
            <div className="h-48 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={pieData}
                    cx="50%"
                    cy="50%"
                    innerRadius={45}
                    outerRadius={65}
                    paddingAngle={5}
                    dataKey="value"
                    animationDuration={1000}
                  >
                    {pieData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.color} stroke="transparent" />
                    ))}
                  </Pie>
                  <RechartsTooltip
                    contentStyle={{
                      backgroundColor: "var(--color-card-bg)",
                      border: "1px solid var(--color-border-main)",
                      borderRadius: "12px",
                    }}
                    itemStyle={{ color: "var(--color-text-main)", fontSize: "10px" }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
            {/* Class breakdown */}
            <div className="space-y-2 pt-4 border-t border-border-main">
              {result.classes.map((cls) => (
                <div key={cls.id} className="flex items-center justify-between">
                  <span className="text-[10px] font-bold text-text-muted uppercase">{cls.name}</span>
                  <span className="text-[10px] font-mono text-text-main">{cls.coverage}%</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function MetaItem({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <p className="text-[8px] font-bold text-text-muted uppercase tracking-[0.1em] mb-0.5 opacity-60">
        {label}
      </p>
      <p className="text-[10px] font-mono font-bold text-text-main">{value}</p>
    </div>
  );
}
