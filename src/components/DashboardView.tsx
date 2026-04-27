/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { motion, AnimatePresence } from "motion/react";
import {
  TrendingUp,
  Target,
  Zap,
  Clock,
  Image as ImageIcon,
  ArrowRight,
  Shield,
  Cpu,
  BarChart3,
  CheckCircle2,
} from "lucide-react";
import { useState, useEffect } from "react";
import { SEGMENTATION_CLASSES } from "../types";

export function DashboardView() {
  const [heroToggle, setHeroToggle] = useState(false);

  useEffect(() => {
    const interval = setInterval(() => setHeroToggle((prev) => !prev), 4000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="space-y-16">
      {/* Hero */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-12 items-center min-h-[500px]">
        <div className="space-y-8">
          <div className="inline-flex items-center gap-2 px-3 py-1 bg-accent/10 border border-accent/20 rounded text-[10px] font-bold text-accent uppercase tracking-widest">
            <Shield size={12} /> Off-Road Terrain Analysis
          </div>
          <h1 className="text-6xl font-heading font-extrabold text-text-main tracking-tighter leading-none uppercase">
            Beyond the <span className="text-accent glow-cyan">Horizon</span>
          </h1>
          <p className="text-lg text-text-muted leading-relaxed max-w-xl">
            Real-time semantic segmentation for autonomous systems in extreme arid environments.
            DeepLabV3+ with pretrained ResNet-50 backbone, optimized for CPU inference.
          </p>

          <div className="flex flex-wrap gap-8 py-4 border-y border-border-main">
            <div>
              <p className="text-3xl font-heading font-black text-text-main leading-none">&lt;1s</p>
              <p className="text-[10px] font-bold text-text-muted uppercase tracking-widest mt-2">CPU Inference</p>
            </div>
            <div>
              <p className="text-3xl font-heading font-black text-accent leading-none">6</p>
              <p className="text-[10px] font-bold text-text-muted uppercase tracking-widest mt-2">Terrain Classes</p>
            </div>
            <div>
              <p className="text-3xl font-heading font-black text-text-main leading-none">0.6+</p>
              <p className="text-[10px] font-bold text-text-muted uppercase tracking-widest mt-2">Target mIoU</p>
            </div>
          </div>
        </div>

        <div className="relative aspect-square lg:aspect-video rounded-3xl overflow-hidden border border-border-main bg-card-bg shadow-[0_0_50px_rgba(0,0,0,0.5)] group">
          <AnimatePresence mode="wait">
            {!heroToggle ? (
              <motion.img
                key="raw"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 1 }}
                src="https://images.unsplash.com/photo-1473580044384-7ba9967e16a0?q=80&w=1200&auto=format&fit=crop"
                className="absolute inset-0 w-full h-full object-cover grayscale brightness-50"
                alt="Desert Scene"
                referrerPolicy="no-referrer"
                crossOrigin="anonymous"
              />
            ) : (
              <motion.div
                key="mask"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 1 }}
                className="absolute inset-0 w-full h-full"
              >
                <div className="absolute inset-0 opacity-60 flex flex-wrap">
                  {Array.from({ length: 144 }).map((_, i) => (
                    <div
                      key={i}
                      className="w-[8.33%] h-[8.33%] border-[0.5px] border-white/5"
                      style={{
                        backgroundColor: SEGMENTATION_CLASSES[i % 6].color,
                        opacity: Math.random() * 0.4 + 0.3,
                      }}
                    ></div>
                  ))}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
          <div className="absolute bottom-6 left-6 right-6 p-4 glass-panel rounded-xl flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="h-2 w-2 rounded-full bg-accent animate-pulse"></div>
              <span className="text-[10px] font-bold uppercase tracking-widest">
                {heroToggle ? "SEGMENTATION MASK" : "RGB INPUT"}
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* Pipeline */}
      <section className="py-12 border-y border-border-main bg-card-bg/30">
        <div className="text-center mb-16">
          <h2 className="text-[10px] font-bold text-accent uppercase tracking-[0.4em] mb-4">Architecture</h2>
          <h3 className="text-3xl font-heading font-black text-text-main uppercase">Inference Pipeline</h3>
        </div>
        <div className="flex flex-col lg:flex-row items-center justify-center gap-4 max-w-5xl mx-auto">
          <PipelineStep icon={<ImageIcon />} label="RGB Input" desc="512×512" />
          <PipelineDivider />
          <PipelineStep icon={<Target />} label="ResNet-50" desc="Feature Extraction" />
          <PipelineDivider />
          <PipelineStep icon={<Cpu />} label="ASPP Decoder" desc="Multi-Scale Fusion" />
          <PipelineDivider />
          <PipelineStep icon={<BarChart3 />} label="Dense Head" desc="6-Class Output" />
          <PipelineDivider />
          <PipelineStep icon={<CheckCircle2 className="text-accent" />} label="Mask" desc="Pixel Labels" />
        </div>
      </section>

      {/* Metrics */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        <MetricCard title="Target mIoU" value="0.60+" icon={<Target className="text-accent" size={20} />} />
        <MetricCard title="Pixel Accuracy" value="80%+" icon={<Zap className="text-accent" size={20} />} />
        <MetricCard title="CPU Inference" value="<1s" icon={<Clock className="text-accent" size={20} />} />
        <MetricCard title="Model Size" value="~100MB" icon={<ImageIcon className="text-accent" size={20} />} />
      </div>

      {/* Tech Stack */}
      <section className="space-y-8">
        <h3 className="text-2xl font-heading font-bold text-text-main uppercase tracking-tight">Tech Stack</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <TechCard title="Training" items={["PyTorch", "DeepLabV3+", "ResNet-50 (ImageNet)", "Albumentations", "Focal + Dice Loss"]} />
          <TechCard title="Backend" items={["Flask API", "CPU Inference", "OpenCV", "No GPU Required", "No Paid APIs"]} />
          <TechCard title="Frontend" items={["React + TypeScript", "Tailwind CSS", "Recharts", "Firebase Hosting", "Vite"]} />
        </div>
      </section>
    </div>
  );
}

function PipelineStep({ icon, label, desc }: { icon: any; label: string; desc: string }) {
  return (
    <div className="flex flex-col items-center text-center p-6 bg-card-bg border border-border-main rounded-2xl w-48 shadow-lg hover:border-accent/30 transition-all">
      <div className="h-12 w-12 rounded-xl bg-accent/5 border border-accent/10 flex items-center justify-center text-accent mb-4">
        {icon}
      </div>
      <p className="text-[10px] font-black uppercase tracking-widest text-text-main mb-1">{label}</p>
      <p className="text-[9px] font-bold text-text-muted uppercase">{desc}</p>
    </div>
  );
}

function PipelineDivider() {
  return (
    <div className="hidden lg:flex items-center justify-center text-border-main">
      <ArrowRight size={24} />
    </div>
  );
}

function MetricCard({ title, value, icon }: { title: string; value: string; icon: any }) {
  return (
    <motion.div
      whileHover={{ y: -2 }}
      className="rounded border border-border-main bg-card-bg p-6 shadow-sm transition-all hover:border-accent/40"
    >
      <div className="flex h-10 w-10 items-center justify-center rounded bg-accent/10 border border-accent/20 text-accent">
        {icon}
      </div>
      <div className="mt-6">
        <p className="text-[10px] font-bold text-text-muted uppercase tracking-widest">{title}</p>
        <p className="text-2xl font-heading font-extrabold text-text-main mt-1 tracking-tight">{value}</p>
      </div>
    </motion.div>
  );
}

function TechCard({ title, items }: { title: string; items: string[] }) {
  return (
    <div className="rounded-2xl border border-border-main bg-card-bg p-6 space-y-4">
      <h4 className="text-[10px] font-bold text-accent uppercase tracking-widest">{title}</h4>
      <ul className="space-y-2">
        {items.map((item) => (
          <li key={item} className="flex items-center gap-2 text-xs text-text-muted">
            <div className="h-1 w-1 rounded-full bg-accent"></div>
            {item}
          </li>
        ))}
      </ul>
    </div>
  );
}
