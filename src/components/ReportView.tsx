/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { BookOpen, ShieldCheck, Award, Activity, Download } from "lucide-react";

export function ReportView() {
  return (
    <div className="max-w-4xl mx-auto space-y-12 pb-20">
      <div className="text-center space-y-4">
        <div className="inline-flex items-center gap-2 px-3 py-1 bg-accent/10 text-accent border border-accent/20 rounded text-[10px] font-bold uppercase tracking-[0.2em]">
          <Award size={14} /> Technical Report
        </div>
        <h1 className="text-5xl font-heading font-extrabold text-text-main tracking-tight uppercase">
          DuneSeg Technical Report
        </h1>
        <p className="text-text-muted max-w-2xl mx-auto font-medium">
          Desert Terrain Semantic Segmentation with DeepLabV3+
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-4 gap-12">
        <aside className="md:col-span-1">
          <div className="sticky top-24 space-y-6">
            <nav className="space-y-4 border-l border-border-main pl-4">
              {["Summary", "Architecture", "Training", "Results", "Deployment"].map((item) => (
                <a
                  key={item}
                  href={`#${item.toLowerCase()}`}
                  className="block text-xs font-bold text-text-muted hover:text-accent transition-all uppercase tracking-wider"
                >
                  {item}
                </a>
              ))}
            </nav>
          </div>
        </aside>

        <div className="md:col-span-3 space-y-16 text-text-main">
          <section id="summary" className="space-y-6">
            <SectionHeader icon={<BookOpen size={24} />} title="Summary" />
            <p className="text-text-muted leading-relaxed text-sm">
              DuneSeg is a semantic segmentation system designed for off-road desert scene understanding.
              It classifies every pixel in an image into one of 6 terrain classes: Sky, Sand/Dune, Rock,
              Vegetation, Shadow, and Debris. The system uses a DeepLabV3+ architecture with a pretrained
              ResNet-50 backbone, trained with Focal + Dice loss to handle severe class imbalance
              (Debris represents only ~1% of pixels).
            </p>
          </section>

          <section id="architecture" className="space-y-6">
            <SectionHeader icon={<ShieldCheck size={24} />} title="Architecture" />
            <p className="text-text-muted leading-relaxed text-sm">
              The model uses a DeepLabV3+ decoder with Atrous Spatial Pyramid Pooling (ASPP) on top of
              a ResNet-50 encoder pretrained on ImageNet. Key design choices:
            </p>
            <div className="grid gap-4 mt-6">
              {[
                { label: "Encoder", desc: "ResNet-50 with dilated convolutions in layers 3-4 (output stride 16)" },
                { label: "ASPP", desc: "5 parallel branches: 1×1 conv, 3×3 dilated (rates 6, 12, 18), global pooling" },
                { label: "Decoder", desc: "Low-level feature fusion from layer1 (stride 4) for boundary recovery" },
                { label: "Loss", desc: "Focal Loss (γ=2.0) + Dice Loss for class imbalance handling" },
              ].map((item, i) => (
                <div key={i} className="p-4 rounded-xl border border-border-main bg-card-bg flex flex-col gap-1">
                  <span className="text-[10px] font-bold text-accent uppercase tracking-widest">{item.label}</span>
                  <span className="text-xs text-text-muted">{item.desc}</span>
                </div>
              ))}
            </div>
          </section>

          <section id="training" className="space-y-6">
            <SectionHeader icon={<Activity size={24} />} title="Training Strategy" />
            <div className="bg-accent/5 rounded border border-accent/20 p-6 text-sm text-text-muted leading-relaxed space-y-3">
              <p><strong>Optimizer:</strong> AdamW with weight decay 1e-4</p>
              <p><strong>Learning Rate:</strong> 1e-3 with cosine annealing + 5-epoch linear warmup</p>
              <p><strong>Differential LR:</strong> Backbone layers use 0.1× base LR (fine-tuning)</p>
              <p><strong>Augmentation:</strong> Albumentations pipeline — random crop, flip, color jitter, noise, shadow, coarse dropout</p>
              <p><strong>Early Stopping:</strong> 15-epoch patience on validation mIoU</p>
              <p><strong>Class Weights:</strong> Inverse frequency weighting computed from training set</p>
            </div>
          </section>

          <section id="results" className="space-y-8">
            <SectionHeader icon={<Award size={24} />} title="Target Results" />
            <div className="grid grid-cols-2 gap-6">
              <div className="p-6 rounded border border-border-main bg-card-bg">
                <p className="text-[10px] font-bold text-text-muted uppercase tracking-widest mb-2">Target mIoU</p>
                <p className="text-4xl font-mono font-bold text-accent">≥ 0.60</p>
              </div>
              <div className="p-6 rounded border border-border-main bg-card-bg">
                <p className="text-[10px] font-bold text-text-muted uppercase tracking-widest mb-2">Pixel Accuracy</p>
                <p className="text-4xl font-mono font-bold text-text-main">≥ 80%</p>
              </div>
            </div>
            <div className="rounded-xl border border-border-main bg-card-bg p-6">
              <h4 className="text-[10px] font-bold text-text-muted uppercase tracking-widest mb-4">Per-Class IoU Targets</h4>
              <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
                {[
                  { name: "Sky", target: "0.90+" },
                  { name: "Sand/Dune", target: "0.80+" },
                  { name: "Rock", target: "0.65+" },
                  { name: "Vegetation", target: "0.55+" },
                  { name: "Shadow", target: "0.70+" },
                  { name: "Debris", target: "0.35+" },
                ].map((cls) => (
                  <div key={cls.name} className="flex justify-between p-2 rounded bg-app-bg">
                    <span className="text-xs text-text-muted">{cls.name}</span>
                    <span className="text-xs font-mono text-text-main font-bold">{cls.target}</span>
                  </div>
                ))}
              </div>
            </div>
          </section>

          <section id="deployment" className="space-y-6 pt-8 border-t border-border-main">
            <h3 className="text-xl font-heading font-bold text-text-main uppercase tracking-tight">Deployment</h3>
            <div className="text-text-muted text-sm leading-relaxed space-y-3">
              <p><strong>Frontend:</strong> React + Vite, deployed on Firebase Hosting (free tier)</p>
              <p><strong>Backend:</strong> Flask API running model inference on CPU</p>
              <p><strong>Model:</strong> ~100MB checkpoint, optimized for CPU with no GPU dependency</p>
              <p><strong>No paid APIs or services required.</strong></p>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}

function SectionHeader({ icon, title }: { icon: any; title: string }) {
  return (
    <div className="flex items-center gap-4 text-accent">
      {icon}
      <h2 className="text-3xl font-heading font-bold text-text-main uppercase tracking-tight">{title}</h2>
    </div>
  );
}
