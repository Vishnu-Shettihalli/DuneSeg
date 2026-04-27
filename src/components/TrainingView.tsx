/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useState, useEffect } from "react";
import { motion } from "motion/react";
import { Play, RotateCcw, Pause, Cpu, Layers as LayersIcon, Activity } from "lucide-react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  BarChart,
  Bar,
  Cell,
} from "recharts";
import { SEGMENTATION_CLASSES } from "../types";

export function TrainingView() {
  const [isTraining, setIsTraining] = useState(false);
  const [logs, setLogs] = useState<any[]>([]);
  const [epoch, setEpoch] = useState(0);

  useEffect(() => {
    let interval: any;
    if (isTraining && epoch < 50) {
      interval = setInterval(() => {
        setEpoch((prev) => prev + 1);
        const newLog = {
          epoch: epoch + 1,
          loss: +(0.9 * Math.pow(0.95, epoch) + Math.random() * 0.05).toFixed(4),
          valLoss: +(0.95 * Math.pow(0.94, epoch) + Math.random() * 0.06).toFixed(4),
          iou: +Math.min(0.75, 0.15 + 0.6 * (1 - Math.pow(0.95, epoch))).toFixed(4),
        };
        setLogs((prev) => [...prev.slice(-40), newLog]);
      }, 400);
    } else if (epoch >= 50) {
      setIsTraining(false);
    }
    return () => clearInterval(interval);
  }, [isTraining, epoch]);

  return (
    <div className="space-y-12">
      {/* Header */}
      <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-6 border-b border-border-main pb-8">
        <div>
          <h3 className="font-heading text-3xl font-black text-text-main uppercase tracking-tight">
            Training Pipeline
          </h3>
          <div className="flex gap-4 mt-2">
            <p className="text-text-muted text-[10px] font-mono font-bold uppercase tracking-widest">
              BACKBONE: ResNet-50
            </p>
            <p className="text-text-muted text-[10px] font-mono font-bold uppercase tracking-widest">
              DECODER: DeepLabV3+ ASPP
            </p>
            <p className="text-accent text-[10px] font-mono font-bold uppercase tracking-widest">
              LOSS: Focal + Dice
            </p>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <button
            onClick={() => { setLogs([]); setEpoch(0); setIsTraining(false); }}
            className="p-3 rounded-xl border border-border-main text-text-muted hover:text-text-main hover:bg-card-bg transition-all"
          >
            <RotateCcw size={20} />
          </button>
          <button
            onClick={() => setIsTraining(!isTraining)}
            className={`flex items-center gap-3 px-8 h-12 rounded-xl font-black text-xs uppercase tracking-[0.2em] shadow-xl transition-all ${
              isTraining
                ? "bg-card-bg border border-border-main text-text-muted"
                : "bg-accent text-black shadow-[0_0_20px_rgba(6,182,212,0.4)]"
            }`}
          >
            {isTraining ? <Pause size={18} fill="currentColor" /> : <Play size={18} fill="currentColor" />}
            {isTraining ? "Pause" : "Simulate Training"}
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Architecture */}
        <div className="lg:col-span-1 space-y-6">
          <div className="rounded-2xl border border-border-main bg-card-bg p-6 shadow-xl">
            <div className="flex items-center gap-3 mb-8">
              <Cpu size={18} className="text-accent" />
              <h4 className="text-[10px] font-bold text-text-muted uppercase tracking-widest">Architecture</h4>
            </div>
            <div className="space-y-4">
              <ArchStep label="Input" res="512×512×3" />
              <ArchArrow />
              <ArchStep label="ResNet-50 Encoder" sub="ImageNet Pretrained" highlight />
              <ArchArrow />
              <ArchStep label="ASPP Module" sub="Dilated Convolutions" />
              <ArchArrow />
              <ArchStep label="Decoder + Skip" sub="Low-level Feature Fusion" />
              <ArchArrow />
              <ArchStep label="Output" sub="6-class Softmax" />
            </div>
          </div>

          <div className="rounded-2xl border border-border-main bg-card-bg p-6 shadow-xl">
            <div className="flex items-center gap-3 mb-6">
              <LayersIcon size={18} className="text-accent" />
              <h4 className="text-[10px] font-bold text-text-muted uppercase tracking-widest">Training Config</h4>
            </div>
            <div className="space-y-3 text-xs text-text-muted">
              <ConfigRow label="Optimizer" value="AdamW" />
              <ConfigRow label="LR" value="1e-3 (cosine)" />
              <ConfigRow label="Warmup" value="5 epochs" />
              <ConfigRow label="Batch Size" value="8" />
              <ConfigRow label="Augmentation" value="Albumentations" />
              <ConfigRow label="Early Stop" value="15 patience" />
            </div>
          </div>
        </div>

        {/* Charts */}
        <div className="lg:col-span-2 space-y-6">
          <div className="rounded-3xl border border-border-main bg-card-bg p-8 shadow-2xl">
            <h4 className="text-[10px] font-bold text-text-muted uppercase tracking-[0.2em] mb-8">
              Loss Convergence
            </h4>
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={logs}>
                  <defs>
                    <linearGradient id="colorLoss" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#f43f5e" stopOpacity={0.1} />
                      <stop offset="95%" stopColor="#f43f5e" stopOpacity={0} />
                    </linearGradient>
                    <linearGradient id="colorVal" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.1} />
                      <stop offset="95%" stopColor="#06b6d4" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--color-border-main)" />
                  <XAxis dataKey="epoch" hide />
                  <YAxis axisLine={false} tickLine={false} tick={{ fontSize: 10, fill: "var(--color-text-muted)" }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--color-card-bg)",
                      borderRadius: "12px",
                      border: "1px solid var(--color-border-main)",
                    }}
                  />
                  <Area type="monotone" dataKey="loss" stroke="#f43f5e" fillOpacity={1} fill="url(#colorLoss)" strokeWidth={2} isAnimationActive={false} />
                  <Area type="monotone" dataKey="valLoss" stroke="#06b6d4" fillOpacity={1} fill="url(#colorVal)" strokeWidth={2} isAnimationActive={false} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-3xl border border-border-main bg-card-bg p-8 shadow-2xl">
            <h4 className="text-[10px] font-bold text-text-muted uppercase tracking-[0.2em] mb-8">
              Per-Class IoU (Target)
            </h4>
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={SEGMENTATION_CLASSES}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--color-border-main)" />
                  <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fontSize: 9, fill: "var(--color-text-muted)", fontWeight: "bold" }} />
                  <YAxis axisLine={false} tickLine={false} tick={{ fontSize: 10, fill: "var(--color-text-muted)" }} domain={[0, 1]} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--color-card-bg)",
                      borderRadius: "12px",
                      border: "1px solid var(--color-border-main)",
                    }}
                  />
                  <Bar dataKey="iou" radius={[4, 4, 0, 0]} barSize={40}>
                    {SEGMENTATION_CLASSES.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>

      {/* Terminal */}
      <div className="rounded-2xl border border-border-main bg-black/80 p-5 font-mono text-[10px] space-y-2 text-emerald-500 max-h-48 overflow-y-auto">
        <p className="opacity-50">[DuneSeg Training Pipeline]</p>
        <p>&gt; Model: DeepLabV3+ (ResNet-50) | Params: ~26M</p>
        <p>&gt; Loss: Focal(γ=2.0) + Dice</p>
        <p>&gt; Scheduler: Cosine Annealing + 5-epoch Warmup</p>
        <p>&gt; Status: {isTraining ? "TRAINING" : "IDLE"}</p>
        {isTraining && <p className="animate-pulse">&gt; Epoch {epoch}/50 | mIoU: {logs[logs.length - 1]?.iou || "---"}</p>}
      </div>
    </div>
  );
}

function ArchStep({ label, res, sub, highlight }: { label: string; res?: string; sub?: string; highlight?: boolean }) {
  return (
    <div className={`p-4 rounded-xl border-2 ${highlight ? "bg-accent/10 border-accent/40" : "bg-app-bg border-border-main/50"}`}>
      <div className="flex justify-between items-center mb-1">
        <span className="text-[10px] font-black uppercase tracking-widest text-text-main">{label}</span>
        {res && <span className="text-[10px] font-mono opacity-40">{res}</span>}
      </div>
      {sub && <p className="text-[9px] font-bold text-text-muted uppercase">{sub}</p>}
    </div>
  );
}

function ArchArrow() {
  return (
    <div className="flex justify-center h-4 text-border-main">
      <div className="h-full w-[2px] bg-border-main/50"></div>
    </div>
  );
}

function ConfigRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between">
      <span className="text-text-muted">{label}</span>
      <span className="text-text-main font-mono font-bold">{value}</span>
    </div>
  );
}
