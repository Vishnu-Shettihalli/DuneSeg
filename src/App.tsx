/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { motion } from "motion/react";
import {
  LayoutDashboard,
  Layers,
  Activity,
  FileText,
  Menu,
  X,
  Sun,
  Moon,
} from "lucide-react";
import { useState, ReactNode, useEffect } from "react";
import { DashboardView } from "./components/DashboardView";
import { SegmenterView } from "./components/SegmenterView";
import { TrainingView } from "./components/TrainingView";
import { ReportView } from "./components/ReportView";

type View = "dashboard" | "segmenter" | "training" | "report";

export default function App() {
  const [activeView, setActiveView] = useState<View>("dashboard");
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [isDarkMode, setIsDarkMode] = useState(true);

  useEffect(() => {
    if (isDarkMode) {
      document.documentElement.classList.remove("light");
    } else {
      document.documentElement.classList.add("light");
    }
  }, [isDarkMode]);

  const navItems = [
    { id: "dashboard", icon: LayoutDashboard, label: "Overview" },
    { id: "segmenter", icon: Layers, label: "Segmenter" },
    { id: "training", icon: Activity, label: "Training" },
    { id: "report", icon: FileText, label: "Report" },
  ];

  return (
    <div className="flex h-screen w-full bg-app-bg font-sans text-text-main transition-colors duration-300">
      {/* Sidebar */}
      <motion.aside
        initial={false}
        animate={{ width: isSidebarOpen ? 240 : 72 }}
        className="relative flex flex-col border-r border-border-main bg-card-bg backdrop-blur-xl shadow-2xl z-20"
      >
        <div className="flex h-16 items-center justify-between px-5">
          {isSidebarOpen && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="flex items-center gap-3 font-heading font-bold text-text-main tracking-tighter"
            >
              <div className="flex h-8 w-8 items-center justify-center rounded bg-accent text-black shadow-[0_0_20px_rgba(6,182,212,0.4)]">
                <Layers size={18} />
              </div>
              <span className="text-lg uppercase tracking-widest font-extrabold">DuneSeg</span>
            </motion.div>
          )}
          {!isSidebarOpen && (
            <div className="flex h-8 w-8 items-center justify-center rounded bg-accent text-black mx-auto">
              <Layers size={18} />
            </div>
          )}
        </div>

        <nav className="flex-1 space-y-2 px-3 mt-6">
          {navItems.map((item) => (
            <button
              key={item.id}
              onClick={() => setActiveView(item.id as View)}
              className={`flex w-full items-center gap-3 rounded px-4 py-3 transition-all group ${
                activeView === item.id
                  ? "bg-accent/10 text-accent border border-accent/20"
                  : "text-text-muted hover:text-text-main hover:bg-card-bg"
              }`}
            >
              <item.icon size={18} className={activeView === item.id ? "text-accent" : ""} />
              {isSidebarOpen && (
                <span className="font-bold text-[10px] uppercase tracking-widest">{item.label}</span>
              )}
            </button>
          ))}
        </nav>

        <div className="p-4 border-t border-border-main space-y-2">
          <button
            onClick={() => setIsDarkMode(!isDarkMode)}
            className="flex w-full items-center justify-center h-9 rounded border border-border-main text-text-muted hover:text-text-main transition-all"
          >
            {isDarkMode ? <Moon size={14} /> : <Sun size={14} />}
          </button>
          <button
            onClick={() => setIsSidebarOpen(!isSidebarOpen)}
            className="flex w-full items-center justify-center h-9 rounded border border-border-main text-text-muted hover:text-text-main transition-all"
          >
            {isSidebarOpen ? <X size={14} /> : <Menu size={14} />}
          </button>
        </div>
      </motion.aside>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto relative h-full bg-app-bg transition-colors duration-300">
        <div className="p-8 max-w-7xl mx-auto pb-32">
          <ViewContainer active={activeView === "dashboard"}>
            <DashboardView />
          </ViewContainer>
          <ViewContainer active={activeView === "segmenter"}>
            <SegmenterView />
          </ViewContainer>
          <ViewContainer active={activeView === "training"}>
            <TrainingView />
          </ViewContainer>
          <ViewContainer active={activeView === "report"}>
            <ReportView />
          </ViewContainer>
        </div>
      </main>
    </div>
  );
}

function ViewContainer({ children, active }: { children: ReactNode; active: boolean }) {
  if (!active) return null;
  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
    >
      {children}
    </motion.div>
  );
}
