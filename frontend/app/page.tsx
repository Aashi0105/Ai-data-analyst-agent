"use client";

import React, { useState, useEffect } from "react";
import { AppMode, DatasetMetadata } from "@/types";
import { deleteDataset, fetchHealthStatus } from "@/lib/api";
import { Navbar } from "@/components/Navbar";
import { LandingUpload } from "@/components/LandingUpload";
import { DatasetSidebar } from "@/components/DatasetSidebar";
import { AnalysisWorkspace } from "@/components/AnalysisWorkspace";
import { DatasetInspector } from "@/components/DatasetInspector";
import { ProcessMiningWorkspace } from "@/components/ProcessMiningWorkspace";

export default function Home() {
  const [activeMode, setActiveMode] = useState<AppMode>("exploration");
  const [dataset, setDataset] = useState<DatasetMetadata | null>(null);
  const [initialQuestion, setInitialQuestion] = useState<string | undefined>();
  const [isInspectorOpen, setIsInspectorOpen] = useState(false);
  const [isResetting, setIsResetting] = useState(false);
  const [isDemoMode, setIsDemoMode] = useState<boolean>(() => {
    const raw = (process.env.NEXT_PUBLIC_DEMO_MODE || "").trim().toLowerCase();
    return raw === "true" || raw === "1" || raw === "yes";
  });

  useEffect(() => {
    let cancelled = false;
    fetchHealthStatus().then((status) => {
      if (!cancelled && status.ok) {
        setIsDemoMode(status.demoMode);
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleReset = async () => {
    if (isResetting) return;
    const currentId = dataset?.dataset_id;
    setIsResetting(true);
    setDataset(null);
    setInitialQuestion(undefined);
    setIsInspectorOpen(false);

    if (currentId) {
      try {
        await deleteDataset(currentId);
      } catch {
        // Silently tolerate deletion errors; client state is already cleanly reset
      } finally {
        setIsResetting(false);
      }
    } else {
      setIsResetting(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-cream text-charcoal">
      {/* Top Navigation */}
      <Navbar
        hasDataset={!!dataset}
        onReset={handleReset}
        onOpenInspector={() => setIsInspectorOpen(true)}
        mode={activeMode}
        onModeChange={setActiveMode}
      />

      {/* Data Exploration View (kept mounted across mode switches to preserve loaded dataset & chat history) */}
      <div className={activeMode === "exploration" ? "flex-1 flex flex-col" : "hidden"}>
        {!dataset ? (
          <LandingUpload
            onDatasetLoaded={(meta, question) => {
              setDataset(meta);
              setInitialQuestion(question);
            }}
            isDemoMode={isDemoMode}
            onSwitchToProcessMining={() => setActiveMode("process-mining")}
          />
        ) : (
          <div className="flex-1 flex flex-col lg:flex-row overflow-hidden">
            {/* Left Dataset Sidebar */}
            <DatasetSidebar
              dataset={dataset}
              onOpenInspector={() => setIsInspectorOpen(true)}
            />

            {/* Main Analysis Workspace */}
            <AnalysisWorkspace
              dataset={dataset}
              initialQuestion={initialQuestion}
              onDeleteDataset={handleReset}
              isDemoMode={isDemoMode}
              onSwitchToProcessMining={() => setActiveMode("process-mining")}
            />
          </div>
        )}
      </div>

      {/* Event Log Analysis View (kept mounted to preserve uploaded log & results across mode switches) */}
      <div className={activeMode === "process-mining" ? "flex-1 flex flex-col" : "hidden"}>
        <ProcessMiningWorkspace />
      </div>

      {/* Dataset Inspector Modal */}
      {dataset && (
        <DatasetInspector
          dataset={dataset}
          isOpen={isInspectorOpen}
          onClose={() => setIsInspectorOpen(false)}
        />
      )}
    </div>
  );
}
