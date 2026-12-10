"use client";

import React, { useRef, useState } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from "recharts";
import {
  UploadCloud,
  Sparkles,
  AlertCircle,
  Loader2,
  GitBranch,
  Clock,
  Activity,
  Hash,
  Repeat,
  Lightbulb,
  CheckCircle2,
  Info,
} from "lucide-react";
import {
  ProcessColumnMapping,
  ProcessMiningAnalyzeResponse,
  ProcessTransition,
} from "@/types";
import { analyzeProcessMining } from "@/lib/api";
import { extractCsvHeadersFromChunk } from "@/lib/csvHeader";
import {
  SYNTHETIC_SAMPLE_EVENT_LOG_CSV,
  SYNTHETIC_SAMPLE_FILENAME,
} from "@/lib/sampleEventLog";

const MAX_FILE_SIZE_MB = 25;
const MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024;

interface BottleneckChartRow {
  transitionLabel: string;
  shortLabel: string;
  avg_waiting_seconds: number;
  frequency: number;
}

interface CustomTooltipPayloadItem {
  payload?: BottleneckChartRow;
}

interface CustomTooltipProps {
  active?: boolean;
  payload?: CustomTooltipPayloadItem[];
}

function formatDurationHuman(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0 s";
  const fmt = (val: number): string => {
    const rounded = Math.round(val * 10) / 10;
    return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(1);
  };
  if (seconds < 60) return `${fmt(seconds)} s`;
  if (seconds < 3600) return `${fmt(seconds / 60)} min`;
  if (seconds < 86400) return `${fmt(seconds / 3600)} hr`;
  return `${fmt(seconds / 86400)} days`;
}

function truncateLabel(label: string, maxLen: number = 22): string {
  if (label.length <= maxLen) return label;
  return `${label.slice(0, maxLen - 3)}...`;
}

function formatFoundColumns(headers: string[], maxVisible: number = 20): string {
  if (headers.length <= maxVisible) {
    return headers.join(", ");
  }
  const shown = headers.slice(0, maxVisible).join(", ");
  const remaining = headers.length - maxVisible;
  return `${shown}, and ${remaining} more`;
}

function normalizeHeaderKey(header: string): string {
  return header.trim().toLowerCase().replace(/[\s-]+/g, "_");
}

function pickMatchingHeader(
  headers: string[],
  exactNames: string[],
  usedColumns: Set<string>
): string {
  for (const target of exactNames) {
    const match = headers.find(
      (h) => !usedColumns.has(h) && normalizeHeaderKey(h) === target
    );
    if (match) {
      usedColumns.add(match);
      return match;
    }
  }

  return "";
}

function inferDistinctMappings(headers: string[]): ProcessColumnMapping {
  const used = new Set<string>();
  return {
    case_id: pickMatchingHeader(
      headers,
      ["case_id", "caseid", "case", "order_id", "orderid", "trace_id"],
      used
    ),
    activity: pickMatchingHeader(
      headers,
      ["activity", "event", "event_name", "step", "task", "action"],
      used
    ),
    timestamp: pickMatchingHeader(
      headers,
      ["timestamp", "time", "datetime", "event_time", "date_time", "start_time"],
      used
    ),
  };
}

const BottleneckTooltip: React.FC<CustomTooltipProps> = ({ active, payload }) => {
  if (!active || !payload || payload.length === 0) return null;
  const row = payload[0]?.payload;
  if (!row) return null;

  return (
    <div className="bg-surface border border-editorial-border rounded-md p-3 shadow-sm text-xs text-charcoal max-w-xs">
      <p className="font-mono font-semibold text-charcoal break-words mb-1">
        {row.transitionLabel}
      </p>
      <p className="text-charcoal-muted">
        Avg waiting:{" "}
        <span className="font-mono font-medium text-charcoal">
          {formatDurationHuman(row.avg_waiting_seconds)} ({row.avg_waiting_seconds}s)
        </span>
      </p>
      <p className="text-charcoal-muted">
        Frequency:{" "}
        <span className="font-mono font-medium text-charcoal">
          {row.frequency}
        </span>
      </p>
    </div>
  );
};

export const ProcessMiningWorkspace: React.FC = () => {
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [detectedHeaders, setDetectedHeaders] = useState<string[]>([]);
  const [headerTooLong, setHeaderTooLong] = useState(false);
  const [mapping, setMapping] = useState<ProcessColumnMapping>({
    case_id: "",
    activity: "",
    timestamp: "",
  });
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [result, setResult] = useState<ProcessMiningAnalyzeResponse | null>(null);
  const [isSyntheticSample, setIsSyntheticSample] = useState(false);

  const handleSelectedFile = async (file: File, synthetic: boolean = false) => {
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setErrorMessage("Please upload a CSV (.csv) file.");
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    if (file.size > MAX_FILE_SIZE_BYTES) {
      const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
      setErrorMessage(
        `File is too large (${sizeMb} MB). Maximum allowed CSV upload size is ${MAX_FILE_SIZE_MB} MB.`
      );
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    setErrorMessage(null);
    setHeaderTooLong(false);
    setResult(null);
    setSelectedFile(file);
    setIsSyntheticSample(synthetic);

    try {
      const { headers, headerTooLong: isTooLong } = await extractCsvHeadersFromChunk(file);
      if (isTooLong) {
        setHeaderTooLong(true);
        setDetectedHeaders([]);
        setMapping({ case_id: "", activity: "", timestamp: "" });
        setErrorMessage(
          "The CSV header line is longer than the 64 KB preview chunk and could not be fully read to detect columns."
        );
        return;
      }

      setDetectedHeaders(headers);
      if (headers.length > 0) {
        setMapping(inferDistinctMappings(headers));
      } else {
        setMapping({ case_id: "", activity: "", timestamp: "" });
      }
    } catch {
      setHeaderTooLong(false);
      setDetectedHeaders([]);
      setMapping({ case_id: "", activity: "", timestamp: "" });
      setErrorMessage("Failed to read header columns from the selected CSV file.");
    }
  };

  const handleLoadSyntheticSample = async () => {
    const sampleFile = new File([SYNTHETIC_SAMPLE_EVENT_LOG_CSV], SYNTHETIC_SAMPLE_FILENAME, {
      type: "text/csv",
    });
    await handleSelectedFile(sampleFile, true);
  };

  const handleRunAnalysis = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      setErrorMessage("Please upload a CSV event log or load the synthetic sample log first.");
      return;
    }

    setErrorMessage(null);
    setIsLoading(true);
    try {
      const data = await analyzeProcessMining(selectedFile, mapping);
      setResult(data);
    } catch (err: unknown) {
      const baseMsg =
        err instanceof Error && err.message
          ? err.message
          : "Failed to run process mining analysis.";
      const enrichedMsg =
        baseMsg.includes("Missing required column(s)") && detectedHeaders.length > 0
          ? `${baseMsg} Columns found in your file: ${formatFoundColumns(detectedHeaders, 20)}.`
          : baseMsg;
      setErrorMessage(enrichedMsg);
      setResult(null);
    } finally {
      setIsLoading(false);
    }
  };

  const bottleneckChartData: BottleneckChartRow[] = (result?.top_bottlenecks || []).map(
    (item: ProcessTransition) => {
      const fullLabel = `${item.source} -> ${item.target}`;
      return {
        transitionLabel: fullLabel,
        shortLabel: truncateLabel(fullLabel, 22),
        avg_waiting_seconds: item.avg_waiting_seconds,
        frequency: item.frequency,
      };
    }
  );

  const allMappingsChosen =
    detectedHeaders.length > 0 &&
    detectedHeaders.includes(mapping.case_id) &&
    detectedHeaders.includes(mapping.activity) &&
    detectedHeaders.includes(mapping.timestamp);

  const renderMappingControl = (
    role: keyof ProcessColumnMapping,
    label: string
  ) => {
    const selectId = `pm-mapping-${role}`;
    const currentValue = mapping[role];

    return (
      <div className="space-y-1.5">
        <label
          htmlFor={selectId}
          className="block text-xs font-medium text-charcoal"
        >
          {label}
        </label>

        <select
          id={selectId}
          aria-label={`${label} column mapping`}
          value={currentValue}
          onChange={(e) =>
            setMapping((prev) => ({ ...prev, [role]: e.target.value }))
          }
          disabled={isLoading || detectedHeaders.length === 0}
          className="w-full px-3 py-2 text-xs font-mono text-charcoal bg-cream/60 border border-editorial-border rounded focus:outline-none focus:border-editorial-accent focus:ring-1 focus:ring-editorial-accent disabled:opacity-50"
        >
          <option value="" disabled>
            Select a column
          </option>
          {detectedHeaders.map((col) => (
            <option key={col} value={col}>
              {col}
            </option>
          ))}
        </select>
      </div>
    );
  };

  return (
    <main className="flex-1 flex flex-col px-4 sm:px-8 py-8 max-w-5xl mx-auto w-full">
      {/* Header */}
      <div className="mb-6">
        <span className="text-xs uppercase tracking-widest text-editorial-accent font-medium mb-1.5 block">
          PM4Py Process Mining
        </span>
        <h1 className="text-3xl sm:text-4xl font-serif text-charcoal font-normal tracking-tight mb-2">
          Event Log Analysis
        </h1>
        <p className="text-sm text-charcoal-muted max-w-2xl font-light leading-relaxed">
          Upload a CSV event log, confirm your case, activity, and timestamp column mapping, and inspect process variants, bottleneck waiting times, rework, and grounded recommendations.
        </p>
      </div>

      {/* Upload & Column Mapping Card */}
      <section className="border border-editorial-border rounded-lg bg-surface p-5 sm:p-6 shadow-sm space-y-5">
        <div
          role="button"
          tabIndex={0}
          aria-label="Upload CSV event log file"
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            if (e.dataTransfer.files && e.dataTransfer.files[0]) {
              void handleSelectedFile(e.dataTransfer.files[0], false);
            }
          }}
          onClick={() => fileInputRef.current?.click()}
          className={`w-full border border-dashed rounded-lg p-6 text-center cursor-pointer transition-all duration-200 ${
            isDragging
              ? "border-editorial-accent bg-editorial-hover"
              : "border-editorial-border bg-cream/30 hover:border-charcoal-subtle hover:bg-editorial-hover/60"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv"
            aria-label="Event log CSV file input"
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files[0]) {
                void handleSelectedFile(e.target.files[0], false);
              }
            }}
          />

          <div className="flex flex-col items-center justify-center space-y-2">
            <div className="w-10 h-10 rounded-full bg-cream border border-editorial-border flex items-center justify-center text-charcoal-muted">
              <UploadCloud className="w-5 h-5" />
            </div>
            {selectedFile ? (
              <div className="space-y-1">
                <p className="text-sm font-medium text-charcoal">
                  Selected: <span className="font-mono">{selectedFile.name}</span>
                  {isSyntheticSample && (
                    <span className="ml-2 inline-flex items-center px-2 py-0.5 rounded text-[10px] font-medium bg-cream border border-editorial-border text-charcoal-muted">
                      Synthetic Sample Data
                    </span>
                  )}
                </p>
                <p className="text-xs text-charcoal-muted">
                  {detectedHeaders.length > 0
                    ? `Detected ${detectedHeaders.length} columns from file header`
                    : "Enter column names below or upload another CSV"}
                </p>
              </div>
            ) : (
              <div className="space-y-1">
                <p className="text-sm font-medium text-charcoal">
                  Drop your event log CSV here{" "}
                  <span className="text-charcoal-subtle font-normal">or</span> Choose a file
                </p>
                <p className="text-xs text-charcoal-muted font-light">
                  Requires case ID, activity, and timestamp columns (up to {MAX_FILE_SIZE_MB} MB)
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Upload / Synthetic Sample Controls */}
        <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={isLoading}
              className="px-4 py-2 bg-surface hover:bg-editorial-hover text-charcoal border border-editorial-border text-xs font-medium rounded transition flex items-center space-x-2 disabled:opacity-50"
            >
              <UploadCloud className="w-3.5 h-3.5" />
              <span>Choose CSV file</span>
            </button>

            <button
              type="button"
              onClick={() => void handleLoadSyntheticSample()}
              disabled={isLoading}
              className="px-4 py-2 bg-surface hover:bg-editorial-hover text-editorial-accent border border-editorial-accent text-xs font-medium rounded transition flex items-center space-x-2 disabled:opacity-50"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>Load synthetic sample log</span>
            </button>
          </div>

          <span className="text-[11px] text-charcoal-subtle">
            Only the first 64 KB is read locally to detect header columns.
          </span>
        </div>

        {/* Column Mapping Confirmation & Submit */}
        {selectedFile && (
          <form
            onSubmit={handleRunAnalysis}
            className="pt-4 border-t border-editorial-border space-y-4"
          >
            <div>
              <h2 className="text-xs uppercase tracking-wider font-semibold text-charcoal-subtle">
                Confirm or Edit Column Mapping
              </h2>
              <p className="text-xs text-charcoal-muted mt-0.5">
                Map your CSV columns to the three required process-mining fields before running analysis.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              {renderMappingControl("case_id", "Case ID")}
              {renderMappingControl("activity", "Activity")}
              {renderMappingControl("timestamp", "Timestamp")}
            </div>

            {detectedHeaders.length === 0 && (
              <p className="text-xs text-amber-800">
                {headerTooLong
                  ? "The CSV header row exceeds 64 KB, so column headers could not be detected locally."
                  : "No CSV header columns were detected in the first 64 KB of this file."}
              </p>
            )}

            <div className="flex justify-end">
              <button
                type="submit"
                disabled={isLoading || !allMappingsChosen}
                className="w-full sm:w-auto px-6 py-2.5 bg-editorial-accent hover:bg-editorial-sage text-surface text-xs font-medium tracking-wide uppercase rounded shadow-sm transition flex items-center justify-center space-x-2 disabled:opacity-50"
              >
                {isLoading ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Analyzing Event Log...</span>
                  </>
                ) : (
                  <>
                    <GitBranch className="w-4 h-4" />
                    <span>Run Process Analysis</span>
                  </>
                )}
              </button>
            </div>
          </form>
        )}
      </section>

      {/* Error State */}
      {errorMessage && !isLoading && (
        <div
          role="alert"
          className="mt-6 p-4 rounded-lg border border-red-200 bg-red-50/80 text-red-900 text-xs flex items-start space-x-2.5"
        >
          <AlertCircle className="w-4 h-4 text-red-700 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <span className="font-semibold block">Process Mining Error</span>
            <p className="leading-relaxed">{errorMessage}</p>
          </div>
        </div>
      )}

      {/* Loading State */}
      {isLoading && (
        <div className="mt-6 p-10 border border-editorial-border rounded-lg bg-surface flex flex-col items-center justify-center space-y-3">
          <Loader2 className="w-6 h-6 animate-spin text-editorial-accent" />
          <p className="text-sm font-medium text-charcoal">
            Running process discovery &amp; bottleneck calculation...
          </p>
          <p className="text-xs text-charcoal-muted font-light">
            Computing variants, waiting times, rework, and verifying AI insights.
          </p>
        </div>
      )}

      {/* Empty Onboarding State (no file uploaded yet) */}
      {!selectedFile && !isLoading && !errorMessage && (
        <div className="mt-6 p-8 border border-editorial-border rounded-lg bg-cream/40 text-center space-y-2">
          <p className="text-sm font-medium text-charcoal">
            No event log loaded yet
          </p>
          <p className="text-xs text-charcoal-muted max-w-md mx-auto leading-relaxed">
            Upload your own CSV event log above or click{" "}
            <span className="font-medium text-editorial-accent">Load synthetic sample log</span>{" "}
            to explore process variants, bottlenecks, and rework metrics.
          </p>
        </div>
      )}

      {/* Results Dashboard */}
      {result && !isLoading && (
        <div className="mt-6 space-y-6">
          {/* 1. Key Stats Cards */}
          <section aria-label="Key process metrics" className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
            <div className="p-4 rounded-lg border border-editorial-border bg-surface shadow-sm">
              <div className="flex items-center justify-between text-charcoal-subtle mb-1">
                <span className="text-[11px] uppercase tracking-wider font-semibold">Total Cases</span>
                <Hash className="w-3.5 h-3.5 text-editorial-accent" />
              </div>
              <p className="text-2xl font-serif text-charcoal font-medium">
                {result.total_cases.toLocaleString()}
              </p>
            </div>

            <div className="p-4 rounded-lg border border-editorial-border bg-surface shadow-sm">
              <div className="flex items-center justify-between text-charcoal-subtle mb-1">
                <span className="text-[11px] uppercase tracking-wider font-semibold">Total Events</span>
                <Activity className="w-3.5 h-3.5 text-editorial-accent" />
              </div>
              <p className="text-2xl font-serif text-charcoal font-medium">
                {result.total_events.toLocaleString()}
              </p>
            </div>

            <div className="p-4 rounded-lg border border-editorial-border bg-surface shadow-sm">
              <div className="flex items-center justify-between text-charcoal-subtle mb-1">
                <span className="text-[11px] uppercase tracking-wider font-semibold">Avg Duration</span>
                <Clock className="w-3.5 h-3.5 text-editorial-accent" />
              </div>
              <p className="text-2xl font-serif text-charcoal font-medium">
                {formatDurationHuman(result.case_duration_seconds.average)}
              </p>
              <p className="text-[11px] font-mono text-charcoal-muted mt-0.5">
                {result.case_duration_seconds.average.toLocaleString()}s
              </p>
            </div>

            <div className="p-4 rounded-lg border border-editorial-border bg-surface shadow-sm">
              <div className="flex items-center justify-between text-charcoal-subtle mb-1">
                <span className="text-[11px] uppercase tracking-wider font-semibold">Median Duration</span>
                <Clock className="w-3.5 h-3.5 text-editorial-accent" />
              </div>
              <p className="text-2xl font-serif text-charcoal font-medium">
                {formatDurationHuman(result.case_duration_seconds.median)}
              </p>
              <p className="text-[11px] font-mono text-charcoal-muted mt-0.5">
                {result.case_duration_seconds.median.toLocaleString()}s
              </p>
            </div>
          </section>

          {/* 2. Bottleneck Bar Chart */}
          <section className="p-5 rounded-lg border border-editorial-border bg-surface shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
              <div>
                <h2 className="text-xs font-semibold uppercase tracking-wider text-charcoal-subtle">
                  Top Bottleneck Transitions (Average Waiting Time)
                </h2>
                <p className="text-xs text-charcoal-muted mt-0.5">
                  Transitions sorted by longest average handoff wait in seconds.
                </p>
              </div>
              <span className="text-[10px] text-charcoal-muted px-2 py-0.5 rounded border border-editorial-border bg-cream">
                Bar Chart
              </span>
            </div>

            {bottleneckChartData.length === 0 ? (
              <div className="p-6 rounded border border-editorial-border bg-cream/40 text-xs text-charcoal-muted flex items-center space-x-2">
                <Info className="w-4 h-4 text-editorial-accent shrink-0" />
                <span>
                  No consecutive activity transitions or bottlenecks detected (all cases contain a single event).
                </span>
              </div>
            ) : (
              <div className="w-full h-72 bg-surface border border-editorial-border rounded-lg p-3">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={bottleneckChartData}
                    margin={{ top: 10, right: 16, left: 10, bottom: 28 }}
                  >
                    <CartesianGrid
                      strokeDasharray="3 3"
                      stroke="var(--border)"
                      vertical={false}
                    />
                    <XAxis
                      dataKey="shortLabel"
                      stroke="var(--muted)"
                      fontSize={11}
                      tickLine={false}
                      interval={0}
                      angle={bottleneckChartData.length > 1 ? -12 : 0}
                      textAnchor={bottleneckChartData.length > 1 ? "end" : "middle"}
                    />
                    <YAxis
                      stroke="var(--muted)"
                      fontSize={11}
                      tickLine={false}
                      axisLine={false}
                      tickFormatter={(val: number) => formatDurationHuman(val)}
                    />
                    <Tooltip content={<BottleneckTooltip />} />
                    <Bar
                      dataKey="avg_waiting_seconds"
                      fill="var(--accent)"
                      barSize={bottleneckChartData.length === 1 ? 56 : undefined}
                      maxBarSize={72}
                      radius={[3, 3, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </section>

          {/* 3. Top Process Variants Table */}
          <section className="p-5 rounded-lg border border-editorial-border bg-surface shadow-sm">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-charcoal-subtle mb-3">
              Top Process Variants (Top 5)
            </h2>
            {result.top_variants.length === 0 ? (
              <p className="text-xs text-charcoal-muted">No process variants found.</p>
            ) : (
              <div className="overflow-x-auto border border-editorial-border rounded">
                <table className="w-full text-xs text-left">
                  <thead className="bg-cream border-b border-editorial-border text-charcoal font-semibold">
                    <tr>
                      <th className="py-2.5 px-3 w-12">#</th>
                      <th className="py-2.5 px-3">Variant Path</th>
                      <th className="py-2.5 px-3 text-right">Cases</th>
                      <th className="py-2.5 px-3 text-right">Share</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-editorial-border/60">
                    {result.top_variants.map((v, idx) => (
                      <tr key={v.path} className="hover:bg-editorial-hover/50">
                        <td className="py-2.5 px-3 font-mono text-charcoal-subtle">
                          {idx + 1}
                        </td>
                        <td className="py-2.5 px-3 font-mono text-charcoal break-words">
                          {v.path}
                        </td>
                        <td className="py-2.5 px-3 font-mono text-right text-charcoal">
                          {v.case_count}
                        </td>
                        <td className="py-2.5 px-3 font-mono text-right text-charcoal-muted">
                          {v.percentage.toFixed(2)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {/* 4. Rework Summary */}
          <section className="p-5 rounded-lg border border-editorial-border bg-surface shadow-sm">
            <div className="flex items-center space-x-2 mb-3">
              <Repeat className="w-4 h-4 text-editorial-accent" />
              <h2 className="text-xs font-semibold uppercase tracking-wider text-charcoal-subtle">
                Within-Case Rework
              </h2>
            </div>
            {result.rework.length === 0 ? (
              <p className="text-xs text-charcoal-muted">
                No within-case rework detected (no activities repeated inside the same case).
              </p>
            ) : (
              <div className="flex flex-wrap gap-2">
                {result.rework.map((item) => (
                  <div
                    key={item.activity}
                    className="px-3 py-1.5 rounded border border-editorial-border bg-cream/60 text-xs flex items-center space-x-2"
                  >
                    <span className="font-mono font-medium text-charcoal">{item.activity}</span>
                    <span className="text-charcoal-muted">
                      {item.affected_cases} {item.affected_cases === 1 ? "case" : "cases"}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </section>

          {/* 5. AI Summary & Recommendations */}
          <section className="p-5 rounded-lg border border-editorial-border bg-surface shadow-sm space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center space-x-2">
                <Sparkles className="w-4 h-4 text-editorial-accent" />
                <h2 className="text-xs font-semibold uppercase tracking-wider text-charcoal-subtle">
                  AI Process Insights &amp; Recommendations
                </h2>
              </div>

              {result.insights.available ? (
                <span className="inline-flex items-center space-x-1 px-2 py-0.5 rounded text-[10px] font-mono bg-emerald-50 text-emerald-800 border border-emerald-200">
                  <CheckCircle2 className="w-3 h-3" />
                  <span>Verified Against Metrics</span>
                </span>
              ) : (
                <span className="inline-flex items-center space-x-1 px-2 py-0.5 rounded text-[10px] font-mono bg-amber-50 text-amber-900 border border-amber-200">
                  <AlertCircle className="w-3 h-3" />
                  <span>Insights unavailable</span>
                </span>
              )}
            </div>

            {!result.insights.available ? (
              <div className="p-4 rounded-lg border border-amber-200 bg-amber-50/70 text-amber-950 text-xs space-y-1">
                <p className="font-medium">
                  AI insights unavailable — deterministic process-mining metrics above remain complete and verified.
                </p>
                {result.insights.message && (
                  <p className="text-amber-800">Status: {result.insights.message}</p>
                )}
              </div>
            ) : (
              <div className="space-y-4">
                {result.insights.summary && (
                  <div className="p-4 rounded-lg bg-cream/40 border border-editorial-border">
                    <span className="text-[10px] font-mono uppercase tracking-wider text-charcoal-subtle block mb-1">
                      Stakeholder Summary
                    </span>
                    <p className="text-sm text-charcoal leading-relaxed">
                      {result.insights.summary}
                    </p>
                  </div>
                )}

                {result.insights.recommendations.length > 0 && (
                  <div className="space-y-2.5">
                    <span className="text-[10px] font-mono uppercase tracking-wider text-charcoal-subtle block">
                      Recommended Actions to Investigate
                    </span>
                    <div className="grid grid-cols-1 gap-2.5">
                      {result.insights.recommendations.map((rec, idx) => (
                        <div
                          key={`${rec.metric_basis}-${idx}`}
                          className="p-3.5 rounded-lg border border-editorial-border bg-surface space-y-1.5"
                        >
                          <div className="flex items-start space-x-2">
                            <Lightbulb className="w-4 h-4 text-editorial-accent shrink-0 mt-0.5" />
                            <p className="text-xs sm:text-sm text-charcoal font-medium leading-snug">
                              {rec.action}
                            </p>
                          </div>
                          <div className="pl-6">
                            <span className="inline-block px-2 py-0.5 rounded bg-cream border border-editorial-border font-mono text-[11px] text-charcoal-muted">
                              {rec.metric_basis}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </section>
        </div>
      )}
    </main>
  );
};
