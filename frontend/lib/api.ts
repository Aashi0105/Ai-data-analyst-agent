import {
  DatasetMetadata,
  AnalyzeResponse,
  Insight,
  DatasetOverview,
  SavedExample,
  ProcessColumnMapping,
  ProcessMiningAnalyzeResponse,
} from "@/types";

// Centralized API base URL configuration
// Accepts: http://localhost:8000, http://localhost:8000/, http://localhost:8000/api
const RAW_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const NORMALIZED_BASE = RAW_URL.replace(/\/+$/, "").replace(/\/api$/, "");
const API_BASE = `${NORMALIZED_BASE}/api`;

/**
 * Wraps fetch to provide user-friendly error messages when the backend server
 * is unreachable or down, while preserving HTTP error details.
 */
async function safeFetch(url: string, options?: RequestInit): Promise<Response> {
  try {
    return await fetch(url, options);
  } catch (err: any) {
    if (err instanceof TypeError || err?.name === "TypeError" || err?.message?.includes("fetch")) {
      throw new Error(
        "Unable to connect to the analysis server. Make sure the FastAPI server is running on port 8000."
      );
    }
    throw err;
  }
}

export async function uploadDataset(file: File): Promise<DatasetMetadata> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await safeFetch(`${API_BASE}/datasets/upload`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Failed to upload dataset" }));
    const uploadErr: Error & { status?: number } = new Error(
      err.detail || `Upload failed with status ${res.status}`
    );
    uploadErr.status = res.status;
    throw uploadErr;
  }

  return res.json();
}

export async function loadSampleDataset(): Promise<DatasetMetadata> {
  const res = await safeFetch(`${API_BASE}/datasets/sample`, {
    method: "POST",
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Failed to load sample dataset" }));
    throw new Error(err.detail || `Failed to load sample dataset (HTTP ${res.status})`);
  }

  return res.json();
}

export async function getDataset(datasetId: string): Promise<DatasetMetadata> {
  const res = await safeFetch(`${API_BASE}/datasets/${datasetId}`, {
    method: "GET",
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Dataset not found" }));
    throw new Error(err.detail || "Dataset not found");
  }

  return res.json();
}

export async function analyzeQuery(datasetId: string, question: string): Promise<AnalyzeResponse> {
  const res = await safeFetch(`${API_BASE}/analyze`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      dataset_id: datasetId,
      question: question.trim(),
    }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    if (res.status === 429 || err.error === "quota_exceeded") {
      const quotaErr: Error & { isQuota?: boolean; errorType?: string; status?: number } = new Error(
        err.message || "AI analysis is temporarily unavailable because the current API usage limit has been reached."
      );
      quotaErr.isQuota = true;
      quotaErr.errorType = "quota_exceeded";
      quotaErr.status = res.status;
      throw quotaErr;
    }
    const apiErr: Error & { status?: number } = new Error(
      err.detail || err.message || `Analysis request failed (HTTP ${res.status})`
    );
    apiErr.status = res.status;
    throw apiErr;
  }

  return res.json();
}

export async function deleteDataset(datasetId: string): Promise<boolean> {
  try {
    const res = await safeFetch(`${API_BASE}/datasets/${datasetId}`, {
      method: "DELETE",
    });
    return res.ok;
  } catch {
    return false;
  }
}

export interface HealthStatus {
  ok: boolean;
  demoMode: boolean;
}

export async function fetchHealthStatus(): Promise<HealthStatus> {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) {
      return { ok: false, demoMode: false };
    }
    const data: { demo_mode?: unknown } = await res.json().catch(() => ({}));
    return {
      ok: true,
      demoMode: data.demo_mode === true,
    };
  } catch {
    return { ok: false, demoMode: false };
  }
}

export async function checkBackendHealth(): Promise<boolean> {
  const status = await fetchHealthStatus();
  return status.ok;
}

export async function getDatasetInsights(datasetId: string): Promise<Insight[]> {
  const res = await safeFetch(`${API_BASE}/datasets/${datasetId}/insights`, {
    method: "GET",
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Failed to fetch insights" }));
    throw new Error(err.detail || "Failed to fetch insights");
  }

  return res.json();
}

export async function getDatasetOverview(datasetId: string): Promise<DatasetOverview> {
  const res = await safeFetch(`${API_BASE}/datasets/${datasetId}/overview`, {
    method: "GET",
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Failed to fetch dataset overview" }));
    throw new Error(err.detail || "Failed to fetch dataset overview");
  }

  return res.json();
}

export async function getExamples(): Promise<SavedExample[]> {
  const res = await safeFetch(`${API_BASE}/examples`, {
    method: "GET",
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Failed to fetch saved examples" }));
    throw new Error(err.detail || `Failed to fetch examples (HTTP ${res.status})`);
  }

  return res.json();
}

export async function analyzeProcessMining(
  file: File,
  mapping?: Partial<ProcessColumnMapping>
): Promise<ProcessMiningAnalyzeResponse> {
  const formData = new FormData();
  formData.append("file", file);

  if (mapping?.case_id && mapping.case_id.trim()) {
    formData.append("case_id", mapping.case_id.trim());
  }
  if (mapping?.activity && mapping.activity.trim()) {
    formData.append("activity", mapping.activity.trim());
  }
  if (mapping?.timestamp && mapping.timestamp.trim()) {
    formData.append("timestamp", mapping.timestamp.trim());
  }

  const res = await safeFetch(`${NORMALIZED_BASE}/process-mining/analyze`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    let detailMessage = `Process mining request failed (HTTP ${res.status})`;
    try {
      const parsed: unknown = await res.json();
      if (parsed && typeof parsed === "object" && "detail" in parsed) {
        const detail = (parsed as { detail?: unknown }).detail;
        if (typeof detail === "string" && detail.trim()) {
          detailMessage = detail;
        }
      }
    } catch {
      // Retain HTTP status fallback message when response body is not JSON
    }
    throw new Error(detailMessage);
  }

  return (await res.json()) as ProcessMiningAnalyzeResponse;
}
