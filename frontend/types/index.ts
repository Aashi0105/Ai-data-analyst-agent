export interface ColumnSchema {
  column: string;
  type: string;
  missing_count: number;
  missing_pct: number;
}

export interface NumericColumnStats {
  count: number;
  missing_count: number;
  missing_pct: number;
  min?: number | null;
  max?: number | null;
  mean?: number | null;
  median?: number | null;
  std?: number | null;
  q25?: number | null;
  q75?: number | null;
}

export interface CategoryFrequency {
  value: string;
  count: number;
  pct: number;
}

export interface CategoricalColumnStats {
  count: number;
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  top_categories: CategoryFrequency[];
}

export interface DateColumnStats {
  count: number;
  missing_count: number;
  missing_pct: number;
  min_date?: string | null;
  max_date?: string | null;
}

export interface ColumnProfile {
  name: string;
  dtype: string;
  semantic_type: "numeric" | "categorical" | "datetime" | "boolean" | "text" | "empty";
  missing_count: number;
  missing_pct: number;
  numeric_stats?: NumericColumnStats | null;
  categorical_stats?: CategoricalColumnStats | null;
  date_stats?: DateColumnStats | null;
}

export interface DataQualityWarning {
  code: string;
  column?: string | null;
  message: string;
  severity: "info" | "warning" | "critical";
}

export interface DatasetProfile {
  num_rows: number;
  num_cols: number;
  total_missing: number;
  missing_cell_pct: number;
  duplicate_rows: number;
  duplicate_row_pct: number;
  columns: string[];
  column_profiles: Record<string, ColumnProfile>;
  warnings: DataQualityWarning[];
}

export interface ColumnInsight {
  column: string;
  inferred_meaning: string;
}

export interface DatasetUnderstanding {
  overview: string;
  column_insights: ColumnInsight[];
  analytical_potential: string;
  data_quality_notes: string;
  suggested_questions: string[];
  status: "generated" | "fallback";
}

export interface InsightEvidence {

  metric_name: string;
  relevant_columns: string[];
  key_figures: Record<string, any>;
  sample_size?: number | null;
  comparison_basis?: string | null;
}

export interface Insight {
  id: string;
  type: "segmentation" | "trend" | "outlier" | "correlation" | "data_quality";
  headline: string;
  explanation: string;
  why_it_matters: string;
  uncertainty_or_limitations?: string | null;
  evidence: InsightEvidence;
  visualization?: VisualizationData | null;
  suggested_query?: string | null;
  score: number;
}

export interface KeyField {
  name: string;
  meaning: string;
  type_info?: string | null;
  role?: "identifier" | "metric" | "dimension" | "temporal" | "attribute" | string | null;
}

export interface AnalysisOpportunity {
  title: string;
  description: string;
  business_value: string;
  sample_question?: string | null;
}

export interface PredictionCandidate {
  task: string;
  target_variable?: string | null;
  prerequisites: string;
  feasibility: "Feasible for exploration" | "Feasible with caveats" | "Requires additional data" | "Not currently supported by the data" | "Low feasibility" | string;
  missing_elements: string[];
}

export interface DatasetOverview {
  domain: string;
  domain_confidence: "high" | "medium" | "low" | string;
  domain_rationale?: string | null;
  summary_paragraph: string;
  row_meaning: string;
  size_and_coverage: string;
  key_fields: KeyField[];
  what_we_can_learn: AnalysisOpportunity[];
  potential_predictions: PredictionCandidate[];
  prediction_limitations: string;
  status: "deterministic" | "synthesized";
}

export interface DatasetMetadata {
  dataset_id: string;
  filename: string;
  num_rows: number;
  num_cols: number;
  total_missing: number;
  duplicate_rows: number;
  columns: string[];
  dtypes: Record<string, string>;
  schema: ColumnSchema[];
  preview: Record<string, any>[];
  profile?: DatasetProfile;
  understanding?: DatasetUnderstanding;
  insights?: Insight[];
  overview?: DatasetOverview;
}


export interface TableData {
  columns: string[];
  rows: Record<string, any>[];
}

export interface VisualizationData {
  chart_type: "Bar Chart" | "Line Chart" | "Scatter Plot" | "Histogram" | string;
  data: Record<string, any>[];
  x_key: string;
  y_keys: string[];
  title: string;
}

export interface AnswerEvidence {
  metric_name?: string | null;
  aggregation_type: string;
  is_additive: boolean;
  total_value?: number | null;
  denominator_description?: string | null;
  top_contributor?: string | null;
  top_value?: number | null;
  top_share_pct?: number | null;
  runner_up?: string | null;
  runner_up_value?: number | null;
  runner_up_share_pct?: number | null;
  bottom_contributor?: string | null;
  bottom_value?: number | null;
  disparity_ratio?: number | null;
  disparity_difference?: number | null;
  num_groups?: number | null;
  sample_size?: number | null;
  baseline_value?: number | null;
  baseline_description?: string | null;
  key_figures?: Record<string, any>;
  limitation_notes?: string | null;
}

export interface AnswerExplanation {
  finding: string;
  evidence: AnswerEvidence;
  interpretation: string;
  uncertainty_or_limitations?: string | null;
  next_steps: string[];
  status: "deterministic" | "synthesized";
}

export interface AnalyzeResponse {
  question: string;
  code: string;
  validation_status: "passed" | "failed";
  validation_message: string;
  execution_status: "passed" | "failed";
  error_message?: string | null;
  result_type?: "scalar" | "dataframe" | "series" | "dict" | "list" | "other" | null;
  formatted_result?: string | null;
  table_data?: TableData | null;
  visualization?: VisualizationData | null;
  execution_time_ms: number;
  explanation?: AnswerExplanation | null;
  quota_exhausted?: boolean;
  session_limit_reached?: boolean;
  examples_available?: boolean;
  message?: string;
  result?: any;
  chart?: any;
}

export interface SavedExample {
  question: string;
  answer_text: string;
  chart_type: string;
  chart_data?: VisualizationData | any;
  label: string;
  is_example: boolean;
}

export interface HistoryItem {
  id: string;
  question: string;
  timestamp: string;
  response: AnalyzeResponse;
}

export type AppMode = "exploration" | "process-mining";

export interface ProcessColumnMapping {
  case_id: string;
  activity: string;
  timestamp: string;
}

export interface ProcessVariant {
  variant: string[];
  path: string;
  case_count: number;
  percentage: number;
}

export interface CaseDurationStats {
  average: number;
  median: number;
}

export interface ProcessTransition {
  source: string;
  target: string;
  avg_waiting_seconds: number;
  frequency: number;
}

export interface ProcessReworkItem {
  activity: string;
  affected_cases: number;
}

export interface ProcessRecommendation {
  action: string;
  metric_basis: string;
}

export interface ProcessMiningInsights {
  available: boolean;
  status: "available" | "unavailable";
  message?: string | null;
  summary?: string | null;
  recommendations: ProcessRecommendation[];
  validation_errors: string[];
}

export interface ProcessMiningAnalyzeResponse {
  total_cases: number;
  total_events: number;
  top_variants: ProcessVariant[];
  case_duration_seconds: CaseDurationStats;
  transitions: ProcessTransition[];
  top_bottlenecks: ProcessTransition[];
  rework: ProcessReworkItem[];
  insights: ProcessMiningInsights;
}
