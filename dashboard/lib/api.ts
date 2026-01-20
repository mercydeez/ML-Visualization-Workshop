/**
 * API Client for ML Visualization Dashboard
 */

// For client-side fetching, always use localhost since browser runs on host machine
// Server-side would need the Docker service name, but we're doing client-side only
const API_BASE = typeof window !== 'undefined' 
  ? 'http://localhost:8000'  // Client-side (browser)
  : process.env.NEXT_PUBLIC_API_URL || 'http://ml-api:8000';  // Server-side (container)

/**
 * Sampling comparison result from Part 1
 */
export interface SamplingResult {
  sampling_strategy: string;
  sample_size: number;
  training_samples: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
  average_precision: number;
  training_time_seconds: number;
}

/**
 * Active learning iteration result from Part 2
 */
export interface ActiveLearningResult {
  iteration: number;
  training_samples: number;
  pool_remaining?: number;
  sampling_method: string;
  f1_score: number;
  roc_auc: number;
  precision: number;
  recall: number;
  training_time: number;
  class_1_in_train?: number;
  class_1_ratio?: number;
  avg_entropy_selected?: number;
}

/**
 * Uncertainty point for scatter plot visualization
 */
export interface UncertaintyPoint {
  amount: number;
  entropy: number;
  iteration: number;
  is_high_risk_country: number;
  sender_account_age_days: number;
  is_international: number;
  transaction_hour: number;
}

/**
 * Dataset statistics
 */
export interface DataStats {
  total_records: number;
  features: number;
  class_distribution: {
    normal: number;
    laundered: number;
  };
  fraud_rate: number;
  imbalance_ratio: string;
  amount_stats: {
    mean: number;
    median: number;
    max: number;
    min: number;
    std: number;
  };
  date_range: {
    start: string;
    end: string;
  };
}

/**
 * API Health status
 */
export interface HealthStatus {
  api: string;
  data_available: boolean;
  part1_results: boolean;
  part2_results: boolean;
  uncertainty_data: boolean;
  ready: boolean;
}

/**
 * Fetch Part 1 sampling comparison summary
 */
export async function fetchPart1Summary(): Promise<SamplingResult[]> {
  const res = await fetch(`${API_BASE}/api/part1/summary`);
  if (!res.ok) {
    throw new Error('Failed to fetch Part 1 summary');
  }
  return res.json();
}

/**
 * Fetch Part 2 active learning results
 */
export async function fetchPart2Results(): Promise<ActiveLearningResult[]> {
  const res = await fetch(`${API_BASE}/api/part2/results`);
  if (!res.ok) {
    throw new Error('Failed to fetch Part 2 results');
  }
  return res.json();
}

/**
 * Fetch uncertainty visualization data
 */
export async function fetchUncertaintyData(iteration?: number): Promise<UncertaintyPoint[]> {
  const url = iteration !== undefined 
    ? `${API_BASE}/api/part2/uncertainty?iteration=${iteration}`
    : `${API_BASE}/api/part2/uncertainty`;
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error('Failed to fetch uncertainty data');
  }
  return res.json();
}

/**
 * Fetch dataset statistics
 */
export async function fetchDataStats(): Promise<DataStats> {
  const res = await fetch(`${API_BASE}/api/data/stats`);
  if (!res.ok) {
    throw new Error('Failed to fetch data stats');
  }
  return res.json();
}

/**
 * Check API health
 */
export async function checkHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) {
    throw new Error('API health check failed');
  }
  return res.json();
}
