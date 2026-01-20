'use client';

import { useState, useEffect } from 'react';
import { SamplingComparison } from './components/SamplingComparison';
import { ActiveLearningProgress } from './components/ActiveLearningProgress';
import { UncertaintyHeatmap } from './components/UncertaintyHeatmap';
import { ConfidenceDistribution } from './components/ConfidenceDistribution';
import { ModelPerformanceChart } from './components/ModelPerformanceChart';
import { 
  fetchPart1Summary, 
  fetchPart2Results, 
  fetchUncertaintyData,
  fetchDataStats,
  SamplingResult,
  ActiveLearningResult,
  UncertaintyPoint,
  DataStats
} from '@/lib/api';
import { Database, Brain, Target, TrendingUp, AlertCircle } from 'lucide-react';

export default function Home() {
  const [activeTab, setActiveTab] = useState<'part1' | 'part2'>('part1');
  const [part1Data, setPart1Data] = useState<SamplingResult[]>([]);
  const [part2Data, setPart2Data] = useState<ActiveLearningResult[]>([]);
  const [uncertaintyData, setUncertaintyData] = useState<UncertaintyPoint[]>([]);
  const [dataStats, setDataStats] = useState<DataStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadData() {
      try {
        setLoading(true);
        setError(null);
        
        const [stats, p1, p2, uncertainty] = await Promise.all([
          fetchDataStats(),
          fetchPart1Summary(),
          fetchPart2Results(),
          fetchUncertaintyData()
        ]);
        
        setDataStats(stats);
        setPart1Data(p1);
        setPart2Data(p2);
        setUncertaintyData(uncertainty);
      } catch (err) {
        console.error('Error loading data:', err);
        const errorMessage = err instanceof Error ? err.message : String(err);
        setError(`Failed to load data: ${errorMessage}. Make sure the API is running at http://localhost:8000`);
      } finally {
        setLoading(false);
      }
    }
    loadData();
  }, []);

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-gray-50">
        <div className="text-center">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600 mx-auto"></div>
          <p className="mt-4 text-gray-600">Loading experiment results...</p>
          <p className="mt-2 text-sm text-gray-400">Connecting to API at localhost:8000</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-gray-50 p-4">
        <div className="card max-w-lg text-center">
          <div className="text-red-500 mb-4">
            <AlertCircle className="h-12 w-12 mx-auto" />
          </div>
          <h2 className="text-xl font-semibold text-gray-800 mb-2">Data Not Available</h2>
          <p className="text-gray-600 mb-4">{error}</p>
          <div className="bg-gray-50 rounded-lg p-4 text-left">
            <p className="text-sm font-medium text-gray-700 mb-2">To run the experiments:</p>
            <code className="block bg-gray-800 text-green-400 px-3 py-2 rounded text-sm">
              docker-compose up --build
            </code>
            <p className="text-xs text-gray-500 mt-2">
              This will generate data, run ML experiments, and start the API.
            </p>
          </div>
          <button 
            onClick={() => window.location.reload()}
            className="mt-4 btn-primary"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white shadow-sm border-b border-gray-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
            <div>
              <h1 className="text-2xl font-bold text-gray-900">
                ML Visualization Workshop
              </h1>
              <p className="text-sm text-gray-500 mt-1">
                Sampling Strategies & Active Learning for Money Laundering Detection
              </p>
            </div>
            
            {/* Stats Pills */}
            {dataStats && (
              <div className="flex flex-wrap gap-3">
                <div className="flex items-center gap-2 bg-gray-100 px-3 py-1.5 rounded-full">
                  <Database className="h-4 w-4 text-gray-500" />
                  <span className="text-sm font-medium">
                    {(dataStats.total_records / 1000000).toFixed(1)}M records
                  </span>
                </div>
                <div className="flex items-center gap-2 bg-red-50 px-3 py-1.5 rounded-full">
                  <Target className="h-4 w-4 text-red-500" />
                  <span className="text-sm font-medium text-red-700">
                    {dataStats.fraud_rate}% fraud
                  </span>
                </div>
                <div className="flex items-center gap-2 bg-blue-50 px-3 py-1.5 rounded-full">
                  <span className="text-sm font-medium text-blue-700">
                    Imbalance {dataStats.imbalance_ratio}
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Tab Navigation */}
      <div className="bg-white border-b border-gray-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <nav className="flex gap-8">
            <button
              onClick={() => setActiveTab('part1')}
              className={`py-4 px-1 border-b-2 font-medium text-sm transition-colors flex items-center gap-2 ${
                activeTab === 'part1'
                  ? 'border-primary-500 text-primary-600'
                  : 'border-transparent text-gray-500 hover:text-gray-700 hover:border-gray-300'
              }`}
            >
              <Brain className="h-4 w-4" />
              Part 1: Sampling Strategies
            </button>
            <button
              onClick={() => setActiveTab('part2')}
              className={`py-4 px-1 border-b-2 font-medium text-sm transition-colors flex items-center gap-2 ${
                activeTab === 'part2'
                  ? 'border-primary-500 text-primary-600'
                  : 'border-transparent text-gray-500 hover:text-gray-700 hover:border-gray-300'
              }`}
            >
              <TrendingUp className="h-4 w-4" />
              Part 2: Active Learning
            </button>
          </nav>
        </div>
      </div>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {activeTab === 'part1' ? (
          <div className="space-y-8">
            {/* Part 1 Content */}
            <section>
              <h2 className="text-xl font-semibold text-gray-800 mb-2">
                Sampling Strategy Comparison
              </h2>
              <p className="text-gray-600 mb-6">
                Compare how random, stratified, and cluster-based sampling affect model performance 
                on imbalanced data. Each strategy is evaluated using the same held-out test set.
              </p>
              <SamplingComparison data={part1Data} />
            </section>

            <section>
              <h2 className="text-xl font-semibold text-gray-800 mb-2">
                Performance Metrics by Sample Size
              </h2>
              <p className="text-gray-600 mb-6">
                Observe how model performance scales with training data size for each sampling strategy.
              </p>
              <ModelPerformanceChart data={part1Data} />
            </section>
          </div>
        ) : (
          <div className="space-y-8">
            {/* Part 2 Content */}
            <section>
              <h2 className="text-xl font-semibold text-gray-800 mb-2">
                Active Learning Progress
              </h2>
              <p className="text-gray-600 mb-6">
                See how uncertainty-based sampling (Active Learning) improves model performance 
                compared to random sampling with the same number of training samples.
              </p>
              <ActiveLearningProgress data={part2Data} />
            </section>

            <section>
              <h2 className="text-xl font-semibold text-gray-800 mb-2">
                Uncertainty Distribution
              </h2>
              <p className="text-gray-600 mb-6">
                Visualize where the model is most uncertain — high entropy (red) regions indicate 
                samples near the decision boundary that are most informative for training.
              </p>
              <UncertaintyHeatmap data={uncertaintyData} />
            </section>

            <section>
              <h2 className="text-xl font-semibold text-gray-800 mb-2">
                Precision-Recall Trade-off
              </h2>
              <p className="text-gray-600 mb-6">
                Track how precision and recall evolve as the model learns from more uncertain samples.
              </p>
              <ConfidenceDistribution data={part2Data} />
            </section>
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="bg-white border-t border-gray-200 mt-12">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
          <p className="text-sm text-gray-500 text-center">
            Workshop: Large-Scale Data Visualization for AI Engineers | SP Jain School of Global Management
          </p>
        </div>
      </footer>
    </div>
  );
}
