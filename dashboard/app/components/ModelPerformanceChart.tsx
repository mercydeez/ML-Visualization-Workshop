'use client';

import { SamplingResult } from '@/lib/api';
import { 
  LineChart, 
  Line, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  Legend, 
  ResponsiveContainer 
} from 'recharts';

interface Props {
  data: SamplingResult[];
}

export function ModelPerformanceChart({ data }: Props) {
  const strategies = ['random', 'stratified', 'cluster_based'];
  const sampleSizes = [...new Set(data.map(d => d.sample_size))].sort((a, b) => a - b);
  
  // Merge data by sample size for line chart
  const chartData = sampleSizes.map(size => {
    const result: Record<string, number> = { sample_size: size };
    strategies.forEach(strategy => {
      const point = data.find(d => d.sample_size === size && d.sampling_strategy === strategy);
      result[`${strategy}_auc`] = point?.roc_auc || 0;
      result[`${strategy}_f1`] = point?.f1_score || 0;
    });
    return result;
  });

  const colors: Record<string, string> = {
    random: '#ef4444',
    stratified: '#22c55e', 
    cluster_based: '#3b82f6'
  };

  const strategyLabels: Record<string, string> = {
    random: 'Random',
    stratified: 'Stratified',
    cluster_based: 'Cluster-based'
  };

  // Calculate best strategy at max sample size
  const maxSize = Math.max(...sampleSizes);
  const maxSizeData = data.filter(d => d.sample_size === maxSize);
  const bestStrategy = maxSizeData.reduce((best, curr) => 
    curr.f1_score > best.f1_score ? curr : best, maxSizeData[0]
  );

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
      {/* ROC AUC Chart */}
      <div className="card">
        <div className="card-header">ROC AUC by Sample Size</div>
        
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis 
                dataKey="sample_size" 
                tick={{ fill: '#6b7280', fontSize: 11 }}
                tickFormatter={(v) => `${(v/1000).toFixed(0)}K`}
              />
              <YAxis 
                tick={{ fill: '#6b7280', fontSize: 11 }} 
                domain={['auto', 'auto']}
                tickFormatter={(v) => v.toFixed(2)}
              />
              <Tooltip 
                formatter={(value: number) => value.toFixed(4)}
                labelFormatter={(v) => `${Number(v).toLocaleString()} samples`}
                contentStyle={{
                  backgroundColor: 'white',
                  border: '1px solid #e5e7eb',
                  borderRadius: '8px'
                }}
              />
              <Legend />
              {strategies.map(strategy => (
                <Line 
                  key={strategy}
                  type="monotone" 
                  dataKey={`${strategy}_auc`}
                  name={strategyLabels[strategy]}
                  stroke={colors[strategy]}
                  strokeWidth={2}
                  dot={{ fill: colors[strategy], r: 5 }}
                  activeDot={{ r: 7 }}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* F1 Score Chart */}
      <div className="card">
        <div className="card-header">F1 Score by Sample Size</div>
        
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis 
                dataKey="sample_size" 
                tick={{ fill: '#6b7280', fontSize: 11 }}
                tickFormatter={(v) => `${(v/1000).toFixed(0)}K`}
              />
              <YAxis 
                tick={{ fill: '#6b7280', fontSize: 11 }} 
                domain={['auto', 'auto']}
                tickFormatter={(v) => v.toFixed(2)}
              />
              <Tooltip 
                formatter={(value: number) => value.toFixed(4)}
                labelFormatter={(v) => `${Number(v).toLocaleString()} samples`}
                contentStyle={{
                  backgroundColor: 'white',
                  border: '1px solid #e5e7eb',
                  borderRadius: '8px'
                }}
              />
              <Legend />
              {strategies.map(strategy => (
                <Line 
                  key={strategy}
                  type="monotone" 
                  dataKey={`${strategy}_f1`}
                  name={strategyLabels[strategy]}
                  stroke={colors[strategy]}
                  strokeWidth={2}
                  dot={{ fill: colors[strategy], r: 5 }}
                  activeDot={{ r: 7 }}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Insight Card - Full Width */}
      <div className="lg:col-span-2 card bg-gradient-to-r from-green-50 to-blue-50 border-green-100">
        <div className="flex items-start gap-4">
          <div className="p-3 bg-green-100 rounded-lg flex-shrink-0">
            <svg className="h-6 w-6 text-green-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
          </div>
          <div>
            <h3 className="font-semibold text-gray-800">Key Observations</h3>
            <ul className="text-gray-600 mt-2 space-y-2 text-sm">
              <li>
                <strong>Best Strategy:</strong> {strategyLabels[bestStrategy?.sampling_strategy]} achieves 
                the highest F1 score ({(bestStrategy?.f1_score * 100).toFixed(1)}%) at {maxSize.toLocaleString()} samples.
              </li>
              <li>
                <strong>Stratified Advantage:</strong> Stratified sampling maintains the original class 
                distribution, ensuring the minority class (fraud) is adequately represented during training.
              </li>
              <li>
                <strong>Diminishing Returns:</strong> Notice how performance gains slow down at larger 
                sample sizes — suggesting that smart sampling can be more effective than just adding more data.
              </li>
              <li>
                <strong>Random Sampling Issues:</strong> Random sampling performs worst because it often 
                underrepresents the rare fraud class, leading to poor recall.
              </li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}
