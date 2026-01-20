'use client';

import { SamplingResult } from '@/lib/api';
import { 
  BarChart, 
  Bar, 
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

export function SamplingComparison({ data }: Props) {
  // Group by sample size
  const sampleSizes = [...new Set(data.map(d => d.sample_size))].sort((a, b) => a - b);
  
  const chartData = sampleSizes.map(size => {
    const sizeData = data.filter(d => d.sample_size === size);
    const result: Record<string, string | number> = { 
      sample_size: `${(size / 1000).toFixed(0)}K` 
    };
    
    sizeData.forEach(d => {
      result[`${d.sampling_strategy}_f1`] = d.f1_score;
      result[`${d.sampling_strategy}_auc`] = d.roc_auc;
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

  return (
    <div className="card">
      <div className="card-header">F1 Score Comparison by Sampling Strategy</div>
      
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData} barGap={2}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis 
              dataKey="sample_size" 
              tick={{ fill: '#6b7280', fontSize: 12 }}
              axisLine={{ stroke: '#d1d5db' }}
            />
            <YAxis 
              domain={[0, 1]} 
              tick={{ fill: '#6b7280', fontSize: 12 }}
              axisLine={{ stroke: '#d1d5db' }}
              tickFormatter={(v) => v.toFixed(1)}
            />
            <Tooltip 
              contentStyle={{ 
                backgroundColor: 'white', 
                border: '1px solid #e5e7eb',
                borderRadius: '8px',
                boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)'
              }}
              formatter={(value: number) => value.toFixed(4)}
            />
            <Legend />
            <Bar 
              dataKey="random_f1" 
              name="Random" 
              fill={colors.random} 
              radius={[4, 4, 0, 0]} 
            />
            <Bar 
              dataKey="stratified_f1" 
              name="Stratified" 
              fill={colors.stratified} 
              radius={[4, 4, 0, 0]} 
            />
            <Bar 
              dataKey="cluster_based_f1" 
              name="Cluster-based" 
              fill={colors.cluster_based} 
              radius={[4, 4, 0, 0]} 
            />
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Summary Table */}
      <div className="mt-6 overflow-x-auto">
        <table className="min-w-full text-sm">
          <thead>
            <tr className="border-b border-gray-200">
              <th className="text-left py-3 px-4 font-medium text-gray-600">Strategy</th>
              <th className="text-left py-3 px-4 font-medium text-gray-600">Sample Size</th>
              <th className="text-right py-3 px-4 font-medium text-gray-600">F1 Score</th>
              <th className="text-right py-3 px-4 font-medium text-gray-600">ROC AUC</th>
              <th className="text-right py-3 px-4 font-medium text-gray-600">Precision</th>
              <th className="text-right py-3 px-4 font-medium text-gray-600">Recall</th>
            </tr>
          </thead>
          <tbody>
            {data.map((row, idx) => (
              <tr key={idx} className="border-b border-gray-100 hover:bg-gray-50">
                <td className="py-3 px-4">
                  <span 
                    className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium"
                    style={{ 
                      backgroundColor: `${colors[row.sampling_strategy]}20`,
                      color: colors[row.sampling_strategy]
                    }}
                  >
                    {strategyLabels[row.sampling_strategy] || row.sampling_strategy}
                  </span>
                </td>
                <td className="py-3 px-4 text-gray-700">
                  {row.sample_size.toLocaleString()}
                </td>
                <td className="py-3 px-4 text-right font-mono font-medium">
                  {row.f1_score.toFixed(4)}
                </td>
                <td className="py-3 px-4 text-right font-mono">
                  {row.roc_auc.toFixed(4)}
                </td>
                <td className="py-3 px-4 text-right font-mono">
                  {row.precision.toFixed(4)}
                </td>
                <td className="py-3 px-4 text-right font-mono">
                  {row.recall.toFixed(4)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Insight Box */}
      <div className="mt-6 p-4 bg-green-50 rounded-lg border border-green-100">
        <p className="text-sm text-green-800">
          <strong>Key Insight:</strong> Stratified sampling consistently outperforms random sampling
          on imbalanced data by preserving the class distribution, ensuring the model sees enough
          examples of the minority (fraud) class during training.
        </p>
      </div>
    </div>
  );
}
