'use client';

import { ActiveLearningResult } from '@/lib/api';
import { 
  AreaChart, 
  Area, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer,
  Legend
} from 'recharts';

interface Props {
  data: ActiveLearningResult[];
}

export function ConfidenceDistribution({ data }: Props) {
  // Filter for active learning iterations only
  const uncertaintyData = data.filter(
    d => d.sampling_method === 'uncertainty' || d.sampling_method === 'initial_stratified'
  );

  const chartData = uncertaintyData.map(d => ({
    iteration: `Iter ${d.iteration}`,
    iterationNum: d.iteration,
    precision: d.precision,
    recall: d.recall,
    f1: d.f1_score,
    class_1_ratio: d.class_1_ratio ? d.class_1_ratio * 100 : null,
    training_samples: d.training_samples
  }));

  // Get final metrics
  const finalMetrics = uncertaintyData[uncertaintyData.length - 1];
  const initialMetrics = uncertaintyData[0];

  // Calculate improvements
  const precisionImprove = finalMetrics && initialMetrics 
    ? ((finalMetrics.precision - initialMetrics.precision) / initialMetrics.precision * 100).toFixed(1)
    : '0';
  const recallImprove = finalMetrics && initialMetrics
    ? ((finalMetrics.recall - initialMetrics.recall) / initialMetrics.recall * 100).toFixed(1)
    : '0';

  return (
    <div className="card">
      <div className="card-header">Precision & Recall Over Active Learning Iterations</div>
      
      <div className="h-72">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis 
              dataKey="iteration" 
              tick={{ fill: '#6b7280', fontSize: 11 }} 
            />
            <YAxis 
              tick={{ fill: '#6b7280', fontSize: 11 }} 
              domain={[0, 1]}
              tickFormatter={(v) => v.toFixed(1)}
            />
            <Tooltip 
              formatter={(value: number, name: string) => [value.toFixed(4), name]}
              contentStyle={{
                backgroundColor: 'white',
                border: '1px solid #e5e7eb',
                borderRadius: '8px'
              }}
              labelFormatter={(label) => {
                const point = chartData.find(d => d.iteration === label);
                return `${label} (${point?.training_samples.toLocaleString()} samples)`;
              }}
            />
            <Legend />
            <Area 
              type="monotone" 
              dataKey="precision" 
              stroke="#0ea5e9" 
              fill="#0ea5e9" 
              fillOpacity={0.2}
              strokeWidth={2}
              name="Precision"
            />
            <Area 
              type="monotone" 
              dataKey="recall" 
              stroke="#8b5cf6" 
              fill="#8b5cf6" 
              fillOpacity={0.2}
              strokeWidth={2}
              name="Recall"
            />
            <Area 
              type="monotone" 
              dataKey="f1" 
              stroke="#22c55e" 
              fill="#22c55e" 
              fillOpacity={0.1}
              strokeWidth={2}
              strokeDasharray="5 5"
              name="F1 Score"
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* Metrics Cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-6">
        <div className="text-center p-4 bg-blue-50 rounded-lg">
          <div className="metric-value text-blue-600">
            {((finalMetrics?.precision || 0) * 100).toFixed(1)}%
          </div>
          <div className="metric-label">Final Precision</div>
          <div className="text-xs text-green-600 mt-1">
            +{precisionImprove}% from start
          </div>
        </div>
        <div className="text-center p-4 bg-violet-50 rounded-lg">
          <div className="metric-value text-violet-600">
            {((finalMetrics?.recall || 0) * 100).toFixed(1)}%
          </div>
          <div className="metric-label">Final Recall</div>
          <div className="text-xs text-green-600 mt-1">
            +{recallImprove}% from start
          </div>
        </div>
        <div className="text-center p-4 bg-green-50 rounded-lg">
          <div className="metric-value text-green-600">
            {((finalMetrics?.f1_score || 0) * 100).toFixed(1)}%
          </div>
          <div className="metric-label">Final F1 Score</div>
        </div>
        <div className="text-center p-4 bg-gray-50 rounded-lg">
          <div className="metric-value text-gray-700">
            {uncertaintyData.length}
          </div>
          <div className="metric-label">Total Iterations</div>
        </div>
      </div>

      {/* Explanation */}
      <div className="mt-6 p-4 bg-gray-50 rounded-lg">
        <h4 className="font-medium text-gray-800 mb-2">Understanding Precision vs Recall</h4>
        <ul className="text-sm text-gray-600 space-y-1">
          <li>
            <strong>Precision:</strong> Of all transactions flagged as fraud, what % actually were fraud?
            High precision = fewer false alarms (important for reducing investigation costs).
          </li>
          <li>
            <strong>Recall:</strong> Of all actual fraud transactions, what % did we catch?
            High recall = fewer missed frauds (important for risk management).
          </li>
          <li>
            <strong>F1 Score:</strong> Harmonic mean of precision and recall — balances both objectives.
          </li>
        </ul>
      </div>
    </div>
  );
}
