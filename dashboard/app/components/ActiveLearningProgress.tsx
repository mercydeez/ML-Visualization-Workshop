'use client';

import { ActiveLearningResult } from '@/lib/api';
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
  data: ActiveLearningResult[];
}

export function ActiveLearningProgress({ data }: Props) {
  // Separate active learning and random baseline data
  const uncertaintyData = data.filter(
    d => d.sampling_method === 'uncertainty' || d.sampling_method === 'initial_stratified'
  );
  const randomData = data.filter(d => d.sampling_method === 'random_baseline');

  // Merge data for chart - align by iteration
  const chartData = uncertaintyData.map((u, idx) => ({
    iteration: u.iteration,
    training_samples: u.training_samples,
    uncertainty_f1: u.f1_score,
    uncertainty_auc: u.roc_auc,
    random_f1: randomData[idx]?.f1_score,
    random_auc: randomData[idx]?.roc_auc,
    entropy: u.avg_entropy_selected
  }));

  // Calculate improvement
  const lastAL = uncertaintyData[uncertaintyData.length - 1];
  const lastRandom = randomData[randomData.length - 1];
  const f1Improvement = lastAL && lastRandom 
    ? ((lastAL.f1_score - lastRandom.f1_score) / lastRandom.f1_score * 100).toFixed(1)
    : 0;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* F1 Score Progression */}
        <div className="card">
          <div className="card-header">F1 Score: Active Learning vs Random Sampling</div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis 
                  dataKey="training_samples" 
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
                <Line 
                  type="monotone" 
                  dataKey="uncertainty_f1" 
                  name="Active Learning"
                  stroke="#8b5cf6" 
                  strokeWidth={2}
                  dot={{ fill: '#8b5cf6', r: 4 }}
                  activeDot={{ r: 6 }}
                />
                <Line 
                  type="monotone" 
                  dataKey="random_f1" 
                  name="Random Sampling"
                  stroke="#9ca3af" 
                  strokeWidth={2}
                  strokeDasharray="5 5"
                  dot={{ fill: '#9ca3af', r: 4 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* ROC AUC Progression */}
        <div className="card">
          <div className="card-header">ROC AUC: Active Learning vs Random Sampling</div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis 
                  dataKey="training_samples" 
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
                <Line 
                  type="monotone" 
                  dataKey="uncertainty_auc" 
                  name="Active Learning"
                  stroke="#0ea5e9" 
                  strokeWidth={2}
                  dot={{ fill: '#0ea5e9', r: 4 }}
                  activeDot={{ r: 6 }}
                />
                <Line 
                  type="monotone" 
                  dataKey="random_auc" 
                  name="Random Sampling"
                  stroke="#9ca3af" 
                  strokeWidth={2}
                  strokeDasharray="5 5"
                  dot={{ fill: '#9ca3af', r: 4 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Key Insight Card */}
      <div className="card bg-gradient-to-r from-violet-50 to-blue-50 border-violet-100">
        <div className="flex items-start gap-4">
          <div className="p-3 bg-violet-100 rounded-lg flex-shrink-0">
            <svg className="h-6 w-6 text-violet-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
            </svg>
          </div>
          <div>
            <h3 className="font-semibold text-gray-800">Key Insight: Smart Sampling Beats Random</h3>
            <p className="text-gray-600 mt-1">
              Active learning with uncertainty sampling achieves <strong className="text-violet-600">
              {f1Improvement}% higher F1</strong> than random sampling at the same training set size.
              By selecting samples where the model is most uncertain (high entropy), we focus labeling 
              effort on the most informative examples — the ones near the decision boundary. This is 
              critical for expensive labeling scenarios like fraud detection where each labeled sample 
              might cost $10-100 in expert review time.
            </p>
          </div>
        </div>
      </div>

      {/* Iteration Details Table */}
      <div className="card">
        <div className="card-header">Iteration Details</div>
        <div className="overflow-x-auto">
          <table className="min-w-full text-sm">
            <thead>
              <tr className="border-b border-gray-200">
                <th className="text-left py-3 px-4 font-medium text-gray-600">Iteration</th>
                <th className="text-right py-3 px-4 font-medium text-gray-600">Samples</th>
                <th className="text-right py-3 px-4 font-medium text-gray-600">AL F1</th>
                <th className="text-right py-3 px-4 font-medium text-gray-600">Random F1</th>
                <th className="text-right py-3 px-4 font-medium text-gray-600">Δ F1</th>
                <th className="text-right py-3 px-4 font-medium text-gray-600">Avg Entropy</th>
              </tr>
            </thead>
            <tbody>
              {chartData.map((row, idx) => (
                <tr key={idx} className="border-b border-gray-100 hover:bg-gray-50">
                  <td className="py-3 px-4 font-medium">{row.iteration}</td>
                  <td className="py-3 px-4 text-right text-gray-700">
                    {row.training_samples.toLocaleString()}
                  </td>
                  <td className="py-3 px-4 text-right font-mono text-violet-600">
                    {row.uncertainty_f1?.toFixed(4)}
                  </td>
                  <td className="py-3 px-4 text-right font-mono text-gray-500">
                    {row.random_f1?.toFixed(4)}
                  </td>
                  <td className="py-3 px-4 text-right font-mono">
                    {row.random_f1 && (
                      <span className={row.uncertainty_f1 > row.random_f1 ? 'text-green-600' : 'text-red-600'}>
                        {row.uncertainty_f1 > row.random_f1 ? '+' : ''}
                        {((row.uncertainty_f1 - row.random_f1) * 100).toFixed(2)}%
                      </span>
                    )}
                  </td>
                  <td className="py-3 px-4 text-right font-mono text-gray-500">
                    {row.entropy?.toFixed(4) || '-'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
