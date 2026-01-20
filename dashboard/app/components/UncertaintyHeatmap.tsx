'use client';

import { useState, useMemo } from 'react';
import { UncertaintyPoint } from '@/lib/api';
import { 
  ScatterChart, 
  Scatter, 
  XAxis, 
  YAxis, 
  ZAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer,
  Cell
} from 'recharts';

interface Props {
  data: UncertaintyPoint[];
}

export function UncertaintyHeatmap({ data }: Props) {
  const iterations = useMemo(() => 
    [...new Set(data.map(d => d.iteration))].sort((a, b) => a - b),
    [data]
  );
  const [selectedIteration, setSelectedIteration] = useState(iterations[0] || 1);
  
  const filteredData = useMemo(() => 
    data.filter(d => d.iteration === selectedIteration),
    [data, selectedIteration]
  );

  // Color based on entropy (uncertainty)
  const getColor = (entropy: number) => {
    if (entropy > 0.9) return '#dc2626'; // Very high uncertainty - dark red
    if (entropy > 0.7) return '#ef4444'; // High uncertainty - red
    if (entropy > 0.5) return '#f97316'; // Medium-high - orange
    if (entropy > 0.3) return '#eab308'; // Medium - yellow
    if (entropy > 0.1) return '#84cc16'; // Low-medium - lime
    return '#22c55e'; // Low uncertainty - green
  };

  // Calculate statistics for selected iteration
  const stats = useMemo(() => {
    if (filteredData.length === 0) return null;
    const entropies = filteredData.map(d => d.entropy);
    return {
      count: filteredData.length,
      avgEntropy: (entropies.reduce((a, b) => a + b, 0) / entropies.length).toFixed(4),
      maxEntropy: Math.max(...entropies).toFixed(4),
      minEntropy: Math.min(...entropies).toFixed(4),
      highUncertainty: entropies.filter(e => e > 0.7).length,
      lowUncertainty: entropies.filter(e => e < 0.3).length
    };
  }, [filteredData]);

  interface TooltipPayloadItem {
    payload: UncertaintyPoint;
  }

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const CustomTooltip = ({ active, payload }: any) => {
    if (active && payload && payload.length) {
      const point = payload[0].payload as UncertaintyPoint;
      return (
        <div className="bg-white p-3 rounded-lg shadow-lg border border-gray-200">
          <p className="text-sm font-medium text-gray-800">
            Amount: ${point.amount.toLocaleString()}
          </p>
          <p className="text-sm text-gray-600">
            Account Age: {point.sender_account_age_days.toFixed(0)} days
          </p>
          <p className="text-sm text-gray-600">
            Entropy: <span className="font-mono">{point.entropy.toFixed(4)}</span>
          </p>
          <p className="text-sm text-gray-600">
            High Risk Country: {point.is_high_risk_country ? 'Yes' : 'No'}
          </p>
          <p className="text-sm text-gray-600">
            International: {point.is_international ? 'Yes' : 'No'}
          </p>
        </div>
      );
    }
    return null;
  };

  return (
    <div className="card">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 mb-4">
        <div className="card-header mb-0">Prediction Uncertainty by Amount & Account Age</div>
        
        {/* Iteration Selector */}
        <div className="flex items-center gap-2">
          <label className="text-sm text-gray-600">Iteration:</label>
          <select 
            value={selectedIteration}
            onChange={(e) => setSelectedIteration(Number(e.target.value))}
            className="px-3 py-1.5 border border-gray-200 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-primary-500 focus:border-primary-500"
          >
            {iterations.map(i => (
              <option key={i} value={i}>Iteration {i}</option>
            ))}
          </select>
        </div>
      </div>

      {/* Legend */}
      <div className="flex flex-wrap items-center gap-4 mb-4 p-3 bg-gray-50 rounded-lg">
        <span className="text-sm text-gray-600 font-medium">Uncertainty Level:</span>
        <div className="flex items-center gap-1">
          <div className="w-4 h-4 rounded bg-green-500"></div>
          <span className="text-xs text-gray-500">Low (0-0.3)</span>
        </div>
        <div className="flex items-center gap-1">
          <div className="w-4 h-4 rounded bg-yellow-500"></div>
          <span className="text-xs text-gray-500">Medium (0.3-0.5)</span>
        </div>
        <div className="flex items-center gap-1">
          <div className="w-4 h-4 rounded bg-orange-500"></div>
          <span className="text-xs text-gray-500">High (0.5-0.7)</span>
        </div>
        <div className="flex items-center gap-1">
          <div className="w-4 h-4 rounded bg-red-500"></div>
          <span className="text-xs text-gray-500">Very High (0.7+)</span>
        </div>
      </div>

      <div className="h-96">
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 20, right: 20, bottom: 40, left: 60 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis 
              type="number" 
              dataKey="amount" 
              name="Transaction Amount" 
              tick={{ fill: '#6b7280', fontSize: 11 }}
              tickFormatter={(v) => `$${(v/1000).toFixed(0)}K`}
              label={{ 
                value: 'Transaction Amount ($)', 
                position: 'bottom', 
                offset: 20,
                style: { fill: '#6b7280', fontSize: 12 }
              }}
              domain={[0, 'auto']}
            />
            <YAxis 
              type="number" 
              dataKey="sender_account_age_days" 
              name="Account Age (days)"
              tick={{ fill: '#6b7280', fontSize: 11 }}
              label={{ 
                value: 'Sender Account Age (days)', 
                angle: -90, 
                position: 'insideLeft',
                offset: -10,
                style: { fill: '#6b7280', fontSize: 12 }
              }}
            />
            <ZAxis type="number" dataKey="entropy" range={[20, 80]} />
            <Tooltip content={<CustomTooltip />} />
            <Scatter name="Transactions" data={filteredData}>
              {filteredData.map((entry, index) => (
                <Cell 
                  key={`cell-${index}`} 
                  fill={getColor(entry.entropy)} 
                  opacity={0.7}
                />
              ))}
            </Scatter>
          </ScatterChart>
        </ResponsiveContainer>
      </div>

      {/* Statistics */}
      {stats && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-6">
          <div className="text-center p-3 bg-gray-50 rounded-lg">
            <div className="text-2xl font-bold text-gray-800">{stats.count.toLocaleString()}</div>
            <div className="text-xs text-gray-500">Samples Shown</div>
          </div>
          <div className="text-center p-3 bg-gray-50 rounded-lg">
            <div className="text-2xl font-bold text-gray-800">{stats.avgEntropy}</div>
            <div className="text-xs text-gray-500">Avg Entropy</div>
          </div>
          <div className="text-center p-3 bg-red-50 rounded-lg">
            <div className="text-2xl font-bold text-red-600">{stats.highUncertainty.toLocaleString()}</div>
            <div className="text-xs text-gray-500">High Uncertainty</div>
          </div>
          <div className="text-center p-3 bg-green-50 rounded-lg">
            <div className="text-2xl font-bold text-green-600">{stats.lowUncertainty.toLocaleString()}</div>
            <div className="text-xs text-gray-500">Low Uncertainty</div>
          </div>
        </div>
      )}

      <div className="mt-4 p-4 bg-blue-50 rounded-lg border border-blue-100">
        <p className="text-sm text-blue-800">
          <strong>Interpretation:</strong> Red points indicate where the model is most uncertain — 
          these are prime candidates for active learning selection. Notice how uncertainty tends to 
          cluster around certain transaction amounts and account ages, revealing the model&apos;s 
          decision boundaries. As iterations progress, the model becomes more confident (fewer red points) 
          as it learns from the most informative samples.
        </p>
      </div>
    </div>
  );
}
