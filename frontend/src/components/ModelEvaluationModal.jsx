import React, { useEffect, useState } from 'react';
import { X, BarChart3, CheckCircle2 } from 'lucide-react';
import { API_BASE, safeFetch } from '../services/api';

export default function ModelEvaluationModal({ isOpen, onClose }) {
  const [report, setReport] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!isOpen) return;
    setLoading(true);
    setError('');
    safeFetch(`${API_BASE}/model/evaluation`)
      .then((d) => setReport(d.report))
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [isOpen]);

  if (!isOpen) return null;

  const renderModelCard = (title, m) => {
    if (!m || m.available === false) return null;
    return (
      <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-bold text-cyan-400 font-mono">{title}</h3>
          <span className="text-[11px] font-mono text-slate-400">
            Unseen Test Samples: {m.evaluatedSamples} • Avg Latency: {m.avgLatencyMs} ms
          </span>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-center font-mono">
          <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-400">EER</div>
            <div className="text-base font-bold text-emerald-400">{m.eerPercent}%</div>
          </div>
          <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-400">FAR / FRR</div>
            <div className="text-sm font-bold text-amber-300">{m.farPercent}% / {m.frrPercent}%</div>
          </div>
          <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-400">Accuracy</div>
            <div className="text-base font-bold text-white">{m.accuracyPercent}%</div>
          </div>
          <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-400">F1-Score (AUC)</div>
            <div className="text-sm font-bold text-cyan-300">{m.f1Score} ({m.rocAuc})</div>
          </div>
        </div>
        <div className="text-[11px] font-mono text-slate-400 flex flex-wrap gap-4">
          <span>Precision: <strong className="text-slate-200">{m.precision}</strong></span>
          <span>Recall: <strong className="text-slate-200">{m.recall}</strong></span>
          <span>Threshold: <strong className="text-slate-200">{m.evaluatedThreshold}</strong></span>
          {m.confusionMatrix && (
            <span>
              CM: TN={m.confusionMatrix.trueReal_TN}, FP={m.confusionMatrix.falseFake_FP}, FN={m.confusionMatrix.falseReal_FN}, TP={m.confusionMatrix.trueFake_TP}
            </span>
          )}
        </div>
      </div>
    );
  };

  return (
    <div className="fixed inset-0 z-[100] bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-3xl bg-slate-900 border border-slate-700 rounded-2xl shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-800">
          <div className="flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-cyan-400" />
            <h2 className="text-base font-bold text-white font-mono">
              Measured Anti-Spoofing Model Evaluation (Unseen Test Split)
            </h2>
          </div>
          <button onClick={onClose} className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800">
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="p-6 max-h-[75vh] overflow-y-auto space-y-4">
          {loading && <p className="text-xs font-mono text-slate-400">Loading measured evaluation metrics...</p>}
          {error && <p className="text-xs font-mono text-rose-400">{error}</p>}

          {report && (
            <>
              <div className="p-3 rounded-xl bg-emerald-950/30 border border-emerald-500/30 text-xs font-mono text-emerald-200 flex items-start gap-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                <div>
                  <div><strong>Dataset:</strong> {report.dataset?.real_source} ({report.dataset?.real_count} real) + {report.dataset?.fake_source} ({report.dataset?.fake_count} fake)</div>
                  <div className="text-slate-300 mt-0.5">
                    <strong>Splits:</strong> Train={report.splits?.train} • Validation={report.splits?.validation} • Unseen Test={report.splits?.test}
                  </div>
                </div>
              </div>

              {renderModelCard('DualBranchAntiSpoofCNN (MFCC + Log-Mel Spectrogram)', report.testEvaluation?.antiSpoofCNN)}
              {renderModelCard('Wav2Vec2 (garystafford/wav2vec2-deepfake-voice-detector)', report.testEvaluation?.wav2vec2)}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
