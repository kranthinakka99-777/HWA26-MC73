import React, { useState, useRef, useEffect } from 'react';
import { Radio, Mic, Square, AlertTriangle, ShieldCheck, ShieldAlert, Activity } from 'lucide-react';
import { WS_BASE } from '../services/api';

export default function LiveStreamMonitor({ claimedSpeakerId = '' }) {
  const [wsConnected, setWsConnected] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [statusText, setStatusText] = useState('Idle — click Start WebSocket Stream to monitor live microphone audio');
  const [latestResult, setLatestResult] = useState(null);
  const [chunkHistory, setChunkHistory] = useState([]);
  const [error, setError] = useState('');

  const wsRef = useRef(null);
  const audioCtxRef = useRef(null);
  const procRef = useRef(null);
  const streamRef = useRef(null);

  useEffect(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'config', claimedSpeakerId: claimedSpeakerId || null }));
    }
  }, [claimedSpeakerId]);

  useEffect(() => {
    return () => stopStream();
  }, []);

  const startStream = async () => {
    setError('');
    setLatestResult(null);
    setChunkHistory([]);
    setStatusText('Connecting to WebSocket /ws/stream...');

    try {
      const micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = micStream;

      const ws = new WebSocket(WS_BASE);
      wsRef.current = ws;

      ws.onopen = () => {
        setWsConnected(true);
        setStatusText('WebSocket connected — capturing 16 kHz PCM chunks...');
        ws.send(JSON.stringify({ type: 'config', claimedSpeakerId: claimedSpeakerId || null }));
      };

      ws.onmessage = (evt) => {
        const msg = JSON.parse(evt.data);
        if (msg.type === 'stream_status') {
          setStatusText(`Buffering speech window: ${msg.bufferedSeconds}s / ${msg.requiredSeconds}s`);
        } else if (msg.type === 'detection_result') {
          setStatusText(`Streaming active • Chunk #${msg.chunkIndex} (${msg.processingMs} ms)`);
          setLatestResult(msg);
          setChunkHistory((prev) => [msg, ...prev].slice(0, 8));
        } else if (msg.type === 'error') {
          setError(msg.message);
        }
      };

      ws.onclose = () => {
        setWsConnected(false);
      };

      ws.onerror = () => {
        setError('WebSocket connection failed. Ensure backend server is running.');
      };

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx({ sampleRate: 16000 });
      audioCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(micStream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      procRef.current = processor;

      let buffer = [];
      processor.onaudioprocess = (e) => {
        const data = e.inputBuffer.getChannelData(0);
        for (let i = 0; i < data.length; i++) buffer.push(data[i]);
        // Send 0.5-second PCM chunks (8000 samples @ 16kHz) continuously
        if (buffer.length >= 8000 && ws.readyState === WebSocket.OPEN) {
          const float32 = new Float32Array(buffer);
          buffer = [];
          ws.send(float32.buffer);
        }
      };

      source.connect(processor);
      processor.connect(ctx.destination);
      setStreaming(true);
    } catch (err) {
      setError(err.message);
      stopStream();
    }
  };

  const stopStream = () => {
    setStreaming(false);
    setWsConnected(false);
    setStatusText('Stream stopped.');
    if (procRef.current) {
      procRef.current.disconnect();
      procRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
  };

  return (
    <div className="mt-4 p-4 rounded-xl bg-slate-950/90 border border-cyan-500/30 space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Radio className={`w-4 h-4 ${wsConnected ? 'text-emerald-400 animate-pulse' : 'text-cyan-400'}`} />
          <span className="text-xs font-mono font-bold text-white uppercase tracking-wider">
            WebSocket Continuous Stream Monitor (/ws/stream)
          </span>
        </div>

        {!streaming ? (
          <button
            type="button"
            onClick={startStream}
            className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-mono font-bold flex items-center gap-2 transition"
          >
            <Mic className="w-3.5 h-3.5" />
            Start WebSocket Stream
          </button>
        ) : (
          <button
            type="button"
            onClick={stopStream}
            className="px-4 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 text-white text-xs font-mono font-bold flex items-center gap-2 animate-pulse"
          >
            <Square className="w-3.5 h-3.5" />
            Stop Stream
          </button>
        )}
      </div>

      <div className="text-xs font-mono text-slate-400 flex items-center gap-2">
        <Activity className="w-3.5 h-3.5 text-cyan-400" />
        <span>{statusText}</span>
      </div>

      {error && (
        <div className="p-2.5 rounded-lg bg-rose-950/70 border border-rose-500/40 text-xs font-mono text-rose-300">
          {error}
        </div>
      )}

      {latestResult && (
        <div
          className={`p-4 rounded-xl border ${
            latestResult.suspiciousAlert
              ? 'bg-rose-950/50 border-rose-500/60'
              : 'bg-emerald-950/40 border-emerald-500/40'
          } space-y-2`}
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              {latestResult.suspiciousAlert ? (
                <ShieldAlert className="w-5 h-5 text-rose-400" />
              ) : (
                <ShieldCheck className="w-5 h-5 text-emerald-400" />
              )}
              <span className="text-sm font-bold font-mono text-white">
                {latestResult.verdict}
              </span>
              {latestResult.suspiciousAlert && (
                <span className="px-2 py-0.5 rounded bg-rose-500 text-white text-[10px] font-bold font-mono flex items-center gap-1">
                  <AlertTriangle className="w-3 h-3" /> SUSPICIOUS AUDIO ALERT
                </span>
              )}
            </div>
            <span className="text-xs font-mono text-slate-300">
              Confidence: {latestResult.confidenceScore != null ? `${Math.round(latestResult.confidenceScore)}%` : 'N/A'}
            </span>
          </div>

          {latestResult.speakerVerification && (
            <div className="text-xs font-mono text-slate-300 pt-1 border-t border-white/10">
              Speaker Identity: <strong>{latestResult.speakerVerification.match_decision}</strong> ({latestResult.speakerVerification.match_percentage}%)
            </div>
          )}
        </div>
      )}

      {chunkHistory.length > 0 && (
        <div className="space-y-1">
          <div className="text-[10px] font-mono text-slate-500 uppercase">Recent Stream Chunks</div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {chunkHistory.map((c, idx) => (
              <div key={idx} className="p-2 rounded-lg bg-slate-900 border border-slate-800 text-[11px] font-mono">
                <div className={c.suspiciousAlert ? 'text-rose-400 font-bold' : 'text-emerald-400 font-bold'}>
                  #{c.chunkIndex}: {c.verdict}
                </div>
                <div className="text-slate-400">
                  {c.confidenceScore != null ? `${Math.round(c.confidenceScore)}%` : '--'} • {c.processingMs}ms
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
