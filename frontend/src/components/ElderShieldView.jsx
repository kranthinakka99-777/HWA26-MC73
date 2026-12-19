import React, { useState, useRef, useEffect } from 'react';
import { Mic, Square, Upload, Volume2, ShieldCheck, ShieldAlert, UserCheck, UserX } from 'lucide-react';
import { useAppContext } from '../context/AppContext';
import { API_BASE, WS_BASE, safeFetch } from '../services/api';

export default function ElderShieldView() {
  const { t, language, setLanguage, languages } = useAppContext();
  const [isStreaming, setIsStreaming] = useState(false);
  const [statusMsg, setStatusMsg] = useState('');
  const [result, setResult] = useState(null);
  const [speakers, setSpeakers] = useState([]);
  const [claimedSpeakerId, setClaimedSpeakerId] = useState('');
  const [error, setError] = useState('');

  const wsRef = useRef(null);
  const audioCtxRef = useRef(null);
  const procRef = useRef(null);
  const streamRef = useRef(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    safeFetch(`${API_BASE}/speakers`)
      .then((d) => setSpeakers(d.speakers || []))
      .catch(() => {});
    return () => stopLiveCheck();
  }, []);

  const speakText = (text) => {
    if (typeof window === 'undefined' || !window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    const langObj = languages.find((l) => l.code === language);
    utter.lang = langObj?.speechLang || 'en-IN';
    utter.rate = 0.9;
    window.speechSynthesis.speak(utter);
  };

  const startLiveCheck = async () => {
    setError('');
    setResult(null);
    setStatusMsg(t('buffering'));
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const ws = new WebSocket(WS_BASE);
      wsRef.current = ws;

      ws.onopen = () => {
        ws.send(JSON.stringify({ type: 'config', claimedSpeakerId: claimedSpeakerId || null }));
      };

      ws.onmessage = (evt) => {
        const msg = JSON.parse(evt.data);
        if (msg.type === 'stream_status') {
          setStatusMsg(`${t('buffering')} (${msg.bufferedSeconds}s / 2.5s)`);
        } else if (msg.type === 'detection_result') {
          setStatusMsg('');
          setResult(msg);
          if (msg.suspiciousAlert) {
            speakText(`${t('fakeVerdict')}. ${t('fakeAdvice')}`);
          }
        } else if (msg.type === 'error') {
          setError(msg.message);
        }
      };

      ws.onerror = () => {
        setError('WebSocket connection error.');
      };

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx({ sampleRate: 16000 });
      audioCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      procRef.current = processor;

      let chunkBuf = [];
      processor.onaudioprocess = (e) => {
        const input = e.inputBuffer.getChannelData(0);
        for (let i = 0; i < input.length; i++) chunkBuf.push(input[i]);
        if (chunkBuf.length >= 8000 && ws.readyState === WebSocket.OPEN) {
          const float32 = new Float32Array(chunkBuf);
          chunkBuf = [];
          ws.send(float32.buffer);
        }
      };

      source.connect(processor);
      processor.connect(ctx.destination);
      setIsStreaming(true);
    } catch (err) {
      setError(err.message);
      stopLiveCheck();
    }
  };

  const stopLiveCheck = () => {
    setIsStreaming(false);
    setStatusMsg('');
    if (procRef.current) {
      procRef.current.disconnect();
      procRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((tr) => tr.stop());
      streamRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError('');
    setStatusMsg(t('analyzing'));
    try {
      const formData = new FormData();
      formData.append('audio', file);
      if (claimedSpeakerId) formData.append('claimedSpeakerId', claimedSpeakerId);
      const data = await safeFetch(`${API_BASE}/analyze`, { method: 'POST', body: formData });
      setResult(data);
      setStatusMsg('');
      const isFake = data.verdict === 'DEEPFAKE';
      speakText(isFake ? `${t('fakeVerdict')}. ${t('fakeAdvice')}` : `${t('realVerdict')}. ${t('realAdvice')}`);
    } catch (err) {
      setError(err.message);
      setStatusMsg('');
    }
  };

  const isFake = result?.verdict === 'DEEPFAKE';
  const spk = result?.speakerVerification;
  const spkMatch = spk?.match_decision === 'MATCH' || spk?.verified === true;

  return (
    <div className="min-h-screen bg-slate-950 text-white px-4 py-6 max-w-2xl mx-auto space-y-6">
      {/* Large Language Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-slate-900 p-4 rounded-2xl border-2 border-slate-700">
        <span className="text-lg font-bold">{t('languageLabel')}:</span>
        <div className="flex gap-2">
          {languages.map((lang) => (
            <button
              key={lang.code}
              onClick={() => setLanguage(lang.code)}
              className={`min-h-[48px] px-4 py-2 rounded-xl text-base font-bold transition ${
                language === lang.code
                  ? 'bg-cyan-500 text-slate-950'
                  : 'bg-slate-800 text-white border border-slate-600'
              }`}
            >
              {lang.nativeLabel}
            </button>
          ))}
        </div>
      </div>

      {/* Simple Instructions */}
      <div className="bg-slate-900 p-5 rounded-2xl border-2 border-slate-700 space-y-3">
        <h1 className="text-2xl font-extrabold text-cyan-300">{t('liveMicTitle')}</h1>
        <p className="text-base leading-relaxed text-slate-200">{t('simpleInstructions')}</p>

        <div className="pt-2">
          <label className="block text-sm font-bold text-slate-300 mb-2">
            {t('selectTrustedPerson')}
          </label>
          <select
            value={claimedSpeakerId}
            onChange={(e) => setClaimedSpeakerId(e.target.value)}
            className="w-full min-h-[52px] px-4 rounded-xl bg-slate-950 border-2 border-slate-600 text-base text-white"
          >
            <option value="">{t('anyone')}</option>
            {speakers.map((s) => (
              <option key={s.speaker_id} value={s.speaker_id}>
                {s.name} ({s.role})
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Big Accessible Action Buttons */}
      <div className="grid grid-cols-1 gap-4">
        {!isStreaming ? (
          <button
            onClick={startLiveCheck}
            className="min-h-[72px] w-full rounded-2xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-extrabold text-xl flex items-center justify-center gap-3 shadow-xl transition"
          >
            <Mic className="w-7 h-7" />
            {t('startListening')}
          </button>
        ) : (
          <button
            onClick={stopLiveCheck}
            className="min-h-[72px] w-full rounded-2xl bg-rose-600 hover:bg-rose-500 text-white font-extrabold text-xl flex items-center justify-center gap-3 shadow-xl animate-pulse"
          >
            <Square className="w-7 h-7" />
            {t('stopListening')}
          </button>
        )}

        <input
          ref={fileInputRef}
          type="file"
          accept="audio/*"
          onChange={handleFileUpload}
          className="hidden"
        />
        <button
          onClick={() => fileInputRef.current?.click()}
          className="min-h-[60px] w-full rounded-2xl bg-slate-800 hover:bg-slate-700 border-2 border-slate-600 text-white font-bold text-lg flex items-center justify-center gap-3"
        >
          <Upload className="w-6 h-6" />
          {t('uploadAudio')}
        </button>
      </div>

      {statusMsg && (
        <div className="p-4 rounded-2xl bg-cyan-950/60 border-2 border-cyan-500 text-center text-lg font-bold text-cyan-200">
          {statusMsg}
        </div>
      )}

      {error && (
        <div className="p-4 rounded-2xl bg-rose-950 border-2 border-rose-500 text-base font-bold text-rose-200">
          {error}
        </div>
      )}

      {/* Crystal-clear REAL / FAKE & MATCH / NO MATCH Result Card */}
      {result && result.verdict && result.verdict !== 'BUFFERING' && (
        <div
          className={`p-6 rounded-2xl border-4 space-y-4 ${
            isFake
              ? 'bg-rose-950/90 border-rose-500 text-white'
              : 'bg-emerald-950/90 border-emerald-500 text-white'
          }`}
        >
          <div className="text-xs font-bold uppercase tracking-wider text-slate-300">
            {t('authenticityLabel')}
          </div>
          <div className="flex items-center gap-3">
            {isFake ? (
              <ShieldAlert className="w-10 h-10 text-rose-400 shrink-0" />
            ) : (
              <ShieldCheck className="w-10 h-10 text-emerald-400 shrink-0" />
            )}
            <div>
              <div className="text-2xl font-black">
                {isFake ? t('fakeVerdict') : t('realVerdict')}
              </div>
              {result.confidenceScore != null && (
                <div className="text-base font-bold text-slate-200">
                  {t('confidence')}: {Math.round(result.confidenceScore)}%
                </div>
              )}
            </div>
          </div>

          <p className="text-lg leading-relaxed font-medium">
            {isFake ? t('fakeAdvice') : t('realAdvice')}
          </p>

          {spk && (
            <div className="pt-4 border-t border-white/20 space-y-2">
              <div className="text-xs font-bold uppercase tracking-wider text-slate-300">
                {t('speakerLabel')}
              </div>
              <div className="flex items-center gap-3">
                {spkMatch ? (
                  <UserCheck className="w-8 h-8 text-emerald-400" />
                ) : (
                  <UserX className="w-8 h-8 text-rose-400" />
                )}
                <div className="text-xl font-black">
                  {spkMatch ? t('matchVerdict') : t('noMatchVerdict')} ({spk.match_percentage ?? 0}%)
                </div>
              </div>
            </div>
          )}

          <button
            onClick={() =>
              speakText(isFake ? `${t('fakeVerdict')}. ${t('fakeAdvice')}` : `${t('realVerdict')}. ${t('realAdvice')}`)
            }
            className="min-h-[52px] w-full rounded-xl bg-white text-slate-950 font-extrabold text-base flex items-center justify-center gap-2"
          >
            <Volume2 className="w-5 h-5" />
            {t('speakAlert')}
          </button>
        </div>
      )}
    </div>
  );
}
