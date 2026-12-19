import { spawn } from 'child_process';
import path from 'path';
import readline from 'readline';
import { fileURLToPath } from 'url';
import { WebSocketServer } from 'ws';
import { v4 as uuidv4 } from 'uuid';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const BACKEND_DIR = path.join(__dirname, '..');
const WORKER_PATH = path.join(BACKEND_DIR, 'stream_worker.py');

let workerProc = null;
let workerReady = false;
let readyWaiters = [];
const pendingRequests = new Map();

function getPythonExecutable() {
  return process.env.PYTHON_PATH || 'python';
}

function startWorker() {
  if (workerProc && !workerProc.killed) return;

  workerReady = false;
  workerProc = spawn(getPythonExecutable(), [WORKER_PATH], {
    cwd: BACKEND_DIR,
    env: { ...process.env, PYTHONUNBUFFERED: '1' },
    stdio: ['pipe', 'pipe', 'pipe'],
  });

  const rl = readline.createInterface({ input: workerProc.stdout });
  rl.on('line', (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    try {
      const msg = JSON.parse(trimmed);
      if (msg.type === 'ready') {
        workerReady = true;
        console.log('[STREAM WORKER] Persistent Python streaming worker ready.');
        const waiters = readyWaiters.splice(0);
        waiters.forEach((resolve) => resolve());
        return;
      }
      if (msg.id && pendingRequests.has(msg.id)) {
        const { resolve, timer } = pendingRequests.get(msg.id);
        clearTimeout(timer);
        pendingRequests.delete(msg.id);
        resolve(msg);
      }
    } catch (err) {
      console.error('[STREAM WORKER] Failed to parse stdout:', err.message);
    }
  });

  workerProc.stderr.on('data', (chunk) => {
    const text = chunk.toString().trim();
    if (text && (text.includes('[ERROR]') || text.includes('Traceback'))) {
      console.error('[STREAM WORKER STDERR]', text);
    }
  });

  workerProc.on('exit', (code) => {
    console.warn(`[STREAM WORKER] Exited with code ${code}.`);
    workerReady = false;
    workerProc = null;
    for (const [id, { reject, timer }] of pendingRequests.entries()) {
      clearTimeout(timer);
      reject(new Error(`Streaming worker exited (${code})`));
      pendingRequests.delete(id);
    }
  });
}

async function ensureWorkerReady() {
  startWorker();
  if (workerReady) return;
  await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => {
      reject(new Error('Streaming worker startup timeout'));
    }, 60000);
    readyWaiters.push(() => {
      clearTimeout(timeout);
      resolve();
    });
  });
}

export async function analyzePcmWindow(float32Samples, sampleRate = 16000, claimedSpeakerId = null) {
  await ensureWorkerReady();

  const id = uuidv4();
  const buf = Buffer.from(
    float32Samples.buffer,
    float32Samples.byteOffset,
    float32Samples.byteLength
  );
  const payload = {
    id,
    sampleRate,
    claimedSpeakerId: claimedSpeakerId || null,
    pcmBase64: buf.toString('base64'),
  };

  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      pendingRequests.delete(id);
      reject(new Error('Streaming chunk analysis timeout'));
    }, 25000);

    pendingRequests.set(id, { resolve, reject, timer });
    workerProc.stdin.write(JSON.stringify(payload) + '\n');
  });
}

export function attachWebSocketServer(httpServer, { onSuspiciousAlert, onAuditEvent } = {}) {
  const wss = new WebSocketServer({ server: httpServer, path: '/ws/stream' });

  wss.on('connection', (ws, req) => {
    const sessionId = uuidv4();
    const TARGET_SR = 16000;
    const MAX_WINDOW_SAMPLES = TARGET_SR * 3; // 3.0s rolling window
    const MIN_ANALYSIS_SAMPLES = TARGET_SR * 2.5; // 2.5s minimum speech window

    let rollingBuffer = new Float32Array(0);
    let claimedSpeakerId = null;
    let isProcessing = false;
    let chunkCount = 0;
    let lastAlertAt = 0;

    ws.send(
      JSON.stringify({
        type: 'connected',
        sessionId,
        sampleRate: TARGET_SR,
        windowSeconds: 3.0,
        message: 'Connected to TRUETONE Real-Time WebSocket Stream',
      })
    );

    if (onAuditEvent) {
      onAuditEvent({
        action: 'STREAM_SESSION_START',
        resource: `ws:${sessionId}`,
        ip: req.socket?.remoteAddress || 'unknown',
      });
    }

    const appendSamples = (incomingFloat32) => {
      const combined = new Float32Array(rollingBuffer.length + incomingFloat32.length);
      combined.set(rollingBuffer, 0);
      combined.set(incomingFloat32, rollingBuffer.length);
      if (combined.length > MAX_WINDOW_SAMPLES) {
        rollingBuffer = combined.slice(combined.length - MAX_WINDOW_SAMPLES);
      } else {
        rollingBuffer = combined;
      }
    };

    const processWindow = async () => {
      if (isProcessing) return;
      if (rollingBuffer.length < MIN_ANALYSIS_SAMPLES) {
        const bufferedSec = Number((rollingBuffer.length / TARGET_SR).toFixed(2));
        ws.send(
          JSON.stringify({
            type: 'stream_status',
            sessionId,
            chunkIndex: chunkCount,
            status: 'buffering',
            verdict: 'BUFFERING',
            bufferedSeconds: bufferedSec,
            requiredSeconds: 2.5,
          })
        );
        return;
      }

      isProcessing = true;
      try {
        const snapshot = new Float32Array(rollingBuffer);
        const result = await analyzePcmWindow(snapshot, TARGET_SR, claimedSpeakerId);
        const payload = {
          type: 'detection_result',
          sessionId,
          chunkIndex: chunkCount,
          timestamp: new Date().toISOString(),
          bufferedSeconds: Number((snapshot.length / TARGET_SR).toFixed(2)),
          ...result,
        };

        if (ws.readyState === 1) {
          ws.send(JSON.stringify(payload));
        }

        if (result.suspiciousAlert && Date.now() - lastAlertAt > 5000) {
          lastAlertAt = Date.now();
          if (onSuspiciousAlert) {
            onSuspiciousAlert(payload);
          }
        }
      } catch (err) {
        if (ws.readyState === 1) {
          ws.send(
            JSON.stringify({
              type: 'error',
              sessionId,
              message: err.message,
            })
          );
        }
      } finally {
        isProcessing = false;
      }
    };

    ws.on('message', async (data, isBinary) => {
      try {
        if (isBinary) {
          chunkCount += 1;
          const ab = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
          const float32 = new Float32Array(ab);
          appendSamples(float32);
          await processWindow();
          return;
        }

        const msg = JSON.parse(data.toString());
        if (msg.type === 'config') {
          claimedSpeakerId = msg.claimedSpeakerId || null;
          ws.send(
            JSON.stringify({
              type: 'config_ack',
              sessionId,
              claimedSpeakerId,
            })
          );
        } else if (msg.type === 'reset') {
          rollingBuffer = new Float32Array(0);
          chunkCount = 0;
          ws.send(JSON.stringify({ type: 'reset_ack', sessionId }));
        } else if (msg.type === 'audio_chunk') {
          chunkCount += 1;
          const arr = Array.isArray(msg.pcm) ? new Float32Array(msg.pcm) : new Float32Array(0);
          if (arr.length > 0) {
            appendSamples(arr);
            await processWindow();
          }
        }
      } catch (err) {
        if (ws.readyState === 1) {
          ws.send(JSON.stringify({ type: 'error', message: err.message }));
        }
      }
    });

    ws.on('close', () => {
      rollingBuffer = new Float32Array(0);
    });
  });

  console.log('🔌 WebSocket Real-Time Audio Stream server attached at /ws/stream');
  return wss;
}
