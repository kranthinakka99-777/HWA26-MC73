import test from 'node:test';
import assert from 'node:assert/strict';
import WebSocket from 'ws';

const API_BASE = process.env.TEST_API_BASE || 'http://localhost:5051/api';
const WS_URL = process.env.TEST_WS_URL || 'ws://localhost:5051/ws/stream';

async function apiJson(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  const data = await res.json().catch(() => ({}));
  return { status: res.status, data };
}

test('GET /api/health returns ONLINE', async () => {
  const { status, data } = await apiJson('/health');
  assert.equal(status, 200);
  assert.equal(data.status, 'ONLINE');
});

test('GET /api/model/evaluation returns measured EER/FAR/FRR metrics', async () => {
  const { status, data } = await apiJson('/model/evaluation');
  assert.equal(status, 200);
  assert.equal(data.success, true);
  assert.ok(data.report.testEvaluation.antiSpoofCNN.eerPercent >= 0);
  assert.ok(data.report.testEvaluation.antiSpoofCNN.accuracyPercent > 0);
});

test('RBAC: unauthenticated /audit-logs returns 401; Registered User gets 403; Admin & Analyst get 200', async () => {
  const unauth = await apiJson('/audit-logs');
  assert.equal(unauth.status, 401);

  const userLogin = await apiJson('/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ identifier: 'user@truetone.ai', password: 'User@TrueTone2026' }),
  });
  assert.equal(userLogin.status, 200);
  assert.equal(userLogin.data.user.role, 'Registered User');
  const userToken = userLogin.data.token;

  const userAudit = await apiJson('/audit-logs', {
    headers: { Authorization: `Bearer ${userToken}` },
  });
  assert.equal(userAudit.status, 403);

  const analystLogin = await apiJson('/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ identifier: 'analyst@truetone.ai', password: 'Analyst@TrueTone2026' }),
  });
  assert.equal(analystLogin.status, 200);
  assert.equal(analystLogin.data.user.role, 'Security Analyst');

  const analystAudit = await apiJson('/audit-logs', {
    headers: { Authorization: `Bearer ${analystLogin.data.token}` },
  });
  assert.equal(analystAudit.status, 200);
  assert.ok(Array.isArray(analystAudit.data.logs));

  const adminLogin = await apiJson('/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ identifier: 'admin@truetone.ai', password: 'Admin@TrueTone2026' }),
  });
  assert.equal(adminLogin.status, 200);
  const adminUsers = await apiJson('/auth/users', {
    headers: { Authorization: `Bearer ${adminLogin.data.token}` },
  });
  assert.equal(adminUsers.status, 200);
  assert.ok(adminUsers.data.users.length >= 3);
});

test('Voice Sample Encryption & Cross-User Isolation', async () => {
  // Login as User A
  const loginA = await apiJson('/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ identifier: 'user@truetone.ai', password: 'User@TrueTone2026' }),
  });
  const tokenA = loginA.data.token;

  // Register User B
  const uniqueName = `member_${Date.now()}`;
  const regB = await apiJson('/auth/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      username: uniqueName,
      email: `${uniqueName}@truetone.ai`,
      password: 'Member@Password1',
      fullName: 'Member B',
    }),
  });
  assert.equal(regB.status, 201);
  const tokenB = regB.data.token;

  // User A uploads a private encrypted voice sample
  const form = new FormData();
  const dummyWav = new Blob([new Uint8Array(1024)], { type: 'audio/wav' });
  form.append('audio', dummyWav, 'private_a.wav');

  const uploadRes = await fetch(`${API_BASE}/voice-samples`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${tokenA}` },
    body: form,
  });
  const uploadData = await uploadRes.json();
  assert.equal(uploadRes.status, 201);
  assert.equal(uploadData.sample.encrypted, true);
  const sampleId = uploadData.sample.sampleId;

  // User A can read it
  const readA = await apiJson(`/voice-samples/${sampleId}`, {
    headers: { Authorization: `Bearer ${tokenA}` },
  });
  assert.equal(readA.status, 200);

  // User B is blocked with 403 Forbidden
  const readB = await apiJson(`/voice-samples/${sampleId}`, {
    headers: { Authorization: `Bearer ${tokenB}` },
  });
  assert.equal(readB.status, 403);
});

test('WebSocket /ws/stream connects and processes continuous PCM audio chunks', async () => {
  await new Promise((resolve, reject) => {
    const ws = new WebSocket(WS_URL);
    const timeout = setTimeout(() => {
      ws.close();
      reject(new Error('WebSocket test timed out'));
    }, 15000);

    let gotConnected = false;
    let gotStreamStatus = false;

    ws.on('message', (raw) => {
      const msg = JSON.parse(raw.toString());
      if (msg.type === 'connected') {
        gotConnected = true;
        // Send a 0.5s Float32 PCM chunk (8000 samples)
        const chunk = new Float32Array(8000);
        ws.send(Buffer.from(chunk.buffer));
      } else if (msg.type === 'stream_status' || msg.type === 'detection_result') {
        gotStreamStatus = true;
        clearTimeout(timeout);
        ws.close();
        assert.equal(gotConnected, true);
        assert.equal(gotStreamStatus, true);
        resolve();
      }
    });

    ws.on('error', (err) => {
      clearTimeout(timeout);
      reject(err);
    });
  });
});
