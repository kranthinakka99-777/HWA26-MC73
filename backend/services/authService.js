import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { DatabaseSync } from 'node:sqlite';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DATA_DIR = path.join(__dirname, '..', 'data');
const SECURITY_DB_PATH = path.join(DATA_DIR, 'security.db');

export const ROLES = {
  ADMIN: 'Administrator',
  USER: 'Registered User',
  ANALYST: 'Security Analyst',
};

const VALID_ROLES = new Set(Object.values(ROLES));

function getJwtSecret() {
  return process.env.JWT_SECRET || 'truetone-dev-jwt-secret-change-in-production';
}

function getEncryptionKey() {
  const raw =
    process.env.VOICE_ENCRYPTION_KEY ||
    process.env.JWT_SECRET ||
    'truetone-dev-voice-encryption-key-change-in-prod';
  return crypto.createHash('sha256').update(raw).digest();
}

export function encryptBuffer(buf) {
  const iv = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv('aes-256-gcm', getEncryptionKey(), iv);
  const encrypted = Buffer.concat([cipher.update(buf), cipher.final()]);
  const tag = cipher.getAuthTag();
  return Buffer.concat([iv, tag, encrypted]).toString('base64');
}

export function decryptBuffer(b64) {
  const raw = Buffer.from(b64, 'base64');
  const iv = raw.subarray(0, 12);
  const tag = raw.subarray(12, 28);
  const data = raw.subarray(28);
  const decipher = crypto.createDecipheriv('aes-256-gcm', getEncryptionKey(), iv);
  decipher.setAuthTag(tag);
  return Buffer.concat([decipher.update(data), decipher.final()]);
}

function hashPassword(password) {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, salt, 64).toString('hex');
  return `scrypt:${salt}:${derived}`;
}

function verifyPassword(password, storedHash) {
  const parts = String(storedHash).split(':');
  if (parts.length !== 3 || parts[0] !== 'scrypt') return false;
  const [, salt, hexHash] = parts;
  const derived = crypto.scryptSync(password, salt, 64);
  const expected = Buffer.from(hexHash, 'hex');
  if (derived.length !== expected.length) return false;
  return crypto.timingSafeEqual(derived, expected);
}

function base64UrlEncode(input) {
  return Buffer.from(input)
    .toString('base64')
    .replace(/=/g, '')
    .replace(/\+/g, '-')
    .replace(/\//g, '_');
}

function base64UrlDecode(str) {
  const pad = 4 - (str.length % 4);
  const padded = str + (pad < 4 ? '='.repeat(pad) : '');
  return Buffer.from(padded.replace(/-/g, '+').replace(/_/g, '/'), 'base64').toString('utf8');
}

export function signJwt(payload, expiresInSeconds = 43200) {
  const header = base64UrlEncode(JSON.stringify({ alg: 'HS256', typ: 'JWT' }));
  const now = Math.floor(Date.now() / 1000);
  const body = base64UrlEncode(
    JSON.stringify({ ...payload, iat: now, exp: now + expiresInSeconds })
  );
  const sig = crypto
    .createHmac('sha256', getJwtSecret())
    .update(`${header}.${body}`)
    .digest('base64')
    .replace(/=/g, '')
    .replace(/\+/g, '-')
    .replace(/\//g, '_');
  return `${header}.${body}.${sig}`;
}

export function verifyJwt(token) {
  if (!token || typeof token !== 'string') return null;
  const parts = token.split('.');
  if (parts.length !== 3) return null;
  const [header, body, sig] = parts;
  const expectedSig = crypto
    .createHmac('sha256', getJwtSecret())
    .update(`${header}.${body}`)
    .digest('base64')
    .replace(/=/g, '')
    .replace(/\+/g, '-')
    .replace(/\//g, '_');
  const sigBuf = Buffer.from(sig);
  const expBuf = Buffer.from(expectedSig);
  if (sigBuf.length !== expBuf.length || !crypto.timingSafeEqual(sigBuf, expBuf)) {
    return null;
  }
  try {
    const decoded = JSON.parse(base64UrlDecode(body));
    if (decoded.exp && decoded.exp < Math.floor(Date.now() / 1000)) {
      return null;
    }
    return decoded;
  } catch {
    return null;
  }
}

let dbInstance = null;

export function getSecurityDb() {
  if (dbInstance) return dbInstance;
  if (!fs.existsSync(DATA_DIR)) fs.mkdirSync(DATA_DIR, { recursive: true });
  dbInstance = new DatabaseSync(SECURITY_DB_PATH);
  dbInstance.exec(`
    CREATE TABLE IF NOT EXISTS users (
      id TEXT PRIMARY KEY,
      username TEXT UNIQUE NOT NULL,
      email TEXT UNIQUE NOT NULL,
      password_hash TEXT NOT NULL,
      role TEXT NOT NULL,
      full_name TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS audit_logs (
      id TEXT PRIMARY KEY,
      timestamp TEXT NOT NULL,
      user_id TEXT,
      username TEXT,
      role TEXT,
      action TEXT NOT NULL,
      resource TEXT,
      status TEXT NOT NULL,
      details TEXT,
      ip_address TEXT
    );

    CREATE TABLE IF NOT EXISTS protected_voice_samples (
      sample_id TEXT PRIMARY KEY,
      owner_user_id TEXT NOT NULL,
      speaker_id TEXT,
      filename TEXT,
      encrypted_audio_b64 TEXT NOT NULL,
      sha256_hash TEXT NOT NULL,
      created_at TEXT NOT NULL
    );
  `);

  // Seed default RBAC users if users table is empty
  const countRow = dbInstance.prepare('SELECT COUNT(*) AS cnt FROM users').get();
  if (countRow.cnt === 0) {
    const now = new Date().toISOString();
    const insert = dbInstance.prepare(
      'INSERT INTO users (id, username, email, password_hash, role, full_name, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)'
    );
    insert.run(
      'usr-admin-001',
      'admin',
      'admin@truetone.ai',
      hashPassword('Admin@TrueTone2026'),
      ROLES.ADMIN,
      'System Administrator',
      now
    );
    insert.run(
      'usr-analyst-001',
      'analyst',
      'analyst@truetone.ai',
      hashPassword('Analyst@TrueTone2026'),
      ROLES.ANALYST,
      'SOC Security Analyst',
      now
    );
    insert.run(
      'usr-member-001',
      'user',
      'user@truetone.ai',
      hashPassword('User@TrueTone2026'),
      ROLES.USER,
      'Registered Member',
      now
    );
  }

  return dbInstance;
}

export function logAuditEvent({
  user = null,
  action,
  resource = null,
  status = 'SUCCESS',
  details = null,
  ipAddress = 'unknown',
}) {
  try {
    const db = getSecurityDb();
    db.prepare(
      `INSERT INTO audit_logs (id, timestamp, user_id, username, role, action, resource, status, details, ip_address)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    ).run(
      crypto.randomUUID(),
      new Date().toISOString(),
      user?.id || null,
      user?.username || 'anonymous',
      user?.role || 'Anonymous',
      action,
      resource,
      status,
      typeof details === 'string' ? details : details ? JSON.stringify(details) : null,
      ipAddress
    );
  } catch (err) {
    console.error('[AUDIT LOG ERROR]', err.message);
  }
}

export function registerUser({ username, email, password, fullName, role = ROLES.USER }) {
  const db = getSecurityDb();
  const safeRole = VALID_ROLES.has(role) ? role : ROLES.USER;
  if (!username || !email || !password || password.length < 6) {
    throw new Error('Username, valid email, and password (min 6 chars) are required.');
  }
  const existing = db
    .prepare('SELECT id FROM users WHERE email = ? OR username = ?')
    .get(email.toLowerCase(), username.toLowerCase());
  if (existing) {
    throw new Error('User with this email or username already exists.');
  }
  const id = `usr-${crypto.randomUUID().slice(0, 8)}`;
  const createdAt = new Date().toISOString();
  db.prepare(
    'INSERT INTO users (id, username, email, password_hash, role, full_name, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)'
  ).run(
    id,
    username.toLowerCase(),
    email.toLowerCase(),
    hashPassword(password),
    safeRole,
    fullName || username,
    createdAt
  );
  const user = { id, username: username.toLowerCase(), email: email.toLowerCase(), role: safeRole, fullName: fullName || username };
  return { user, token: signJwt(user) };
}

export function authenticateUser(identifier, password) {
  const db = getSecurityDb();
  const norm = String(identifier || '').trim().toLowerCase();
  const row = db
    .prepare('SELECT * FROM users WHERE email = ? OR username = ?')
    .get(norm, norm);
  if (!row || !verifyPassword(password, row.password_hash)) {
    return null;
  }
  const user = {
    id: row.id,
    username: row.username,
    email: row.email,
    role: row.role,
    fullName: row.full_name,
  };
  return { user, token: signJwt(user) };
}

export function listUsers() {
  const db = getSecurityDb();
  return db
    .prepare('SELECT id, username, email, role, full_name, created_at FROM users ORDER BY created_at DESC')
    .all();
}

export function updateUserRole(userId, newRole) {
  if (!VALID_ROLES.has(newRole)) {
    throw new Error(`Invalid role. Must be one of: ${Array.from(VALID_ROLES).join(', ')}`);
  }
  const db = getSecurityDb();
  const res = db.prepare('UPDATE users SET role = ? WHERE id = ?').run(newRole, userId);
  return res.changes > 0;
}

export function getAuditLogs(limit = 100) {
  const db = getSecurityDb();
  return db
    .prepare('SELECT * FROM audit_logs ORDER BY timestamp DESC LIMIT ?')
    .all(Math.min(500, Math.max(1, Number(limit) || 100)));
}

export function storeEncryptedVoiceSample({ ownerUserId, speakerId = null, filename = 'sample.wav', audioBuffer }) {
  const db = getSecurityDb();
  const sampleId = `smp-${crypto.randomUUID().slice(0, 12)}`;
  const sha256 = crypto.createHash('sha256').update(audioBuffer).digest('hex');
  const encryptedB64 = encryptBuffer(audioBuffer);
  const createdAt = new Date().toISOString();
  db.prepare(
    `INSERT INTO protected_voice_samples (sample_id, owner_user_id, speaker_id, filename, encrypted_audio_b64, sha256_hash, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?)`
  ).run(sampleId, ownerUserId, speakerId, filename, encryptedB64, sha256, createdAt);
  return { sampleId, ownerUserId, speakerId, filename, sha256, encrypted: true, createdAt };
}

export function getEncryptedVoiceSample(sampleId) {
  const db = getSecurityDb();
  const row = db
    .prepare('SELECT * FROM protected_voice_samples WHERE sample_id = ?')
    .get(sampleId);
  if (!row) return null;
  return {
    sampleId: row.sample_id,
    ownerUserId: row.owner_user_id,
    speakerId: row.speaker_id,
    filename: row.filename,
    sha256: row.sha256_hash,
    createdAt: row.created_at,
    audioBuffer: decryptBuffer(row.encrypted_audio_b64),
  };
}

export function listProtectedVoiceSamples(user) {
  const db = getSecurityDb();
  if (user.role === ROLES.ADMIN || user.role === ROLES.ANALYST) {
    return db
      .prepare('SELECT sample_id, owner_user_id, speaker_id, filename, sha256_hash, created_at FROM protected_voice_samples ORDER BY created_at DESC')
      .all();
  }
  return db
    .prepare('SELECT sample_id, owner_user_id, speaker_id, filename, sha256_hash, created_at FROM protected_voice_samples WHERE owner_user_id = ? ORDER BY created_at DESC')
    .all(user.id);
}

// Express Middlewares
export function extractToken(req) {
  const auth = req.headers.authorization || '';
  if (auth.startsWith('Bearer ')) return auth.slice(7).trim();
  if (req.query?.token) return String(req.query.token);
  return null;
}

export function optionalAuth(req, res, next) {
  const token = extractToken(req);
  if (token) {
    const decoded = verifyJwt(token);
    if (decoded) req.user = decoded;
  }
  next();
}

export function requireAuth(req, res, next) {
  const token = extractToken(req);
  const decoded = verifyJwt(token);
  if (!decoded) {
    logAuditEvent({
      action: 'UNAUTHORIZED_ACCESS',
      resource: `${req.method} ${req.originalUrl}`,
      status: 'DENIED',
      details: 'Missing or invalid Bearer token',
      ipAddress: req.ip,
    });
    return res.status(401).json({ error: 'Authentication required. Please log in.' });
  }
  req.user = decoded;
  next();
}

export function requireRole(...allowedRoles) {
  return (req, res, next) => {
    if (!req.user) {
      return res.status(401).json({ error: 'Authentication required.' });
    }
    if (!allowedRoles.includes(req.user.role)) {
      logAuditEvent({
        user: req.user,
        action: 'FORBIDDEN_ROLE_ACCESS',
        resource: `${req.method} ${req.originalUrl}`,
        status: 'DENIED',
        details: `Role '${req.user.role}' not in [${allowedRoles.join(', ')}]`,
        ipAddress: req.ip,
      });
      return res.status(403).json({
        error: `Access denied. Required role: ${allowedRoles.join(' or ')}.`,
      });
    }
    next();
  };
}
