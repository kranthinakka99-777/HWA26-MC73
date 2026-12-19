import React, { useState, useEffect } from 'react';
import { X, Shield, Lock, UserCheck, FileSearch } from 'lucide-react';
import { useAppContext } from '../context/AppContext';
import { API_BASE, safeFetch } from '../services/api';

export default function AuthModal({ isOpen, onClose, initialTab = 'auth' }) {
  const { user, login, register, logout } = useAppContext();
  const [tab, setTab] = useState(initialTab);
  const [mode, setMode] = useState('login');
  const [identifier, setIdentifier] = useState('');
  const [email, setEmail] = useState('');
  const [username, setUsername] = useState('');
  const [fullName, setFullName] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [auditLogs, setAuditLogs] = useState([]);

  useEffect(() => {
    if (isOpen && tab === 'audit' && user && (user.role === 'Administrator' || user.role === 'Security Analyst')) {
      safeFetch(`${API_BASE}/audit-logs?limit=50`)
        .then((d) => setAuditLogs(d.logs || []))
        .catch((err) => setError(err.message));
    }
  }, [isOpen, tab, user]);

  if (!isOpen) return null;

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      if (mode === 'login') {
        await login(identifier, password);
      } else {
        await register(username, email, password, fullName);
      }
      onClose();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const quickLogin = async (id, pw) => {
    setError('');
    setLoading(true);
    try {
      await login(id, pw);
      onClose();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-[100] bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-2xl bg-slate-900 border border-slate-700 rounded-2xl shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-800">
          <div className="flex items-center gap-2">
            <Shield className="w-5 h-5 text-cyan-400" />
            <h2 className="text-base font-bold text-white font-mono">
              RBAC Security & Access Control
            </h2>
          </div>
          <button onClick={onClose} className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800">
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="flex border-b border-slate-800 px-6 gap-4 text-xs font-mono">
          <button
            onClick={() => setTab('auth')}
            className={`py-3 border-b-2 ${tab === 'auth' ? 'border-cyan-400 text-cyan-400' : 'border-transparent text-slate-400'}`}
          >
            <span className="flex items-center gap-1.5"><Lock className="w-3.5 h-3.5" /> Account & Roles</span>
          </button>
          {user && (user.role === 'Administrator' || user.role === 'Security Analyst') && (
            <button
              onClick={() => setTab('audit')}
              className={`py-3 border-b-2 ${tab === 'audit' ? 'border-cyan-400 text-cyan-400' : 'border-transparent text-slate-400'}`}
            >
              <span className="flex items-center gap-1.5"><FileSearch className="w-3.5 h-3.5" /> Audit Logs</span>
            </button>
          )}
        </div>

        <div className="p-6 max-h-[75vh] overflow-y-auto">
          {error && (
            <div className="mb-4 p-3 rounded-xl bg-rose-950/60 border border-rose-500/40 text-rose-300 text-xs font-mono">
              {error}
            </div>
          )}

          {tab === 'auth' && (
            <div className="space-y-5">
              {user ? (
                <div className="p-4 rounded-xl bg-slate-950 border border-emerald-500/30 flex items-center justify-between">
                  <div>
                    <div className="text-sm font-bold text-white flex items-center gap-2">
                      <UserCheck className="w-4 h-4 text-emerald-400" />
                      {user.fullName || user.username}
                    </div>
                    <div className="text-xs font-mono text-slate-400 mt-1">
                      {user.email} • Role: <span className="text-cyan-400 font-bold">{user.role}</span>
                    </div>
                  </div>
                  <button
                    onClick={logout}
                    className="px-4 py-2 rounded-xl bg-rose-600/20 border border-rose-500/40 text-rose-300 text-xs font-mono hover:bg-rose-600/30"
                  >
                    Sign Out
                  </button>
                </div>
              ) : (
                <>
                  <div className="flex gap-2">
                    <button
                      onClick={() => setMode('login')}
                      className={`px-4 py-2 rounded-xl text-xs font-mono ${mode === 'login' ? 'bg-cyan-600 text-white' : 'bg-slate-800 text-slate-300'}`}
                    >
                      Sign In
                    </button>
                    <button
                      onClick={() => setMode('register')}
                      className={`px-4 py-2 rounded-xl text-xs font-mono ${mode === 'register' ? 'bg-cyan-600 text-white' : 'bg-slate-800 text-slate-300'}`}
                    >
                      Register (Member)
                    </button>
                  </div>

                  <form onSubmit={handleSubmit} className="space-y-3">
                    {mode === 'login' ? (
                      <input
                        type="text"
                        placeholder="Email or Username"
                        value={identifier}
                        onChange={(e) => setIdentifier(e.target.value)}
                        required
                        className="w-full px-4 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-sm text-white"
                      />
                    ) : (
                      <>
                        <input
                          type="text"
                          placeholder="Full Name"
                          value={fullName}
                          onChange={(e) => setFullName(e.target.value)}
                          required
                          className="w-full px-4 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-sm text-white"
                        />
                        <input
                          type="text"
                          placeholder="Username"
                          value={username}
                          onChange={(e) => setUsername(e.target.value)}
                          required
                          className="w-full px-4 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-sm text-white"
                        />
                        <input
                          type="email"
                          placeholder="Email"
                          value={email}
                          onChange={(e) => setEmail(e.target.value)}
                          required
                          className="w-full px-4 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-sm text-white"
                        />
                      </>
                    )}
                    <input
                      type="password"
                      placeholder="Password"
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      required
                      className="w-full px-4 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-sm text-white"
                    />
                    <button
                      type="submit"
                      disabled={loading}
                      className="w-full py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-semibold text-sm transition"
                    >
                      {loading ? 'Authenticating...' : mode === 'login' ? 'Sign In' : 'Create Account'}
                    </button>
                  </form>

                  <div className="pt-3 border-t border-slate-800">
                    <div className="text-[11px] font-mono text-slate-400 mb-2">
                      Quick Role Access (Seeded Accounts):
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                      <button
                        type="button"
                        onClick={() => quickLogin('admin@truetone.ai', 'Admin@TrueTone2026')}
                        className="p-2.5 rounded-xl bg-slate-950 border border-slate-800 hover:border-cyan-500/50 text-left"
                      >
                        <div className="text-xs font-bold text-cyan-400">Administrator</div>
                        <div className="text-[10px] text-slate-400 font-mono">Full Access + Audit</div>
                      </button>
                      <button
                        type="button"
                        onClick={() => quickLogin('analyst@truetone.ai', 'Analyst@TrueTone2026')}
                        className="p-2.5 rounded-xl bg-slate-950 border border-slate-800 hover:border-emerald-500/50 text-left"
                      >
                        <div className="text-xs font-bold text-emerald-400">Security Analyst</div>
                        <div className="text-[10px] text-slate-400 font-mono">SOC + Incidents + Audit</div>
                      </button>
                      <button
                        type="button"
                        onClick={() => quickLogin('user@truetone.ai', 'User@TrueTone2026')}
                        className="p-2.5 rounded-xl bg-slate-950 border border-slate-800 hover:border-amber-500/50 text-left"
                      >
                        <div className="text-xs font-bold text-amber-400">Registered User</div>
                        <div className="text-[10px] text-slate-400 font-mono">Private Voice Isolation</div>
                      </button>
                    </div>
                  </div>
                </>
              )}
            </div>
          )}

          {tab === 'audit' && (
            <div className="space-y-2">
              {auditLogs.length === 0 ? (
                <p className="text-xs font-mono text-slate-400">No audit events recorded yet.</p>
              ) : (
                auditLogs.map((log) => (
                  <div key={log.id} className="p-3 rounded-xl bg-slate-950 border border-slate-800 text-xs font-mono flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                    <div>
                      <span className={`px-1.5 py-0.5 rounded text-[10px] mr-2 ${log.status === 'DENIED' ? 'bg-rose-500/20 text-rose-400' : 'bg-emerald-500/20 text-emerald-400'}`}>
                        {log.status}
                      </span>
                      <span className="text-white font-bold">{log.action}</span>
                      <span className="text-slate-400 ml-2">{log.resource}</span>
                    </div>
                    <div className="text-slate-500 text-[11px]">
                      {log.username} ({log.role}) • {new Date(log.timestamp).toLocaleTimeString()}
                    </div>
                  </div>
                ))
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
