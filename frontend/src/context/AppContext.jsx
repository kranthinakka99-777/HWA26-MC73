import React, { createContext, useContext, useState, useEffect } from 'react';
import { translations, LANGUAGES } from '../i18n/translations';
import { API_BASE, safeFetch } from '../services/api';

const AppContext = createContext(null);

export function AppProvider({ children }) {
  const [language, setLanguage] = useState(() => localStorage.getItem('truetone_lang') || 'en');
  const [elderMode, setElderMode] = useState(() => localStorage.getItem('truetone_elder_mode') === 'true');
  const [user, setUser] = useState(() => {
    try {
      const saved = localStorage.getItem('truetone_auth_user');
      return saved ? JSON.parse(saved) : null;
    } catch {
      return null;
    }
  });
  const [token, setToken] = useState(() => localStorage.getItem('truetone_auth_token') || '');

  useEffect(() => {
    localStorage.setItem('truetone_lang', language);
  }, [language]);

  useEffect(() => {
    localStorage.setItem('truetone_elder_mode', String(elderMode));
  }, [elderMode]);

  const t = (key) => {
    return translations[language]?.[key] || translations.en[key] || key;
  };

  const login = async (identifier, password) => {
    const data = await safeFetch(`${API_BASE}/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ identifier, password }),
    });
    setUser(data.user);
    setToken(data.token);
    localStorage.setItem('truetone_auth_user', JSON.stringify(data.user));
    localStorage.setItem('truetone_auth_token', data.token);
    return data.user;
  };

  const register = async (username, email, password, fullName) => {
    const data = await safeFetch(`${API_BASE}/auth/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, email, password, fullName }),
    });
    setUser(data.user);
    setToken(data.token);
    localStorage.setItem('truetone_auth_user', JSON.stringify(data.user));
    localStorage.setItem('truetone_auth_token', data.token);
    return data.user;
  };

  const logout = () => {
    setUser(null);
    setToken('');
    localStorage.removeItem('truetone_auth_user');
    localStorage.removeItem('truetone_auth_token');
  };

  return (
    <AppContext.Provider
      value={{
        language,
        setLanguage,
        languages: LANGUAGES,
        t,
        elderMode,
        setElderMode,
        user,
        token,
        login,
        register,
        logout,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useAppContext() {
  return useContext(AppContext);
}
