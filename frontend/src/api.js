
import axios from "axios";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "https://localhost:8003";

const TOKEN_KEY = "medifed_admin_token";
const EXPIRY_KEY = "medifed_admin_token_expires_at";
const SESSION_EXPIRED_EVENT = "medifed:session-expired";

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 10000,
  headers: {
    "Content-Type": "application/json",
  },
});

let expiryTimer = null;

function notifySessionExpired() {
  window.dispatchEvent(new CustomEvent(SESSION_EXPIRED_EVENT));
}

function clearStoredSession() {
  sessionStorage.removeItem(TOKEN_KEY);
  sessionStorage.removeItem(EXPIRY_KEY);

  if (expiryTimer !== null) {
    window.clearTimeout(expiryTimer);
    expiryTimer = null;
  }
}

function scheduleExpiry(expiresAt) {
  if (expiryTimer !== null) {
    window.clearTimeout(expiryTimer);
  }

  const delay = Math.max(0, expiresAt - Date.now());

  expiryTimer = window.setTimeout(() => {
    clearStoredSession();
    notifySessionExpired();
  }, delay);
}

export function getAdminToken() {
  const token = sessionStorage.getItem(TOKEN_KEY);
  const expiresAt = Number(sessionStorage.getItem(EXPIRY_KEY));

  if (!token || !Number.isFinite(expiresAt) || expiresAt <= Date.now()) {
    if (token || sessionStorage.getItem(EXPIRY_KEY)) {
      clearStoredSession();
    }
    return null;
  }

  return token;
}

export function logoutAdmin() {
  clearStoredSession();
}

export async function adminLogin(secret) {
  const response = await api.post("/admin/token", { secret });

  const token = response.data.access_token;
  const expiresIn = Number(response.data.expires_in);

  if (!token || !Number.isFinite(expiresIn) || expiresIn <= 0) {
    throw new Error("The server returned an invalid login response.");
  }

  const expiresAt = Date.now() + expiresIn * 1000;

  sessionStorage.setItem(TOKEN_KEY, token);
  sessionStorage.setItem(EXPIRY_KEY, String(expiresAt));
  scheduleExpiry(expiresAt);

  return response.data;
}

api.interceptors.request.use((config) => {
  const token = getAdminToken();

  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }

  return config;
});

api.interceptors.response.use(
  (response) => response,
  (error) => {
    const status = error.response?.status;
    const requestUrl = error.config?.url || "";

    if (
      (status === 401 || status === 403) &&
      !requestUrl.includes("/admin/token")
    ) {
      clearStoredSession();
      notifySessionExpired();
    }

    return Promise.reject(error);
  }
);

export async function checkBackendHealth() {
  const response = await api.get("/dashboard");
  return response.data;
}

export async function getGlobalModel() {
  const response = await api.get("/model");
  return response.data;
}

export default api;
