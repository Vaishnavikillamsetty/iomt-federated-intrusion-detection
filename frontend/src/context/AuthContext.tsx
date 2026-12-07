import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import {
  apiClient,
  ApiError,
  setAuthTokenAccessor,
  setUnauthorizedHandler,
} from "../api/client";
import type { AuthenticatedUser, UserRole } from "../api/types";
import { useRouter } from "./RouterContext";

const SESSION_TOKEN_KEY = "iomt_soc_access_token";
const VALID_ROLES: ReadonlySet<string> = new Set<UserRole>(["admin", "analyst", "viewer"]);

export function isValidUserRole(role: unknown): role is UserRole {
  return typeof role === "string" && VALID_ROLES.has(role);
}

function readStoredToken(): string | null {
  try {
    const raw = window.sessionStorage.getItem(SESSION_TOKEN_KEY);
    return raw && raw.trim().length > 0 ? raw.trim() : null;
  } catch {
    return null;
  }
}

function writeStoredToken(token: string | null): void {
  try {
    if (token) {
      window.sessionStorage.setItem(SESSION_TOKEN_KEY, token);
    } else {
      window.sessionStorage.removeItem(SESSION_TOKEN_KEY);
    }
  } catch {
    // Ignore storage quota or sandbox restrictions; in-memory state still works.
  }
}

interface AuthContextValue {
  token: string | null;
  user: AuthenticatedUser | null;
  role: UserRole | null;
  isAuthenticated: boolean;
  isInitializing: boolean;
  authLoading: boolean;
  authNotice: string | null;
  clearAuthNotice: () => void;
  login: (email: string, password: string) => Promise<AuthenticatedUser>;
  logout: (notice?: string) => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const { navigate } = useRouter();
  const [token, setToken] = useState<string | null>(() => readStoredToken());
  const [user, setUser] = useState<AuthenticatedUser | null>(null);
  const [isInitializing, setIsInitializing] = useState<boolean>(() => readStoredToken() !== null);
  const [authLoading, setAuthLoading] = useState(false);
  const [authNotice, setAuthNotice] = useState<string | null>(null);

  const tokenRef = useRef<string | null>(token);
  tokenRef.current = token;

  const clearSession = useCallback(
    (notice?: string, redirectLogin = true) => {
      tokenRef.current = null;
      setToken(null);
      setUser(null);
      writeStoredToken(null);
      if (notice) {
        setAuthNotice(notice);
      }
      if (redirectLogin) {
        navigate("/login", { replace: true });
      }
    },
    [navigate]
  );

  // Register synchronous token accessor & global 401 handler once cleanly.
  useEffect(() => {
    setAuthTokenAccessor(() => tokenRef.current);
    setUnauthorizedHandler(() => {
      if (tokenRef.current !== null) {
        clearSession("Session expired or invalid token. Please sign in again.", true);
      } else {
        navigate("/login", { replace: true });
      }
    });
    return () => {
      setAuthTokenAccessor(null);
      setUnauthorizedHandler(null);
    };
  }, [clearSession, navigate]);

  // Restore session from sessionStorage once on mount using GET /auth/me.
  useEffect(() => {
    const stored = readStoredToken();
    if (!stored) {
      setIsInitializing(false);
      return;
    }

    const controller = new AbortController();
    setIsInitializing(true);
    tokenRef.current = stored;

    apiClient
      .getAuthMe(controller.signal)
      .then((res) => {
        if (controller.signal.aborted) return;
        if (!res?.user || !isValidUserRole(res.user.role)) {
          clearSession("Invalid user role claim.", true);
          return;
        }
        setToken(stored);
        setUser(res.user);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        if (err instanceof ApiError && err.status === 401) {
          clearSession("Your previous session expired. Please sign in again.", true);
        } else {
          // Backend unreachable on refresh; clear stale unverified state safely without looping.
          clearSession("Unable to verify session with backend.", true);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setIsInitializing(false);
        }
      });

    return () => controller.abort();
  }, [clearSession]);

  const login = useCallback(async (email: string, password: string): Promise<AuthenticatedUser> => {
    setAuthLoading(true);
    setAuthNotice(null);
    try {
      const res = await apiClient.login({ email: email.trim(), password });
      if (!res?.access_token || !res?.user || !isValidUserRole(res.user.role)) {
        throw new Error("Server returned an invalid authentication payload.");
      }
      tokenRef.current = res.access_token;
      setToken(res.access_token);
      setUser(res.user);
      writeStoredToken(res.access_token);
      return res.user;
    } finally {
      setAuthLoading(false);
    }
  }, []);

  const logout = useCallback(
    (notice?: string) => {
      clearSession(notice, true);
    },
    [clearSession]
  );

  const clearAuthNotice = useCallback(() => setAuthNotice(null), []);

  const role: UserRole | null = user && isValidUserRole(user.role) ? user.role : null;
  const isAuthenticated = Boolean(token && user && role);

  return (
    <AuthContext.Provider
      value={{
        token,
        user,
        role,
        isAuthenticated,
        isInitializing,
        authLoading,
        authNotice,
        clearAuthNotice,
        login,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider");
  }
  return ctx;
}
