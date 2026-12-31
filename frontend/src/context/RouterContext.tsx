/**
 * PURPOSE: Remembers the address of the open page, such as /overview, and changes it.
 * WHY:     The site has only a few pages, so these lines are enough and no router library is needed.
 */
import { createContext, useCallback, useContext, useEffect, useState } from "react";

interface RouterContextValue {
  pathname: string;
  navigate: (to: string, options?: { replace?: boolean }) => void;
}

const RouterContext = createContext<RouterContextValue | null>(null);

function normalizePath(rawPath: string): string {
  if (!rawPath) return "/";
  const trimmed = rawPath.split("?")[0].split("#")[0].replace(/\/+$/, "");
  return trimmed === "" ? "/" : trimmed;
}

export function RouterProvider({
  initialPath,
  children,
}: {
  initialPath?: string;
  children: React.ReactNode;
}) {
  const [pathname, setPathname] = useState<string>(() => {
    if (initialPath) {
      const normalized = normalizePath(initialPath);
      window.history.replaceState(null, "", normalized);
      return normalized;
    }
    return normalizePath(window.location.pathname);
  });

  // The back and forward buttons of the browser.
  useEffect(() => {
    const onPopState = () => {
      setPathname(normalizePath(window.location.pathname));
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const navigate = useCallback((to: string, options?: { replace?: boolean }) => {
    const target = normalizePath(to);
    setPathname((prev) => {
      if (prev === target) return prev;
      if (options?.replace) {
        window.history.replaceState(null, "", target);
      } else {
        window.history.pushState(null, "", target);
      }
      return target;
    });
  }, []);

  return (
    <RouterContext.Provider value={{ pathname, navigate }}>
      {children}
    </RouterContext.Provider>
  );
}

export function useRouter(): RouterContextValue {
  const ctx = useContext(RouterContext);
  if (!ctx) {
    throw new Error("useRouter must be used inside RouterProvider");
  }
  return ctx;
}
