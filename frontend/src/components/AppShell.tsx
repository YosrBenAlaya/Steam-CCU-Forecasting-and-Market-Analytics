import { useEffect, useState } from "react";
import { Outlet, useLocation, useNavigate } from "react-router-dom";
import { useRole } from "../context/role-context";
import { navItemsFor, type NavItem } from "../lib/navigation";
import { MenuIcon, SteamLogo } from "./Icons";
import { Sidebar } from "./Sidebar";

export function AppShell() {
  const { role } = useRole();
  const location = useLocation();
  const navigate = useNavigate();
  const [menuOpen, setMenuOpen] = useState(false);
  const [menuPath, setMenuPath] = useState(location.pathname);
  if (menuPath !== location.pathname) {
    setMenuPath(location.pathname);
    setMenuOpen(false);
  }
  const isCurrent = (item: NavItem) => location.pathname === item.to;
  const current = navItemsFor(role).find(isCurrent);

  useEffect(() => {
    const allowed = navItemsFor(role).some(
      (item) => location.pathname === item.to,
    );
    const known = ["/", "/analysis", "/predict", "/recommendations", "/reports"];
    if (known.includes(location.pathname) && !allowed) {
      navigate("/predict", { replace: true });
    }
  }, [location.pathname, navigate, role]);

  useEffect(() => {
    if (!menuOpen) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setMenuOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [menuOpen]);

  return (
    <div className="flex h-dvh overflow-hidden">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:top-3 focus:left-3 focus:z-50 focus:rounded-lg focus:bg-raised focus:px-3 focus:py-2"
      >
        Skip to content
      </a>

      <aside className="hidden w-[18.75rem] shrink-0 border-r border-line lg:block">
        <Sidebar />
      </aside>

      {menuOpen ? (
        <button
          type="button"
          className="fixed inset-0 z-30 bg-[#04080e]/70 lg:hidden"
          aria-label="Close navigation"
          onClick={() => setMenuOpen(false)}
        />
      ) : null}

      <aside
        className={`fixed inset-y-0 left-0 z-40 w-[min(100%,20rem)] border-r border-line transition-transform duration-200 lg:hidden ${
          menuOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <Sidebar
          labelId="role-switch-label-mobile"
          onNavigate={() => setMenuOpen(false)}
          onClose={() => setMenuOpen(false)}
        />
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center gap-3 border-b border-line bg-rail px-4 py-3 lg:hidden">
          <button
            type="button"
            className="grid size-10 cursor-pointer place-items-center rounded-lg border border-line bg-panel text-ink"
            aria-label="Open navigation"
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen(true)}
          >
            <MenuIcon className="size-5" />
          </button>
          <span className="grid size-8 shrink-0 place-items-center rounded-md border border-line bg-canvas text-accent">
            <SteamLogo className="size-5" />
          </span>
          <div className="min-w-0">
            <p className="truncate font-display text-sm font-bold text-ink">
              {current?.label ?? "Steam Game Launch Advisor"}
            </p>
            <p className="text-xs text-faint capitalize">{role} view</p>
          </div>
        </header>
        <main id="main" className="flex-1 overflow-y-auto">
          <div
            key={`${role}-${location.pathname}`}
            className="page-enter mx-auto w-full max-w-7xl px-4 py-6 sm:px-6 lg:px-8 lg:py-8"
          >
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}
