import { NavLink } from "react-router-dom";
import { useRole, type WorkspaceRole } from "../context/role-context";
import { navItemsFor } from "../lib/navigation";
import { CloseIcon, SteamLogo } from "./Icons";

const ROLES: { id: WorkspaceRole; label: string }[] = [
  { id: "administrator", label: "Administrator" },
  { id: "client", label: "Client" },
];

const NAV_ACCENT_STYLES: Record<string, { bar: string; icon: string }> = {
  "/": { bar: "bg-steam-blue", icon: "text-steam-blue" },
  "/analysis": { bar: "bg-steam-cyan", icon: "text-steam-cyan" },
  "/predict": { bar: "bg-steam-green", icon: "text-steam-green" },
  "/recommendations": { bar: "bg-steam-orange", icon: "text-steam-orange" },
  "/reports": { bar: "bg-steam-purple", icon: "text-steam-purple" },
};

export function LogoMark() {
  return (
    <span className="grid size-10 shrink-0 place-items-center rounded-lg border border-line bg-canvas text-accent shadow-sm">
      <SteamLogo className="size-6" />
    </span>
  );
}

export function Sidebar({
  onNavigate,
  onClose,
  labelId = "role-switch-label",
}: {
  onNavigate?: () => void;
  onClose?: () => void;
  labelId?: string;
}) {
  const { role, setRole } = useRole();
  const items = navItemsFor(role);

  return (
    <div className="flex h-full flex-col bg-rail">
      <div className="flex items-start justify-between gap-3 border-b border-line px-5 py-5">
        <NavLink
          to={role === "client" ? "/predict" : "/"}
          onClick={onNavigate}
          className="flex min-w-0 items-center gap-3 rounded-lg"
        >
          <LogoMark />
          <span className="min-w-0">
            <span className="block font-display text-[0.98rem] leading-tight font-bold tracking-[-0.02em] text-ink">
              Steam Game Launch Advisor
            </span>
            <span className="mt-1 block font-mono text-[0.65rem] tracking-[0.1em] text-faint uppercase">
              CCU &amp; Market Analytics
            </span>
          </span>
        </NavLink>
        {onClose ? (
          <button
            type="button"
            onClick={onClose}
            className="grid size-9 shrink-0 cursor-pointer place-items-center rounded-lg border border-line bg-panel text-muted hover:text-ink lg:hidden"
            aria-label="Close navigation"
          >
            <CloseIcon className="size-4" />
          </button>
        ) : null}
      </div>

      <nav className="px-3 pt-5" aria-label="Sections">
        <p className="px-3 pb-2 font-mono text-[0.65rem] font-semibold tracking-[0.16em] text-faint uppercase">
          {role === "administrator" ? "Workspace" : "Client tools"}
        </p>
        <ul className="space-y-1">
          {items.map((item) => {
            const Icon = item.icon;
            const accent = NAV_ACCENT_STYLES[item.to] ?? {
              bar: "bg-accent",
              icon: "text-accent",
            };
            return (
              <li key={item.to}>
                <NavLink
                  to={item.to}
                  end={item.end}
                  onClick={onNavigate}
                  className={({ isActive }) =>
                    `group relative flex items-center gap-3 rounded-lg border px-3 py-2.5 text-sm font-medium transition ${
                      isActive
                        ? "border-line bg-raised text-ink shadow-sm"
                        : "border-transparent text-muted hover:border-line/60 hover:bg-panel hover:text-ink"
                    }`
                  }
                >
                  {({ isActive }) => (
                    <>
                      {isActive ? (
                        <span
                          className={`absolute top-1.5 bottom-1.5 left-0 w-[3px] rounded-r-sm ${accent.bar}`}
                        />
                      ) : null}
                      <Icon
                        className={`size-[1.15rem] shrink-0 transition ${
                          isActive
                            ? accent.icon
                            : "text-faint group-hover:text-muted"
                        }`}
                      />
                      <span className="leading-tight font-semibold">
                        {item.label}
                      </span>
                    </>
                  )}
                </NavLink>
              </li>
            );
          })}
        </ul>
      </nav>

      <div className="mt-auto border-t border-line px-4 py-4">
        <p
          id={labelId}
          className="px-1 font-mono text-[0.65rem] font-semibold tracking-[0.16em] text-faint uppercase"
        >
          View as
        </p>
        <div
          role="radiogroup"
          aria-labelledby={labelId}
          className="mt-2 grid grid-cols-2 gap-1 rounded-lg border border-line bg-canvas p-1"
        >
          {ROLES.map((option) => {
            const selected = role === option.id;
            return (
              <button
                key={option.id}
                type="button"
                role="radio"
                aria-checked={selected}
                onClick={() => setRole(option.id)}
                className={`cursor-pointer rounded-md px-2 py-1.5 text-xs font-semibold transition ${
                  selected
                    ? "bg-raised text-ink shadow-sm"
                    : "text-faint hover:text-muted"
                }`}
              >
                {option.label}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
