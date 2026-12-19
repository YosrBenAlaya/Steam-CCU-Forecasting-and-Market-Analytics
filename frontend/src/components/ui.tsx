import { useEffect, type ReactNode } from "react";

export function PageHeader({
  kicker,
  title,
  lede,
}: {
  kicker: string;
  title: string;
  lede: string;
}) {
  useEffect(() => {
    document.title = `${title} · Steam Game Launch Advisor`;
  }, [title]);

  return (
    <header className="mb-7 max-w-3xl border-b border-line pb-5">
      <p className="font-mono text-[0.7rem] font-semibold tracking-[0.16em] text-accent uppercase">
        {kicker}
      </p>
      <h1 className="mt-1.5 font-display text-[1.9rem] leading-[1.12] font-bold tracking-[-0.025em] text-ink sm:text-[2.25rem]">
        {title}
      </h1>
      <p className="mt-2.5 text-[0.94rem] leading-relaxed text-muted">{lede}</p>
    </header>
  );
}

export function StatusLabel({ children }: { children: ReactNode }) {
  return (
    <span className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-brass/35 bg-brass/10 px-2 py-0.5 text-[0.65rem] font-semibold tracking-[0.1em] text-brass uppercase">
      <span className="size-1.5 rounded-full bg-brass" />
      {children}
    </span>
  );
}

export function Panel({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  return <section className={`panel min-w-0 ${className}`}>{children}</section>;
}

export function PanelTitle({
  title,
  detail,
  action,
}: {
  title: string;
  detail?: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-3">
      <div>
        <h2 className="font-display text-[1.02rem] font-bold tracking-[-0.015em] text-ink">
          {title}
        </h2>
        {detail ? (
          <p className="mt-1 max-w-2xl text-sm leading-relaxed text-muted">
            {detail}
          </p>
        ) : null}
      </div>
      {action}
    </div>
  );
}

export function MetricSlot({
  label,
  detail,
}: {
  label: string;
  detail: string;
}) {
  return (
    <article className="panel flex flex-col px-4 py-4 sm:px-5">
      <div className="flex items-start justify-between gap-3">
        <h3 className="text-sm font-medium text-muted">{label}</h3>
        <StatusLabel>Not connected</StatusLabel>
      </div>
      <p className="mt-4 font-display text-[2.2rem] leading-none font-bold text-ink/75">
        —
      </p>
      <p className="mt-3 text-sm leading-relaxed text-faint">{detail}</p>
    </article>
  );
}

export function ChartFrame({
  title,
  description,
  legend,
}: {
  title: string;
  description: string;
  legend?: string[];
}) {
  return (
    <Panel className="p-4 sm:p-5">
      <PanelTitle
        title={title}
        detail={description}
        action={<StatusLabel>Not connected</StatusLabel>}
      />
      <div className="relative mt-5 h-64 overflow-hidden rounded-lg border border-line/80 bg-canvas/55 text-line">
        <svg className="absolute inset-0 h-full w-full" aria-hidden="true">
          {[0.28, 0.5, 0.72].map((position) => (
            <line
              key={position}
              x1="8%"
              x2="94%"
              y1={`${position * 100}%`}
              y2={`${position * 100}%`}
              stroke="currentColor"
              strokeOpacity="0.85"
            />
          ))}
          <line x1="8%" x2="8%" y1="14%" y2="86%" stroke="currentColor" />
          <line x1="8%" x2="94%" y1="86%" y2="86%" stroke="currentColor" />
        </svg>
        <div className="absolute inset-0 grid place-items-center px-6 text-center">
          <p className="rounded-md border border-line bg-rail px-3 py-1.5 text-sm text-muted">
            Series not connected
          </p>
        </div>
      </div>
      {legend ? (
        <ul className="mt-3 flex flex-wrap gap-x-4 gap-y-2 text-xs text-faint">
          {legend.map((item) => (
            <li key={item} className="inline-flex items-center gap-2">
              <span className="h-2 w-4 rounded-sm border border-line bg-transparent" />
              {item}
            </li>
          ))}
        </ul>
      ) : null}
    </Panel>
  );
}

export function DataTable({
  columns,
  message,
}: {
  columns: string[];
  message: string;
}) {
  return (
    <div className="mt-5 overflow-x-auto">
      <table className="w-full min-w-[34rem] border-collapse text-left text-sm">
        <thead>
          <tr className="border-b border-line text-[0.68rem] tracking-[0.12em] text-faint uppercase">
            {columns.map((column) => (
              <th key={column} className="px-3 py-3 font-semibold">
                {column}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          <tr>
            <td className="px-3 py-8 text-muted" colSpan={columns.length}>
              {message}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}

export function InfoBanner({
  title,
  children,
}: {
  title: string;
  children: ReactNode;
}) {
  return (
    <div className="rounded-lg border border-accent/30 border-l-2 border-l-accent bg-accent/8 px-4 py-3.5">
      <p className="text-sm font-semibold text-accent">{title}</p>
      <div className="mt-1 text-sm leading-relaxed text-muted">{children}</div>
    </div>
  );
}

export function Button({
  children,
  variant = "primary",
  type = "button",
  disabled = false,
  onClick,
}: {
  children: ReactNode;
  variant?: "primary" | "secondary" | "quiet";
  type?: "button" | "submit";
  disabled?: boolean;
  onClick?: () => void;
}) {
  const styles = {
    primary:
      "bg-accent-strong text-white hover:bg-[#228cd1] disabled:bg-raised disabled:text-faint",
    secondary:
      "border border-line bg-raised text-ink hover:border-accent/55 hover:bg-[#29303d] disabled:text-faint",
    quiet: "text-muted hover:text-ink disabled:text-faint",
  }[variant];

  return (
    <button
      type={type}
      disabled={disabled}
      onClick={onClick}
      className={`inline-flex h-10 cursor-pointer items-center justify-center rounded-lg px-4 text-sm font-semibold transition disabled:cursor-not-allowed ${styles}`}
    >
      {children}
    </button>
  );
}
