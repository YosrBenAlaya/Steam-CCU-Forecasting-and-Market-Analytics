import type { SVGProps } from "react";

type IconProps = SVGProps<SVGSVGElement>;

function stroke(props: IconProps) {
  return {
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.6,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true as const,
    ...props,
  };
}

export function SteamLogo(props: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="currentColor"
      aria-hidden="true"
      {...props}
    >
      <path d="M11.979 0C5.678 0 .511 4.86.022 11.037l6.432 2.658a3.387 3.387 0 0 1 1.912-.59c.064 0 .127.002.189.006l2.861-4.142v-.058a4.528 4.528 0 1 1 4.524 4.527h-.105l-4.076 2.911c0 .052.004.105.004.159a3.392 3.392 0 0 1-3.39 3.393 3.397 3.397 0 0 1-3.322-2.71L.436 15.27A11.98 11.98 0 0 0 11.979 24c6.627 0 12-5.373 12-12s-5.373-12-12-12zM7.54 18.21l-1.473-.61a2.54 2.54 0 0 0 4.87-.96 2.545 2.545 0 0 0-2.543-2.545c-.312 0-.612.057-.888.16l1.523.63a1.873 1.873 0 0 1-1.44 3.465l-.05-.14zm8.412-6.935a3.016 3.016 0 1 0 0-6.032 3.016 3.016 0 0 0 0 6.032zm0-.755a2.262 2.262 0 1 1 0-4.524 2.262 2.262 0 0 1 0 4.524z" />
    </svg>
  );
}

export function OverviewIcon(props: IconProps) {
  return (
    <svg {...stroke(props)}>
      <rect x="3.5" y="3.5" width="7" height="7" rx="1.5" />
      <rect x="13.5" y="3.5" width="7" height="7" rx="1.5" />
      <rect x="3.5" y="13.5" width="7" height="7" rx="1.5" />
      <rect x="13.5" y="13.5" width="7" height="7" rx="1.5" />
    </svg>
  );
}

export function AnalysisIcon(props: IconProps) {
  return (
    <svg {...stroke(props)}>
      <path d="M4 19.5h16" />
      <path d="M7 16.5v-4" />
      <path d="M12 16.5V8" />
      <path d="M17 16.5v-6.5" />
    </svg>
  );
}

export function PredictIcon(props: IconProps) {
  return (
    <svg {...stroke(props)}>
      <path d="M4 16c2.2-1 3.4-5.2 6.2-5.2 1.8 0 2.5 2.4 4.6 2.2 1.6-.2 2.6-1.8 5.2-2.6" />
      <path d="M16.2 6.2 19.8 7.4 18.2 10.6" />
    </svg>
  );
}

export function RecommendIcon(props: IconProps) {
  return (
    <svg {...stroke(props)}>
      <circle cx="8" cy="9" r="2.2" />
      <circle cx="16" cy="9" r="2.2" />
      <path d="M4.8 17.5c.6-2 2.2-3 3.2-3s2.6 1 3.2 3" />
      <path d="M12.8 17.5c.6-2 2.2-3 3.2-3s2.6 1 3.2 3" />
    </svg>
  );
}

export function ReportsIcon(props: IconProps) {
  return (
    <svg {...stroke(props)}>
      <path d="M7 3.8h7.2L19 8.6V20.2H7z" />
      <path d="M14 3.8V8.8h5" />
      <path d="M9.5 13h5" />
      <path d="M9.5 16.2h5" />
    </svg>
  );
}

export function MenuIcon(props: IconProps) {
  return (
    <svg {...stroke(props)}>
      <path d="M4 7h16" />
      <path d="M4 12h16" />
      <path d="M4 17h16" />
    </svg>
  );
}

export function CloseIcon(props: IconProps) {
  return (
    <svg {...stroke(props)}>
      <path d="M6 6l12 12" />
      <path d="M18 6 6 18" />
    </svg>
  );
}

export function OperatorIcon(props: IconProps) {
  return (
    <svg {...stroke(props)}>
      <circle cx="12" cy="9" r="3" />
      <path d="M5.5 18.5c1.1-2.6 3.2-3.8 6.5-3.8s5.4 1.2 6.5 3.8" />
    </svg>
  );
}
