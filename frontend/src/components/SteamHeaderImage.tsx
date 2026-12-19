import { useState } from "react";
import { buildSteamHeaderImageUrls } from "../lib/recommendations";

type SteamHeaderImageProps = {
  appId: number;
  name: string;
  rank: number;
  showAppId?: boolean;
};

function SteamHeaderImageInner({
  appId,
  name,
  rank,
  showAppId = false,
}: SteamHeaderImageProps) {
  const candidates = buildSteamHeaderImageUrls(appId);
  const [candidateIndex, setCandidateIndex] = useState(0);

  const activeSrc = candidates[candidateIndex] ?? null;

  return (
    <div className="relative aspect-[460/215] w-full overflow-hidden rounded-lg border border-line bg-canvas">
      {activeSrc ? (
        <img
          src={activeSrc}
          alt={`${name} Steam header artwork`}
          loading="lazy"
          decoding="async"
          referrerPolicy="no-referrer"
          onError={() => setCandidateIndex((idx) => idx + 1)}
          className="h-full w-full object-cover"
        />
      ) : (
        <div
          className="flex h-full w-full flex-col items-center justify-center gap-1.5 bg-raised/70 px-3 text-center"
          role="img"
          aria-label={`Steam header image unavailable for ${name}`}
        >
          <svg
            width="24"
            height="24"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinecap="round"
            strokeLinejoin="round"
            className="text-faint"
            aria-hidden="true"
          >
            <rect x="3" y="5" width="18" height="14" rx="2" />
            <circle cx="8.5" cy="10.5" r="1.5" />
            <path d="M21 15l-4.5-4.5a1 1 0 0 0-1.4 0L9 16.6" />
          </svg>
          <span className="font-mono text-[0.65rem] font-medium tracking-[0.06em] text-muted uppercase">
            Image unavailable
          </span>
          {showAppId && appId > 0 ? (
            <span className="font-mono text-[0.62rem] text-faint tabular-nums">
              AppID {appId}
            </span>
          ) : null}
        </div>
      )}

      <span className="pointer-events-none absolute top-2 left-2 rounded border border-white/15 bg-canvas/85 px-1.5 py-0.5 font-mono text-[0.68rem] font-bold text-ink backdrop-blur-sm tabular-nums">
        #{rank}
      </span>
    </div>
  );
}

export function SteamHeaderImage(props: SteamHeaderImageProps) {
  return <SteamHeaderImageInner key={props.appId} {...props} />;
}
