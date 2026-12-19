import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { CharacteristicComparison } from "../components/CharacteristicComparison";
import { LifecycleCcuChart } from "../components/LifecycleCcuChart";
import { MetadataMultiSelect } from "../components/MetadataMultiSelect";
import { SteamHeaderImage } from "../components/SteamHeaderImage";
import {
  Button,
  DataTable,
  PageHeader,
  Panel,
  PanelTitle,
} from "../components/ui";
import { useRole } from "../context/role-context";
import {
  isStoredProfileRecommendation,
  useOptionalWorkspaceResults,
} from "../context/workspace-results-context";
import {
  ApiError,
  fetchMetadataOptions,
  fetchProfileRecommendations,
  type ComparisonPeriod,
  type MetadataOptionsResponse,
  type MonthlyObservation,
  type ProfileGameRecommendationItem,
  type ProfileRecommendationsResponse,
} from "../lib/api";
import { formatMonthLabel } from "../lib/observations";
import {
  COMPARISON_PERIOD_OPTIONS,
  buildComparisonStateFromProfile,
  buildExpectedPostLaunchMonths,
  computeSimilarityBreakdown,
  describeLaunchDateComparison,
  describePriceComparison,
  elapsedCompletedPostLaunchMonths,
  formatComparisonPeriodLabel,
  formatPriceUsd,
  isComparisonPeriodSupported,
  pickSupportedComparisonPeriod,
  type SimilarityFieldContribution,
} from "../lib/recommendations";

const CCU_NUMBER = new Intl.NumberFormat("en", {
  maximumFractionDigits: 2,
});

const PLAIN_NUMBER_PATTERN = /^[+-]?(?:\d+\.?\d*|\.\d+)$/;

const FIELD_CONTRIBUTION_STYLES: Record<
  SimilarityFieldContribution["field"],
  { bar: string; text: string; bg: string }
> = {
  tags: {
    bar: "bg-steam-blue",
    text: "text-steam-blue",
    bg: "bg-steam-blue/10 border-steam-blue/25",
  },
  genres: {
    bar: "bg-steam-orange",
    text: "text-steam-orange",
    bg: "bg-steam-orange/10 border-steam-orange/25",
  },
  categories: {
    bar: "bg-steam-purple",
    text: "text-steam-purple",
    bg: "bg-steam-purple/10 border-steam-purple/25",
  },
};

function StatusPill({
  tone,
  children,
}: {
  tone: "neutral" | "loading" | "connected" | "warning" | "error";
  children: string;
}) {
  const styles = {
    neutral: "border-line bg-raised/70 text-muted",
    loading: "border-steam-blue/35 bg-steam-blue/10 text-steam-blue",
    connected: "border-steam-green/35 bg-steam-green/10 text-steam-green",
    warning: "border-steam-orange/35 bg-steam-orange/10 text-steam-orange",
    error: "border-steam-orange/45 bg-steam-orange/15 text-steam-orange",
  }[tone];

  const dot = {
    neutral: "bg-faint",
    loading: "bg-steam-blue",
    connected: "bg-steam-green",
    warning: "bg-steam-orange",
    error: "bg-steam-orange",
  }[tone];

  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[0.65rem] font-semibold tracking-[0.08em] uppercase ${styles}`}
    >
      <span className={`size-1.5 rounded-full ${dot}`} />
      {children}
    </span>
  );
}

function TokenGroup({
  label,
  items,
  tone = "neutral",
}: {
  label: string;
  items: string[];
  tone?: "accent" | "sea" | "brass" | "neutral";
}) {
  if (items.length === 0) {
    return null;
  }
  const chipStyle = {
    accent: "border-steam-blue/30 bg-steam-blue/10 text-steam-blue",
    sea: "border-steam-green/30 bg-steam-green/10 text-steam-green",
    brass: "border-steam-orange/30 bg-steam-orange/10 text-steam-orange",
    neutral: "border-line bg-raised/60 text-muted",
  }[tone];

  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <span className="min-w-[4.75rem] font-mono text-[0.65rem] font-semibold tracking-[0.08em] text-faint uppercase">
        {label}
      </span>
      {items.map((item) => (
        <span
          key={`${label}-${item}`}
          className={`rounded border px-2 py-0.5 text-xs ${chipStyle}`}
        >
          {item}
        </span>
      ))}
    </div>
  );
}

function SimilarityBreakdown({
  recommendation,
}: {
  recommendation: ProfileGameRecommendationItem;
}) {
  const breakdown = computeSimilarityBreakdown(recommendation);
  const totalPct = Math.max(
    0,
    Math.min(100, recommendation.similarity_score * 100),
  );

  return (
    <div className="rounded-lg border border-line bg-panel/75 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-mono text-[0.65rem] font-semibold tracking-[0.09em] text-faint uppercase">
          Weighted similarity contribution
        </span>
        <span className="font-mono text-[0.68rem] text-muted tabular-nums">
          Total{" "}
          <strong className="text-ink">{totalPct.toFixed(1)}%</strong>
        </span>
      </div>

      <div
        className="mt-2 flex h-2 w-full overflow-hidden rounded-sm bg-canvas"
        role="img"
        aria-label={`Weighted similarity breakdown totaling ${totalPct.toFixed(1)}%`}
      >
        {breakdown.map((item) => {
          const widthPct = Math.max(0, Math.min(100, item.contribution * 100));
          if (widthPct <= 0) {
            return null;
          }
          return (
            <div
              key={item.field}
              style={{ width: `${widthPct}%` }}
              className={`h-full border-r border-canvas last:border-r-0 ${FIELD_CONTRIBUTION_STYLES[item.field].bar}`}
              title={`${item.label} (${Math.round(item.weight * 100)}% weight): +${(item.contribution * 100).toFixed(1)}%`}
            />
          );
        })}
      </div>

      <div className="mt-2.5 grid gap-2 sm:grid-cols-3">
        {breakdown.map((item) => {
          const style = FIELD_CONTRIBUTION_STYLES[item.field];
          return (
            <div
              key={item.field}
              className={`rounded-md border px-2.5 py-1.5 ${style.bg}`}
            >
              <div className="flex items-baseline justify-between gap-1 font-mono text-[0.64rem]">
                <span className={`font-semibold uppercase ${style.text}`}>
                  {item.label} {Math.round(item.weight * 100)}%
                </span>
                <span className="text-ink tabular-nums">
                  +{(item.contribution * 100).toFixed(1)}%
                </span>
              </div>
              <p className="mt-0.5 font-mono text-[0.63rem] text-muted tabular-nums">
                {item.sharedCount}/{item.unionCount} shared (
                {(item.jaccard * 100).toFixed(0)}%)
              </p>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function formatSimilarityPercent(score: number): string {
  return `${(score * 100).toFixed(1)}%`;
}

function latestObservedSummary(rec: ProfileGameRecommendationItem): string {
  const latest = rec.ccu_history.at(-1);
  if (!rec.has_ccu_history || !latest) {
    return "No CCU history";
  }
  const zeroSuffix = latest.avg_players === 0 ? " (genuine 0)" : "";
  return `${rec.ccu_history.length}m · latest ${CCU_NUMBER.format(latest.avg_players)}${zeroSuffix} (${latest.month})`;
}

function maxSelectableLaunchDate(): string {
  const yesterday = new Date();
  yesterday.setDate(yesterday.getDate() - 1);
  const year = String(yesterday.getFullYear());
  const month = String(yesterday.getMonth() + 1).padStart(2, "0");
  const day = String(yesterday.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

export function RecommendationsPage() {
  const { role } = useRole();
  const isClient = role === "client";
  const workspaceResults = useOptionalWorkspaceResults();
  const savedProfileState = useMemo(() => {
    const saved = workspaceResults?.latestRecommendation;
    return isStoredProfileRecommendation(saved)
      ? buildComparisonStateFromProfile(saved.response)
      : null;
  }, [workspaceResults?.latestRecommendation]);

  const [metadataOptions, setMetadataOptions] =
    useState<MetadataOptionsResponse>({
      genres: [],
      categories: [],
      tags: [],
    });
  const [isLoadingOptions, setIsLoadingOptions] = useState(true);
  const [optionsError, setOptionsError] = useState<string | null>(null);

  const [gameName, setGameName] = useState(() => savedProfileState?.gameName ?? "");
  const [launchDate, setLaunchDate] = useState(
    () => savedProfileState?.launchDate ?? "",
  );
  const [priceInput, setPriceInput] = useState(
    () => savedProfileState?.priceInput ?? "14.99",
  );
  const [genres, setGenres] = useState<string[]>(
    () => savedProfileState?.genres ?? [],
  );
  const [categories, setCategories] = useState<string[]>(
    () => savedProfileState?.categories ?? [],
  );
  const [tags, setTags] = useState<string[]>(() => savedProfileState?.tags ?? []);
  const [comparisonPeriod, setComparisonPeriod] = useState<ComparisonPeriod>(
    () => savedProfileState?.comparisonPeriod ?? "12m",
  );
  const [ccuByMonth, setCcuByMonth] = useState<Record<string, string>>(
    () => savedProfileState?.ccuByMonth ?? {},
  );

  const [formError, setFormError] = useState<string | null>(null);
  const [rowErrors, setRowErrors] = useState<Record<string, string>>({});
  const [requestError, setRequestError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState<ProfileRecommendationsResponse | null>(
    () => savedProfileState?.result ?? null,
  );

  const abortControllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchMetadataOptions(controller.signal)
      .then((options) => {
        setMetadataOptions(options);
        setOptionsError(null);
      })
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        setOptionsError(
          "Could not load catalog metadata options. Ensure the backend API is running.",
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setIsLoadingOptions(false);
        }
      });
    return () => {
      controller.abort();
    };
  }, []);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  const elapsedMonths = useMemo(
    () => (launchDate ? elapsedCompletedPostLaunchMonths(launchDate) : null),
    [launchDate],
  );

  const expectedMonths = useMemo(
    () =>
      launchDate
        ? buildExpectedPostLaunchMonths(launchDate, comparisonPeriod)
        : [],
    [launchDate, comparisonPeriod],
  );

  function startNewController(): AbortController {
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;
    return controller;
  }

  function extractErrorMessage(error: unknown): string {
    if (error instanceof ApiError) {
      return error.message;
    }
    if (error instanceof Error) {
      return error.message;
    }
    return "An unexpected error occurred while loading comparison results.";
  }

  function onChangeLaunchDate(nextDate: string) {
    setLaunchDate(nextDate);
    setFormError(null);
    setRowErrors({});
    if (!nextDate) {
      return;
    }
    const nextElapsed = elapsedCompletedPostLaunchMonths(nextDate);
    const nextPeriod = pickSupportedComparisonPeriod(
      comparisonPeriod,
      nextElapsed,
    );
    if (nextPeriod !== comparisonPeriod) {
      setComparisonPeriod(nextPeriod);
    }
  }

  function onChangeCcu(month: string, value: string) {
    setCcuByMonth((current) => ({ ...current, [month]: value }));
    if (rowErrors[month]) {
      setRowErrors((current) => {
        const next = { ...current };
        delete next[month];
        return next;
      });
    }
    if (formError) {
      setFormError(null);
    }
  }

  function validateForm(): {
    error: string | null;
    nextRowErrors: Record<string, string>;
    parsedPrice: number;
    observations: MonthlyObservation[];
  } {
    const nextRowErrors: Record<string, string> = {};

    if (!launchDate.trim()) {
      return {
        error: "Select your game's actual launch date (must be in the past).",
        nextRowErrors,
        parsedPrice: 0,
        observations: [],
      };
    }

    if (elapsedMonths === null || elapsedMonths < 1) {
      return {
        error:
          "Launch date must be in the past with at least 1 completed calendar month of post-launch history before the current month.",
        nextRowErrors,
        parsedPrice: 0,
        observations: [],
      };
    }

    if (!isComparisonPeriodSupported(comparisonPeriod, elapsedMonths)) {
      return {
        error: `Only ${elapsedMonths} completed post-launch month${elapsedMonths === 1 ? " has" : "s have"} elapsed. Select a comparison period supported by your history.`,
        nextRowErrors,
        parsedPrice: 0,
        observations: [],
      };
    }

    const trimmedPrice = priceInput.trim();
    if (!trimmedPrice || !PLAIN_NUMBER_PATTERN.test(trimmedPrice)) {
      return {
        error: "Enter a valid price in USD (use 0 for free-to-play).",
        nextRowErrors,
        parsedPrice: 0,
        observations: [],
      };
    }
    const parsedPrice = Number(trimmedPrice);
    if (!Number.isFinite(parsedPrice) || parsedPrice < 0) {
      return {
        error: "Price must be a valid number greater than or equal to 0.",
        nextRowErrors,
        parsedPrice: 0,
        observations: [],
      };
    }

    if (genres.length === 0) {
      return {
        error: "Select at least one genre using the buttons below.",
        nextRowErrors,
        parsedPrice,
        observations: [],
      };
    }
    if (categories.length === 0) {
      return {
        error: "Select at least one category using the buttons below.",
        nextRowErrors,
        parsedPrice,
        observations: [],
      };
    }
    if (tags.length === 0) {
      return {
        error: "Select at least one tag using the buttons below.",
        nextRowErrors,
        parsedPrice,
        observations: [],
      };
    }

    const observations: MonthlyObservation[] = [];
    for (const row of expectedMonths) {
      const raw = (ccuByMonth[row.month] ?? "").trim();
      if (!raw) {
        nextRowErrors[row.month] = "Required";
        continue;
      }
      if (!PLAIN_NUMBER_PATTERN.test(raw)) {
        nextRowErrors[row.month] = "Enter a plain number";
        continue;
      }
      const value = Number(raw);
      if (!Number.isFinite(value) || value < 0) {
        nextRowErrors[row.month] = "Must be ≥ 0";
        continue;
      }
      observations.push({
        month: row.month,
        avg_players: value,
      });
    }

    if (Object.keys(nextRowErrors).length > 0) {
      return {
        error:
          "Complete all highlighted monthly average CCU observations for the selected period (0 is valid; negative values are not allowed).",
        nextRowErrors,
        parsedPrice,
        observations: [],
      };
    }

    return {
      error: null,
      nextRowErrors,
      parsedPrice,
      observations,
    };
  }

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const { error, nextRowErrors, parsedPrice, observations } = validateForm();
    setRowErrors(nextRowErrors);
    if (error) {
      setFormError(error);
      return;
    }

    setFormError(null);
    setRequestError(null);
    const controller = startNewController();
    setIsLoading(true);

    try {
      const response = await fetchProfileRecommendations(
        {
          game_name: gameName.trim() || null,
          launch_date: launchDate.trim(),
          price: parsedPrice,
          genres,
          categories,
          tags,
          monthly_ccu: observations,
          comparison_period: comparisonPeriod,
        },
        controller.signal,
      );
      if (abortControllerRef.current !== controller) {
        return;
      }
      workspaceResults?.saveProfileRecommendation(response);
      setResult(response);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      if (abortControllerRef.current !== controller) {
        return;
      }
      setResult(null);
      setRequestError(extractErrorMessage(err));
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
        setIsLoading(false);
      }
    }
  }

  const pageStatus = isLoading
    ? { tone: "loading" as const, label: "Matching" }
    : requestError
      ? { tone: "error" as const, label: "Error" }
      : result
        ? {
            tone: "connected" as const,
            label:
              result.recommendations.length === 5
                ? "Top 5 ready"
                : `${result.recommendations.length} match${result.recommendations.length === 1 ? "" : "es"} ready`,
          }
        : { tone: "neutral" as const, label: "Ready" };

  const clientZeroMonths = result
    ? result.input_profile.monthly_ccu.filter((pt) => pt.avg_players === 0).length
    : 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-line pb-5">
        <div className="min-w-0 flex-1 [&>header]:mb-0">
          <PageHeader
            kicker={isClient ? "Client" : "Administrator"}
            title="Similar Game Comparison"
            lede="Describe your launched game, select its catalog metadata, and enter its actual monthly average CCU to compare lifecycle performance against the 5 most similar Steam titles."
          />
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-2 rounded-lg border border-line bg-panel px-3 py-2">
          <span className="font-mono text-[0.66rem] text-faint">
            <span className="text-steam-blue">Tags 50%</span> ·{" "}
            <span className="text-steam-orange">Genres 30%</span> ·{" "}
            <span className="text-steam-purple">Categories 20%</span>
          </span>
          <StatusPill tone={pageStatus.tone}>{pageStatus.label}</StatusPill>
        </div>
      </div>

      {/* Input / Selection Area */}
      <Panel className="border-t-2 border-t-line p-5 sm:p-6">
        <form onSubmit={onSubmit} noValidate aria-busy={isLoading} className="space-y-6">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="font-mono text-[0.65rem] font-semibold tracking-[0.12em] text-faint uppercase">
                Profile Builder
              </p>
              <h2 className="mt-0.5 font-display text-base font-bold text-ink">
                1. Game details
              </h2>
              <p className="mt-1 max-w-2xl text-xs leading-relaxed text-muted">
                Your game does not need to exist in our Steam dataset. Provide
                its actual past launch date and USD price.
              </p>
            </div>
            <StatusPill tone={pageStatus.tone}>{pageStatus.label}</StatusPill>
          </div>

          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <label className="space-y-1.5 lg:col-span-2">
              <span className="text-xs font-semibold text-ink">
                Game name{" "}
                <span className="font-normal text-faint">
                  (optional, display only)
                </span>
              </span>
              <input
                type="text"
                value={gameName}
                disabled={isLoading}
                onChange={(event) => setGameName(event.target.value)}
                placeholder="e.g., Starlight Frontier"
                className="h-10 w-full rounded-md border border-line bg-canvas/75 px-3 text-sm text-ink placeholder:text-faint outline-none focus:border-steam-blue/65 disabled:opacity-60"
              />
            </label>

            <label className="space-y-1.5">
              <span className="text-xs font-semibold text-ink">
                Actual launch date
              </span>
              <input
                type="date"
                max={maxSelectableLaunchDate()}
                value={launchDate}
                disabled={isLoading}
                onChange={(event) => onChangeLaunchDate(event.target.value)}
                className="h-10 w-full rounded-md border border-line bg-canvas/75 px-3 font-mono text-sm text-ink outline-none focus:border-steam-blue/65 disabled:opacity-60"
              />
            </label>

            <label className="space-y-1.5">
              <span className="text-xs font-semibold text-ink">
                Price (USD)
              </span>
              <input
                type="number"
                min="0"
                step="0.01"
                value={priceInput}
                disabled={isLoading}
                onChange={(event) => {
                  setPriceInput(event.target.value);
                  if (formError) setFormError(null);
                }}
                placeholder="0.00 for free"
                className="h-10 w-full rounded-md border border-line bg-canvas/75 px-3 font-mono text-sm text-ink placeholder:text-faint outline-none focus:border-steam-blue/65 disabled:opacity-60 tabular-nums"
              />
            </label>
          </div>

          <div className="space-y-4 border-t border-line/80 pt-5">
            <div>
              <h2 className="font-display text-base font-bold text-ink">
                2. Select genres, categories, and tags
              </h2>
              <p className="mt-1 max-w-2xl text-xs leading-relaxed text-muted">
                Choose directly from our Steam catalog options below. At least
                one selection is required in each group.
              </p>
            </div>

            {optionsError ? (
              <div
                className="rounded-lg border border-steam-orange/35 bg-steam-orange/10 px-4 py-3 text-sm text-steam-orange"
                role="alert"
              >
                {optionsError}
              </div>
            ) : null}

            <div className="space-y-3.5">
              <MetadataMultiSelect
                id="filter-genres"
                label="Genres (30% weight)"
                helperText="Broad game genres from the Steam catalog."
                searchPlaceholder="Filter genres..."
                options={metadataOptions.genres}
                selected={genres}
                disabled={isLoading}
                isLoadingOptions={isLoadingOptions}
                tone="accent"
                initialVisibleCount={40}
                onChange={(next) => {
                  setGenres(next);
                  if (formError) setFormError(null);
                }}
              />

              <MetadataMultiSelect
                id="filter-categories"
                label="Categories (20% weight)"
                helperText="Steam features and modes (e.g., Single-player, Co-op)."
                searchPlaceholder="Filter categories..."
                options={metadataOptions.categories}
                selected={categories}
                disabled={isLoading}
                isLoadingOptions={isLoadingOptions}
                tone="sea"
                initialVisibleCount={40}
                onChange={(next) => {
                  setCategories(next);
                  if (formError) setFormError(null);
                }}
              />

              <MetadataMultiSelect
                id="filter-tags"
                label="Tags (50% weight)"
                helperText="Descriptive community tags. Use the filter box to quickly find specific tags."
                searchPlaceholder="Filter 450+ tags (e.g., Roguelike, Sci-Fi, Turn-Based)..."
                options={metadataOptions.tags}
                selected={tags}
                disabled={isLoading}
                isLoadingOptions={isLoadingOptions}
                tone="brass"
                initialVisibleCount={36}
                onChange={(next) => {
                  setTags(next);
                  if (formError) setFormError(null);
                }}
              />
            </div>
          </div>

          <div className="space-y-4 border-t border-line/80 pt-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 className="font-display text-base font-bold text-ink">
                  3. Comparison period &amp; your monthly average CCU
                </h2>
                <p className="mt-1 max-w-2xl text-xs leading-relaxed text-muted">
                  Pick a lifecycle window supported by the time elapsed since
                  launch. Monthly CCU rows are generated automatically starting
                  from your launch month (
                  <span className="font-mono text-ink">M+0</span>).
                </p>
              </div>
              {launchDate && elapsedMonths !== null ? (
                <StatusPill tone={elapsedMonths >= 1 ? "connected" : "warning"}>
                  {elapsedMonths >= 1
                    ? `${elapsedMonths} completed month${elapsedMonths === 1 ? "" : "s"}`
                    : "Too recent"}
                </StatusPill>
              ) : null}
            </div>

            <div
              role="radiogroup"
              aria-label="Comparison period"
              className="flex flex-wrap gap-2"
            >
              {COMPARISON_PERIOD_OPTIONS.map((option) => {
                const supported =
                  !launchDate ||
                  isComparisonPeriodSupported(option.value, elapsedMonths);
                const selected = option.value === comparisonPeriod;
                const tooltip =
                  launchDate && !supported && option.requiredMonths !== null
                    ? `Requires ${option.requiredMonths} completed post-launch months (${elapsedMonths ?? 0} elapsed).`
                    : undefined;
                return (
                  <button
                    key={option.value}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    title={tooltip}
                    disabled={isLoading || (Boolean(launchDate) && !supported)}
                    onClick={() => {
                      setComparisonPeriod(option.value);
                      setFormError(null);
                      setRowErrors({});
                    }}
                    className={`cursor-pointer rounded-md border px-3 py-2 text-xs font-semibold transition disabled:cursor-not-allowed disabled:opacity-40 ${
                      selected
                        ? "border-steam-blue bg-steam-blue/15 text-steam-blue"
                        : "border-line bg-canvas/60 text-muted hover:bg-raised hover:text-ink"
                    }`}
                  >
                    {option.label}
                  </button>
                );
              })}
            </div>

            {!launchDate ? (
              <p className="rounded-lg border border-dashed border-line bg-canvas/45 px-4 py-6 text-xs text-muted">
                Enter your actual launch date above to generate the required
                monthly average CCU input rows automatically.
              </p>
            ) : elapsedMonths === null || elapsedMonths < 1 ? (
              <div
                className="rounded-lg border border-steam-orange/35 bg-steam-orange/10 px-4 py-3.5 text-sm text-ink"
                role="status"
              >
                <p className="font-semibold text-steam-orange">
                  No completed post-launch months yet
                </p>
                <p className="mt-1 text-xs text-muted">
                  A fair lifecycle comparison requires actual completed calendar
                  months of average CCU after launch. Choose a launch date
                  earlier than the current calendar month.
                </p>
              </div>
            ) : (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
                  <span>
                    Enter actual monthly average CCU for{" "}
                    <strong className="font-mono text-ink tabular-nums">
                      {expectedMonths.length} month
                      {expectedMonths.length === 1 ? "" : "s"}
                    </strong>{" "}
                    ({expectedMonths[0]?.month} to{" "}
                    {expectedMonths.at(-1)?.month}).{" "}
                    <span className="font-mono text-ink">0</span> is valid; do
                    not enter negative or estimated future values.
                  </span>
                  {elapsedMonths < 6 ? (
                    <span className="text-steam-orange">
                      Fixed periods (6–36 months) unlock as your game collects
                      more completed months.
                    </span>
                  ) : null}
                </div>

                <div className="max-h-96 overflow-y-auto rounded-lg border border-line bg-canvas/55 p-3">
                  <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                    {expectedMonths.map((item) => {
                      const errMsg = rowErrors[item.month];
                      return (
                        <label
                          key={item.month}
                          className={`flex items-center justify-between gap-3 rounded-md border px-3 py-2 ${
                            errMsg
                              ? "border-steam-orange/65 bg-steam-orange/[0.06]"
                              : "border-line bg-panel/80"
                          }`}
                        >
                          <div className="min-w-0">
                            <span className="block font-mono text-[0.66rem] font-semibold text-steam-blue tabular-nums">
                              {`M+${item.offset}`}
                            </span>
                            <span className="block truncate text-xs text-ink">
                              {formatMonthLabel(item.month)}
                            </span>
                            {errMsg ? (
                              <span className="block text-[0.66rem] text-steam-orange">
                                {errMsg}
                              </span>
                            ) : null}
                          </div>
                          <input
                            type="number"
                            min="0"
                            step="any"
                            value={ccuByMonth[item.month] ?? ""}
                            disabled={isLoading}
                            onChange={(event) =>
                              onChangeCcu(item.month, event.target.value)
                            }
                            aria-label={`Average CCU for ${item.month} (M+${item.offset})`}
                            placeholder="e.g. 120"
                            className="h-9 w-28 shrink-0 rounded border border-line bg-canvas/85 px-2.5 text-right font-mono text-xs text-ink placeholder:text-faint outline-none focus:border-steam-blue/65 disabled:opacity-60 tabular-nums"
                          />
                        </label>
                      );
                    })}
                  </div>
                </div>
              </>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line/80 pt-4">
            <p className="text-xs text-faint">
              Matches are selected only from Steam titles with usable historical
              post-launch CCU data, which may affect similarity scores.
            </p>
            <Button type="submit" disabled={isLoading}>
              {isLoading ? "Comparing top 5..." : "Compare with 5 similar games"}
            </Button>
          </div>

          {formError ? (
            <p className="text-sm text-steam-orange" role="alert">
              {formError}
            </p>
          ) : null}

          {requestError ? (
            <div
              className="rounded-lg border border-steam-orange/35 bg-steam-orange/10 px-4 py-3 text-sm"
              role="alert"
            >
              <p className="font-semibold text-steam-orange">
                Unable to load comparison
              </p>
              <p className="mt-1 leading-relaxed text-ink">{requestError}</p>
            </div>
          ) : null}
        </form>
      </Panel>

      {/* Comparison Results Area */}
      {result ? (
        <div className="space-y-6">
          <div className="flex items-center gap-3 pt-1">
            <span className="h-px flex-1 bg-line" aria-hidden="true" />
            <span className="font-mono text-[0.68rem] font-semibold tracking-[0.14em] text-muted uppercase">
              Comparison results
            </span>
            <span className="h-px flex-1 bg-line" aria-hidden="true" />
          </div>

          {/* Selected Game Profile Banner */}
          <Panel className="border-t-2 border-t-steam-blue p-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="font-mono text-[0.65rem] font-semibold tracking-[0.14em] text-steam-blue uppercase">
                  Your game profile
                </p>
                <h2 className="mt-1 font-display text-2xl font-bold tracking-tight text-ink">
                  {result.input_profile.game_name ?? "Untitled game"}
                </h2>
              </div>
              <StatusPill tone="connected">
                {`${result.recommendations.length} similar game${
                  result.recommendations.length === 1 ? "" : "s"
                }`}
              </StatusPill>
            </div>

            <dl className="mt-4 grid gap-3 sm:grid-cols-3">
              <div className="rounded-lg border border-line bg-canvas/55 px-3.5 py-3">
                <dt className="font-mono text-[0.65rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Launch date
                </dt>
                <dd className="mt-1 font-mono text-sm font-semibold text-ink tabular-nums">
                  {result.input_profile.launch_date}
                </dd>
              </div>
              <div className="rounded-lg border border-line bg-canvas/55 px-3.5 py-3">
                <dt className="font-mono text-[0.65rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Price
                </dt>
                <dd className="mt-1 font-mono text-sm font-semibold text-ink tabular-nums">
                  {formatPriceUsd(result.input_profile.price)}
                </dd>
              </div>
              <div className="rounded-lg border border-line bg-canvas/55 px-3.5 py-3">
                <dt className="font-mono text-[0.65rem] font-semibold tracking-[0.1em] text-faint uppercase">
                  Comparison period
                </dt>
                <dd className="mt-1 text-sm font-semibold text-ink">
                  {formatComparisonPeriodLabel(result.comparison_period)}{" "}
                  <span className="font-mono text-xs font-normal text-muted tabular-nums">
                    ({result.input_profile.monthly_ccu.length}m entered
                    {clientZeroMonths > 0
                      ? ` · ${clientZeroMonths} genuine 0`
                      : ""}
                    )
                  </span>
                </dd>
              </div>
            </dl>

            <div className="mt-4 space-y-2 border-t border-line/70 pt-4">
              <TokenGroup
                label="Genres"
                items={result.input_profile.genres}
                tone="accent"
              />
              <TokenGroup
                label="Categories"
                items={result.input_profile.categories}
                tone="sea"
              />
              <TokenGroup
                label="Tags"
                items={result.input_profile.tags}
                tone="brass"
              />
            </div>

            {result.warnings.length > 0 ? (
              <div
                className="mt-4 rounded-lg border border-steam-orange/35 bg-steam-orange/10 px-4 py-3 text-sm"
                role="status"
                aria-live="polite"
              >
                <p className="font-semibold text-steam-orange">
                  Data and matching notes
                </p>
                <ul className="mt-1.5 list-disc space-y-1 pl-5 text-xs text-ink">
                  {result.warnings.map((warning) => (
                    <li key={warning}>{warning}</li>
                  ))}
                </ul>
              </div>
            ) : null}
          </Panel>

          {/* Lifecycle CCU Comparison Chart */}
          <Panel className="p-5">
            <PanelTitle
              title="Lifecycle CCU comparison"
              detail="Aligned by months since each game's launch month (M+0) so your game is compared against similar titles at the exact same lifecycle stage. Missing months remain gaps rather than zeroes."
              action={
                <StatusPill tone="neutral">
                  {`${result.lifecycle_ccu_comparison.month_offsets.length} months`}
                </StatusPill>
              }
            />
            <LifecycleCcuChart
              key={`lifecycle-${result.comparison_period}-${result.recommendations
                .map((r) => r.app_id)
                .join("-")}`}
              comparison={result.lifecycle_ccu_comparison}
            />
          </Panel>

          {/* Top 5 Similar Games */}
          <Panel className="p-5">
            <PanelTitle
              title="Top 5 Similar Games"
              detail="Ranked strictly by weighted Jaccard similarity across tags (50%), genres (30%), and categories (20%) — never by popularity. Selected only from games with usable historical post-launch CCU data, which may affect similarity scores."
              action={
                <StatusPill tone="connected">
                  {`Top ${result.recommendations.length}`}
                </StatusPill>
              }
            />

            {result.recommendations.length === 0 ? (
              <p className="mt-5 rounded-lg border border-dashed border-line bg-canvas/45 px-4 py-8 text-sm text-muted">
                No games with usable historical post-launch CCU data shared any
                of your selected genres, categories, or tags. Games without
                post-launch CCU history are excluded rather than used to fill
                the list. Try adjusting your selections.
              </p>
            ) : (
              <>
                {result.recommendations.length < 5 ? (
                  <p
                    className="mt-4 rounded-lg border border-steam-orange/35 bg-steam-orange/10 px-4 py-3 text-sm text-ink"
                    role="status"
                  >
                    Only{" "}
                    <strong>{result.recommendations.length}</strong> similar
                    game{result.recommendations.length === 1 ? "" : "s"} with
                    usable historical post-launch CCU data matched your profile.
                    Remaining slots are left empty rather than filled with games
                    that have no CCU history.
                  </p>
                ) : null}

                <ul className="mt-4 grid gap-4">
                  {result.recommendations.map((rec, index) => (
                    <li
                      key={rec.app_id}
                      className="rounded-lg border border-line bg-canvas/55 p-4 sm:p-5"
                    >
                      <div className="grid gap-4 lg:grid-cols-[260px_1fr] lg:items-start">
                        <SteamHeaderImage
                          appId={rec.app_id}
                          name={rec.name}
                          rank={index + 1}
                          showAppId={!isClient}
                        />

                        <div className="min-w-0 space-y-3">
                          <div className="flex flex-wrap items-start justify-between gap-2.5">
                            <div className="min-w-0">
                              <h3 className="font-display text-lg leading-snug font-bold tracking-tight text-ink">
                                #{index + 1} · {rec.name}
                              </h3>
                              {!isClient ? (
                                <p className="mt-0.5 font-mono text-[0.7rem] text-faint tabular-nums">
                                  Steam AppID {rec.app_id}
                                </p>
                              ) : null}
                            </div>
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="rounded border border-steam-blue/40 bg-steam-blue/15 px-2.5 py-1 font-mono text-xs font-bold text-steam-blue tabular-nums">
                                {formatSimilarityPercent(rec.similarity_score)}{" "}
                                match
                              </span>
                              <StatusPill
                                tone={
                                  rec.has_ccu_history ? "connected" : "neutral"
                                }
                              >
                                {latestObservedSummary(rec)}
                              </StatusPill>
                            </div>
                          </div>

                          <SimilarityBreakdown recommendation={rec} />

                          <dl className="grid gap-2.5 rounded-lg border border-line bg-panel/70 p-3 text-xs sm:grid-cols-2">
                            <div>
                              <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                                Price comparison
                              </dt>
                              <dd className="mt-1 text-ink">
                                <span className="font-mono font-semibold tabular-nums">
                                  {formatPriceUsd(rec.price)}
                                </span>
                                <span className="text-muted">
                                  {" "}
                                  ·{" "}
                                  {describePriceComparison(rec.price_comparison)}
                                </span>
                              </dd>
                            </div>
                            <div>
                              <dt className="font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
                                Launch-date comparison
                              </dt>
                              <dd className="mt-1 text-ink">
                                <span className="font-mono font-semibold tabular-nums">
                                  {rec.release_date ?? "Unknown"}
                                </span>
                                <span className="text-muted">
                                  {" "}
                                  ·{" "}
                                  {describeLaunchDateComparison(
                                    rec.launch_date_comparison,
                                  )}
                                </span>
                              </dd>
                            </div>
                          </dl>
                        </div>
                      </div>

                      <div className="mt-4 border-t border-line/70 pt-3.5">
                        <CharacteristicComparison recommendation={rec} />
                      </div>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </Panel>
        </div>
      ) : (
        <Panel className="p-5">
          <PanelTitle
            title="Lifecycle comparison &amp; top 5 matches"
            detail="Complete the form above to compare your game's post-launch CCU against the 5 closest Steam titles with historical post-launch CCU data (aligned by months since launch). This filter may affect similarity scores."
            action={<StatusPill tone="neutral">Awaiting profile</StatusPill>}
          />
          <DataTable
            columns={[
              "Game",
              "Similarity",
              "Price & launch comparison",
              "Historical CCU",
            ]}
            message="Describe your game and enter its monthly average CCU above to load your comparison."
          />
        </Panel>
      )}
    </div>
  );
}
