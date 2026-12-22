import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { useOptionalWorkspaceResults } from "../context/workspace-results-context";
import {
  API,
  ApiError,
  checkApiHealth,
  predictNextMonth,
  type ApiErrorKind,
  type PredictionRequestBody,
  type PredictionResponse,
} from "../lib/api";
import {
  appendObservationDraft,
  createInitialDrafts,
  formatMonthLabel,
  isDraftIncomplete,
  removeObservationDraft,
  requiredRecentWindow,
  updateObservationDraft,
  validatePredictionForm,
  type ObservationDraft,
} from "../lib/observations";
import { Button, Panel } from "./ui";

type RequestErrorState = {
  kind: ApiErrorKind;
  status: number | null;
  message: string;
};

const CCU_FORMATTER = new Intl.NumberFormat("en", {
  maximumFractionDigits: 2,
});

function formatPredictedCcu(value: number): string {
  return CCU_FORMATTER.format(value);
}

function errorHeading(error: RequestErrorState): string {
  if (error.status === 422 || error.kind === "validation") {
    return "Validation error (422)";
  }
  if (error.status === 503 || error.kind === "unavailable") {
    return "Forecasting model unavailable (503)";
  }
  if (error.kind === "network") {
    return "Prediction service unavailable";
  }
  if (error.status !== null) {
    return `Request failed (HTTP ${error.status})`;
  }
  return "Prediction request failed";
}

function ResultBadge({
  tone,
  children,
}: {
  tone: "neutral" | "loading" | "success" | "error";
  children: string;
}) {
  const styles = {
    neutral: "border-line bg-raised/70 text-muted",
    loading: "border-steam-blue/35 bg-steam-blue/10 text-steam-blue",
    success: "border-steam-green/35 bg-steam-green/10 text-steam-green",
    error: "border-steam-orange/35 bg-steam-orange/10 text-steam-orange",
  }[tone];

  const dot = {
    neutral: "bg-faint",
    loading: "bg-steam-blue",
    success: "bg-steam-green",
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

function ForecastHistoryPreview({
  observations,
  predictionMonth,
  predictedAvgCcu,
}: {
  observations: ReadonlyArray<{ month: string; avg_players: number }>;
  predictionMonth: string;
  predictedAvgCcu: number;
}) {
  const recent = observations.slice(-12);
  const maxVal = Math.max(
    ...recent.map((item) => item.avg_players),
    predictedAvgCcu,
    1,
  );

  return (
    <div className="mt-4 rounded-lg border border-line bg-canvas/55 p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 font-mono text-[0.64rem] text-faint">
        <span>Input history vs predicted month</span>
        <span className="inline-flex items-center gap-2">
          <span className="inline-flex items-center gap-1">
            <span className="size-1.5 rounded-xs bg-steam-blue" />
            Observed
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="size-1.5 rounded-xs bg-steam-green" />
            Forecast
          </span>
        </span>
      </div>
      <div className="flex h-20 items-end gap-1.5">
        {recent.map((item) => {
          const pct =
            item.avg_players === 0
              ? 3
              : Math.max((item.avg_players / maxVal) * 100, 6);
          return (
            <div
              key={item.month}
              className="flex h-full min-w-0 flex-1 flex-col items-center justify-end gap-1"
              title={`${formatMonthLabel(item.month)} (${item.month}): ${CCU_FORMATTER.format(item.avg_players)} CCU`}
            >
              <div
                className={`w-full rounded-t-xs ${
                  item.avg_players === 0
                    ? "bg-steam-orange/70"
                    : "bg-steam-blue/85"
                }`}
                style={{ height: `${pct}%` }}
              />
              <span className="font-mono text-[0.58rem] text-faint tabular-nums">
                {item.month.slice(5)}
              </span>
            </div>
          );
        })}
        <div
          className="h-full w-px shrink-0 border-l border-dashed border-line"
          aria-hidden="true"
        />
        <div
          className="flex h-full min-w-0 flex-1 flex-col items-center justify-end gap-1"
          title={`Forecast ${formatMonthLabel(predictionMonth)} (${predictionMonth}): ${CCU_FORMATTER.format(predictedAvgCcu)} CCU`}
        >
          <div
            className="w-full rounded-t-xs bg-steam-green"
            style={{
              height: `${
                predictedAvgCcu === 0
                  ? 3
                  : Math.max((predictedAvgCcu / maxVal) * 100, 6)
              }%`,
            }}
          />
          <span className="font-mono text-[0.58rem] font-semibold text-steam-green tabular-nums">
            {predictionMonth.slice(5)}*
          </span>
        </div>
      </div>
    </div>
  );
}

type ApiConnectionStatus = "unchecked" | "connected" | "unavailable";

export function ObservationForm({
  audience,
}: {
  audience: "administrator" | "client";
}) {
  const workspaceResults = useOptionalWorkspaceResults();
  const [gameName, setGameName] = useState("");
  const [drafts, setDrafts] = useState<ObservationDraft[]>(createInitialDrafts);
  const [pendingIds, setPendingIds] = useState<Set<string>>(() => new Set());
  const [submitted, setSubmitted] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [lastRequest, setLastRequest] = useState<PredictionRequestBody | null>(
    null,
  );
  const [apiError, setApiError] = useState<RequestErrorState | null>(null);
  const [apiConnectionStatus, setApiConnectionStatus] =
    useState<ApiConnectionStatus>("unchecked");
  const resultPanelRef = useRef<HTMLDivElement>(null);
  const formAlertRef = useRef<HTMLDivElement>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const inFlightRef = useRef(false);

  useEffect(() => {
    const healthController = new AbortController();

    async function verifyApiHealth() {
      try {
        const result = await checkApiHealth(healthController.signal);
        if (healthController.signal.aborted) {
          return;
        }
        setApiConnectionStatus(
          result.status.trim().toLowerCase() === "ok"
            ? "connected"
            : "unavailable",
        );
      } catch (error) {
        if (
          healthController.signal.aborted ||
          (error instanceof DOMException && error.name === "AbortError")
        ) {
          return;
        }
        setApiConnectionStatus("unavailable");
      }
    }

    void verifyApiHealth();

    return () => {
      healthController.abort();
      abortControllerRef.current?.abort();
    };
  }, []);

  const validation = useMemo(
    () => validatePredictionForm(gameName, drafts, { pendingIds }),
    [drafts, gameName, pendingIds],
  );
  const showErrors =
    submitted &&
    (Boolean(validation.fieldErrors.gameName) ||
      Object.keys(validation.fieldErrors.rows).length > 0 ||
      Boolean(validation.fieldErrors.sequence));

  function clearResultState() {
    setPrediction(null);
    setLastRequest(null);
    setApiError(null);
  }

  function updateDraft(id: string, patch: Partial<ObservationDraft>) {
    clearResultState();
    const { updated } = updateObservationDraft(drafts, id, patch);
    setDrafts((current) => updateObservationDraft(current, id, patch).drafts);

    if (pendingIds.has(id) && updated && !isDraftIncomplete(updated)) {
      setPendingIds((current) => {
        if (!current.has(id)) {
          return current;
        }
        const next = new Set(current);
        next.delete(id);
        return next;
      });
    }
  }

  function addMonth() {
    clearResultState();
    const { drafts: nextDrafts, added } = appendObservationDraft(drafts);
    setDrafts(nextDrafts);
    setPendingIds((current) => {
      const next = new Set(current);
      next.add(added.id);
      return next;
    });
  }

  function removeDraft(id: string) {
    clearResultState();
    setDrafts((current) => removeObservationDraft(current, id));
    setPendingIds((current) => {
      if (!current.has(id)) {
        return current;
      }
      const next = new Set(current);
      next.delete(id);
      return next;
    });
  }

  function scrollIntoViewNearest(element: HTMLElement | null) {
    if (!element || typeof window === "undefined") {
      return;
    }
    window.setTimeout(() => {
      const reduceMotion = window.matchMedia?.(
        "(prefers-reduced-motion: reduce)",
      ).matches;
      element.scrollIntoView?.({
        behavior: reduceMotion ? "auto" : "smooth",
        block: "nearest",
      });
    }, 0);
  }

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (inFlightRef.current) {
      return;
    }

    setSubmitted(true);
    setApiError(null);
    setPendingIds(new Set());

    const submitValidation = validatePredictionForm(gameName, drafts);
    if (!submitValidation.request) {
      setPrediction(null);
      setLastRequest(null);
      scrollIntoViewNearest(formAlertRef.current);
      return;
    }

    const requestBody = submitValidation.request;
    const controller = new AbortController();
    abortControllerRef.current = controller;
    inFlightRef.current = true;
    setIsSubmitting(true);
    setPrediction(null);
    setLastRequest(requestBody);

    try {
      const response = await predictNextMonth(requestBody, controller.signal);
      setApiConnectionStatus("connected");
      setPrediction(response);
      workspaceResults?.saveForecast(requestBody, response);
      scrollIntoViewNearest(resultPanelRef.current);
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        return;
      }
      if (error instanceof ApiError) {
        if (error.kind === "network" || error.kind === "unavailable") {
          setApiConnectionStatus("unavailable");
        }
        setApiError({
          kind: error.kind,
          status: error.status,
          message: error.message,
        });
      } else {
        setApiError({
          kind: "http",
          status: null,
          message:
            error instanceof Error
              ? error.message
              : "An unexpected error occurred while requesting the forecast.",
        });
      }
      scrollIntoViewNearest(formAlertRef.current);
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      inFlightRef.current = false;
      setIsSubmitting(false);
    }
  }

  const recentWindow = useMemo(() => requiredRecentWindow(), []);

  const badge = isSubmitting
    ? { tone: "loading" as const, label: "Forecasting" }
    : apiError || showErrors
      ? {
          tone: "error" as const,
          label: apiError ? "Error" : "Needs attention",
        }
      : prediction
        ? { tone: "success" as const, label: "Forecast ready" }
        : { tone: "neutral" as const, label: "Ready" };

  const hasMorePrecision =
    prediction !== null &&
    Math.abs(
      prediction.predicted_avg_ccu -
        Number(prediction.predicted_avg_ccu.toFixed(2)),
    ) > 0;

  const latestObserved =
    lastRequest && lastRequest.observations.length > 0
      ? lastRequest.observations[lastRequest.observations.length - 1]
      : null;
  const deltaFromLatest =
    prediction !== null && latestObserved !== null
      ? prediction.predicted_avg_ccu - latestObserved.avg_players
      : null;
  const pctChangeFromLatest =
    deltaFromLatest !== null &&
    latestObserved !== null &&
    latestObserved.avg_players > 0
      ? (deltaFromLatest / latestObserved.avg_players) * 100
      : null;

  const resultBorderClass = isSubmitting
    ? "border-t-steam-blue"
    : apiError || showErrors
      ? "border-t-steam-orange"
      : prediction
        ? "border-t-steam-green"
        : "border-t-line";

  return (
    <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1.4fr)_minmax(20rem,0.9fr)]">
      {/* Input Form */}
      <form
        className="panel border-t-2 border-t-steam-blue p-5 sm:p-6"
        onSubmit={onSubmit}
        noValidate
        aria-busy={isSubmitting}
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="font-mono text-[0.65rem] font-semibold tracking-[0.12em] text-steam-blue uppercase">
              Step 1 · Input observations
            </p>
            <h2 className="mt-0.5 font-display text-lg font-bold tracking-tight text-ink">
              Monthly history
            </h2>
            <p className="mt-1 max-w-2xl text-xs leading-relaxed text-muted">
              {audience === "client"
                ? "Provide your game name and consecutive monthly average CCU to forecast the following calendar month."
                : "Submits POST /api/predict with game_name and consecutive month/avg_players observations."}
            </p>
          </div>
          <ResultBadge
            tone={
              isSubmitting
                ? "loading"
                : apiError?.kind === "network" ||
                    apiError?.kind === "unavailable" ||
                    apiConnectionStatus === "unavailable"
                  ? "error"
                  : apiConnectionStatus === "connected" || prediction !== null
                    ? "success"
                    : "neutral"
            }
          >
            {isSubmitting
              ? "Sending"
              : apiError?.kind === "network" ||
                  apiError?.kind === "unavailable" ||
                  apiConnectionStatus === "unavailable"
                ? "API unavailable"
                : apiConnectionStatus === "connected" || prediction !== null
                  ? "API connected"
                  : "Not checked"}
          </ResultBadge>
        </div>

        <div className="mt-4 rounded-r-md border border-line border-l-2 border-l-steam-blue bg-raised/45 px-4 py-3 text-xs leading-relaxed">
          <p className="font-semibold text-ink">
            Automatic forecast target:{" "}
            <span className="font-mono text-steam-green">
              {formatMonthLabel(recentWindow.targetMonth)} (
              {recentWindow.targetMonth})
            </span>
          </p>
          <p className="mt-1 text-muted">
            Enter at least six consecutive monthly observations ending in{" "}
            <span className="font-medium text-ink">
              {formatMonthLabel(recentWindow.currentMonth)}
            </span>{" "}
            (<span className="font-mono">{recentWindow.startMonth}</span>{" "}
            through{" "}
            <span className="font-mono">{recentWindow.currentMonth}</span>).
            Missing months cannot be treated as zero; genuine{" "}
            <span className="font-mono text-ink">0</span> CCU observations are
            valid.
          </p>
        </div>

        <label className="mt-5 block">
          <span className="text-xs font-semibold text-ink">
            Game name{" "}
            <span className="font-normal text-faint">
              (display only — no Steam AppID required)
            </span>
          </span>
          <input
            value={gameName}
            disabled={isSubmitting}
            onChange={(event) => {
              clearResultState();
              setGameName(event.target.value);
            }}
            className="mt-2 h-10 w-full rounded-md border border-line bg-canvas/75 px-3 text-sm text-ink outline-none placeholder:text-faint focus:border-steam-blue/65 disabled:opacity-60"
            placeholder="e.g., Starlight Frontier"
            autoComplete="off"
            aria-invalid={showErrors && Boolean(validation.fieldErrors.gameName)}
          />
        </label>
        {showErrors && validation.fieldErrors.gameName ? (
          <p className="mt-1.5 text-xs text-steam-orange" role="alert">
            {validation.fieldErrors.gameName}
          </p>
        ) : null}

        <div className="mt-6">
          <div className="mb-2 flex items-center justify-between gap-2 px-1">
            <span className="font-mono text-[0.66rem] font-semibold tracking-[0.12em] text-faint uppercase">
              Consecutive monthly observations
            </span>
            <span className="rounded border border-line bg-raised/70 px-2 py-0.5 font-mono text-[0.65rem] text-muted tabular-nums">
              {drafts.length} {drafts.length === 1 ? "month" : "months"} (min 6)
            </span>
          </div>

          <div className="grid grid-cols-[1.75rem_minmax(0,1fr)_minmax(0,1fr)_2.5rem] gap-2 px-1 font-mono text-[0.64rem] font-semibold tracking-[0.1em] text-faint uppercase">
            <span>#</span>
            <span>Month</span>
            <span>Average CCU</span>
            <span className="sr-only">Remove</span>
          </div>

          <ul className="mt-2 space-y-2">
            {drafts.map((draft, index) => {
              const rowError = showErrors
                ? validation.fieldErrors.rows[draft.id]
                : undefined;
              return (
                <li key={draft.id}>
                  <div className="grid grid-cols-[1.75rem_minmax(0,1fr)_minmax(0,1fr)_2.5rem] items-center gap-2">
                    <span className="font-mono text-[0.68rem] text-faint tabular-nums">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    <label className="min-w-0">
                      <span className="sr-only">Month {index + 1}</span>
                      <input
                        type="month"
                        value={draft.month}
                        disabled={isSubmitting}
                        onChange={(event) =>
                          updateDraft(draft.id, { month: event.target.value })
                        }
                        className={`h-10 w-full rounded-md border bg-canvas/75 px-3 font-mono text-sm text-ink outline-none focus:border-steam-blue/65 disabled:opacity-60 ${
                          rowError
                            ? "border-steam-orange/70 bg-steam-orange/[0.06]"
                            : "border-line"
                        }`}
                        aria-invalid={Boolean(rowError)}
                      />
                    </label>
                    <label className="min-w-0">
                      <span className="sr-only">
                        Average CCU for month {index + 1}
                      </span>
                      <input
                        inputMode="decimal"
                        value={draft.avgPlayers}
                        disabled={isSubmitting}
                        onChange={(event) =>
                          updateDraft(draft.id, {
                            avgPlayers: event.target.value,
                          })
                        }
                        placeholder="0"
                        className={`h-10 w-full rounded-md border bg-canvas/75 px-3 text-right font-mono text-sm text-ink placeholder:text-faint outline-none focus:border-steam-blue/65 disabled:opacity-60 tabular-nums ${
                          rowError
                            ? "border-steam-orange/70 bg-steam-orange/[0.06]"
                            : "border-line"
                        }`}
                        aria-invalid={Boolean(rowError)}
                      />
                    </label>
                    <button
                      type="button"
                      onClick={() => removeDraft(draft.id)}
                      disabled={isSubmitting || drafts.length === 1}
                      className="grid h-10 cursor-pointer place-items-center rounded-md border border-line bg-raised/50 text-base text-muted transition hover:border-steam-orange/50 hover:text-ink disabled:cursor-not-allowed disabled:opacity-35"
                      aria-label={`Remove month ${index + 1}`}
                    >
                      ×
                    </button>
                  </div>
                  {rowError ? (
                    <p className="mt-1 pl-[2.25rem] text-xs text-steam-orange">
                      {rowError}
                    </p>
                  ) : null}
                </li>
              );
            })}
          </ul>
        </div>

        {showErrors && validation.fieldErrors.sequence ? (
          <p
            className="mt-4 text-xs leading-relaxed text-steam-orange"
            role="alert"
          >
            {validation.fieldErrors.sequence}
          </p>
        ) : null}

        <div ref={formAlertRef} aria-live="assertive">
          {showErrors && validation.messages.length > 0 ? (
            <div
              className="mt-4 rounded-lg border border-steam-orange/35 bg-steam-orange/10 px-4 py-3 text-xs"
              role="alert"
            >
              <p className="font-semibold text-steam-orange">
                Fix the following before requesting a prediction:
              </p>
              <ul className="mt-1.5 list-disc space-y-1 pl-5 text-ink">
                {validation.messages.map((message) => (
                  <li key={message}>{message}</li>
                ))}
              </ul>
            </div>
          ) : null}

          {apiError ? (
            <div
              className="mt-4 rounded-lg border border-steam-orange/35 bg-steam-orange/10 px-4 py-3 text-xs"
              role="alert"
            >
              <p className="font-semibold text-steam-orange">
                {errorHeading(apiError)}
              </p>
              <p className="mt-1 leading-relaxed text-ink">
                {apiError.message}
              </p>
            </div>
          ) : null}
        </div>

        <div className="mt-6 flex flex-wrap items-center justify-between gap-2 border-t border-line/80 pt-4">
          <Button
            type="button"
            variant="secondary"
            disabled={isSubmitting}
            onClick={addMonth}
          >
            Add month
          </Button>
          <Button type="submit" disabled={isSubmitting}>
            {isSubmitting ? "Requesting prediction..." : "Request prediction"}
          </Button>
        </div>
      </form>

      {/* Prediction Results */}
      <div className="space-y-4">
        <div ref={resultPanelRef}>
          <Panel className={`border-t-2 p-5 ${resultBorderClass}`}>
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="font-mono text-[0.65rem] font-semibold tracking-[0.12em] text-faint uppercase">
                  Step 2 · Forecast output
                </p>
                <h2 className="mt-0.5 font-display text-lg font-bold tracking-tight text-ink">
                  Predicted average CCU
                </h2>
              </div>
              <ResultBadge tone={badge.tone}>{badge.label}</ResultBadge>
            </div>

            {isSubmitting ? (
              <div className="mt-6" role="status" aria-live="polite">
                <p className="font-display text-4xl leading-none font-bold text-steam-blue">
                  Forecasting…
                </p>
                <p className="mt-3 text-xs leading-relaxed text-muted">
                  Sending {lastRequest?.observations.length ?? 0} monthly
                  observations for{" "}
                  <span className="text-ink">
                    {lastRequest?.game_name ?? "this game"}
                  </span>{" "}
                  to the prediction service.
                </p>
              </div>
            ) : apiError ? (
              <div
                className="mt-5 rounded-lg border border-steam-orange/35 bg-steam-orange/10 p-4"
                role="alert"
              >
                <p className="text-sm font-semibold text-steam-orange">
                  {errorHeading(apiError)}
                </p>
                <p className="mt-1.5 text-xs leading-relaxed text-ink">
                  {apiError.message}
                </p>
              </div>
            ) : showErrors ? (
              <div
                className="mt-5 rounded-lg border border-steam-orange/35 bg-steam-orange/10 p-4"
                role="alert"
              >
                <p className="text-sm font-semibold text-steam-orange">
                  Request not sent
                </p>
                <p className="mt-1.5 text-xs leading-relaxed text-ink">
                  {validation.messages[0] ??
                    "Check the highlighted fields and try again."}
                </p>
              </div>
            ) : prediction ? (
              <div aria-live="polite">
                <div className="mt-5 rounded-lg border border-steam-green/30 bg-steam-green/[0.06] p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[0.66rem]">
                    <span className="font-semibold tracking-[0.09em] text-steam-green uppercase">
                      {formatMonthLabel(prediction.prediction_month)} forecast
                    </span>
                    <span className="rounded border border-steam-green/30 bg-steam-green/10 px-1.5 py-0.5 text-steam-green tabular-nums">
                      {prediction.prediction_month}
                    </span>
                  </div>
                  <p className="mt-2 font-display text-5xl leading-none font-bold tracking-tight text-ink tabular-nums">
                    {formatPredictedCcu(prediction.predicted_avg_ccu)}
                  </p>
                  {hasMorePrecision ? (
                    <p className="mt-2 font-mono text-[0.7rem] text-faint tabular-nums">
                      Exact returned value: {prediction.predicted_avg_ccu}
                    </p>
                  ) : null}
                  {deltaFromLatest !== null && latestObserved !== null ? (
                    <p className="mt-3 border-t border-steam-green/20 pt-2.5 font-mono text-xs text-muted tabular-nums">
                      vs {latestObserved.month} (
                      {CCU_FORMATTER.format(latestObserved.avg_players)}):{" "}
                      <strong
                        className={
                          deltaFromLatest >= 0
                            ? "text-steam-green"
                            : "text-steam-orange"
                        }
                      >
                        {deltaFromLatest > 0 ? "+" : ""}
                        {CCU_FORMATTER.format(deltaFromLatest)}
                        {pctChangeFromLatest !== null
                          ? ` (${pctChangeFromLatest > 0 ? "+" : ""}${pctChangeFromLatest.toFixed(1)}%)`
                          : " (from genuine 0)"}
                      </strong>
                    </p>
                  ) : null}
                </div>

                {lastRequest && lastRequest.observations.length > 0 ? (
                  <ForecastHistoryPreview
                    observations={lastRequest.observations}
                    predictionMonth={prediction.prediction_month}
                    predictedAvgCcu={prediction.predicted_avg_ccu}
                  />
                ) : null}

                <p className="mt-4 text-xs leading-relaxed text-muted">
                  Forecasted average concurrent players for{" "}
                  <span className="font-medium text-ink">
                    {prediction.game_name}
                  </span>{" "}
                  in{" "}
                  <span className="font-medium text-ink">
                    {formatMonthLabel(prediction.prediction_month)}
                  </span>
                  .
                </p>

                <dl className="mt-4 divide-y divide-line/70 border-t border-line text-xs">
                  <div className="flex justify-between gap-4 py-2.5">
                    <dt className="text-faint">Game name</dt>
                    <dd className="text-right font-medium text-ink">
                      {prediction.game_name}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-4 py-2.5">
                    <dt className="text-faint">Input month</dt>
                    <dd className="text-right font-mono text-ink tabular-nums">
                      {formatMonthLabel(prediction.input_month)} (
                      {prediction.input_month})
                    </dd>
                  </div>
                  <div className="flex justify-between gap-4 py-2.5">
                    <dt className="text-faint">Prediction month</dt>
                    <dd className="text-right font-mono text-steam-green tabular-nums">
                      {formatMonthLabel(prediction.prediction_month)} (
                      {prediction.prediction_month})
                    </dd>
                  </div>
                  <div className="flex justify-between gap-4 py-2.5">
                    <dt className="text-faint">Predicted average CCU</dt>
                    <dd className="text-right font-mono font-semibold text-ink tabular-nums">
                      {prediction.predicted_avg_ccu}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-4 pt-2.5">
                    <dt className="text-faint">Consecutive history months</dt>
                    <dd className="text-right font-mono text-ink tabular-nums">
                      {prediction.consecutive_history_months}
                    </dd>
                  </div>
                </dl>
              </div>
            ) : (
              <div className="mt-5 rounded-lg border border-dashed border-line bg-canvas/45 px-4 py-6">
                <p className="font-display text-4xl leading-none font-bold text-faint">
                  —
                </p>
                <p className="mt-3 text-xs leading-relaxed text-muted">
                  Enter a display-only game name and at least six consecutive
                  months of average CCU, then request a prediction to estimate{" "}
                  <span className="font-medium text-ink">
                    {formatMonthLabel(recentWindow.targetMonth)}
                  </span>
                  &rsquo;s average CCU.
                </p>
              </div>
            )}
          </Panel>
        </div>

        {audience === "administrator" ? (
          <Panel className="p-5">
            <h2 className="font-display text-sm font-bold tracking-tight text-ink">
              Service contract
            </h2>
            <dl className="mt-3 divide-y divide-line/70 text-xs">
              <div className="py-2 first:pt-0">
                <dt className="font-mono text-[0.65rem] text-faint uppercase">
                  Health
                </dt>
                <dd className="mt-1 font-mono text-[0.74rem] break-all text-muted">
                  <span className="mr-1.5 rounded border border-steam-green/35 bg-steam-green/10 px-1 py-0.5 text-[0.6rem] font-semibold text-steam-green">
                    GET
                  </span>
                  {API.health}
                </dd>
              </div>
              <div className="py-2">
                <dt className="font-mono text-[0.65rem] text-faint uppercase">
                  Predict
                </dt>
                <dd className="mt-1 font-mono text-[0.74rem] break-all text-muted">
                  <span className="mr-1.5 rounded border border-steam-orange/35 bg-steam-orange/10 px-1 py-0.5 text-[0.6rem] font-semibold text-steam-orange">
                    POST
                  </span>
                  {API.predict}
                </dd>
              </div>
              <div className="pt-2">
                <dt className="font-mono text-[0.65rem] text-faint uppercase">
                  Model
                </dt>
                <dd className="mt-1 leading-relaxed text-muted">
                  Extra Trees regressor, trained on a log1p-transformed target.
                  The saved model is served by the existing API.
                </dd>
              </div>
            </dl>
          </Panel>
        ) : null}

        {audience === "administrator" && lastRequest ? (
          <Panel className="p-5">
            <h2 className="font-display text-sm font-bold tracking-tight text-ink">
              Submitted request
            </h2>
            <p className="mt-1 text-xs text-muted">
              Payload sent to POST /api/predict.
            </p>
            <pre className="mt-3 overflow-x-auto rounded-lg border border-line bg-canvas/70 p-3 font-mono text-xs leading-relaxed text-muted">
              {JSON.stringify(lastRequest, null, 2)}
            </pre>
          </Panel>
        ) : null}
      </div>
    </div>
  );
}
