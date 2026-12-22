import type { PredictionRequestBody } from "./api";

export type ObservationDraft = {
  id: string;
  month: string;
  avgPlayers: string;
};

export type FieldErrors = {
  gameName?: string;
  rows: Record<string, string | undefined>;
  sequence?: string;
};

export type ValidationOptions = {
  pendingIds?: ReadonlySet<string>;
  referenceDate?: Date;
};

export const MINIMUM_HISTORY_MONTHS = 6;

const PLAIN_NUMBER_PATTERN = /^[+-]?(?:\d+\.?\d*|\.\d+)$/;

let draftSequence = 0;

export function currentCalendarMonth(referenceDate: Date = new Date()): string {
  const year = referenceDate.getFullYear();
  const month = referenceDate.getMonth() + 1;
  return `${String(year)}-${String(month).padStart(2, "0")}`;
}

export function requiredRecentWindow(
  referenceDate: Date = new Date(),
  count = MINIMUM_HISTORY_MONTHS,
): {
  currentMonth: string;
  targetMonth: string;
  startMonth: string;
  months: string[];
} {
  const currentMonth = currentCalendarMonth(referenceDate);
  const currentIdx = monthIndex(currentMonth) ?? 0;
  const startIdx = currentIdx - (count - 1);
  const months = Array.from({ length: count }, (_, offset) =>
    monthFromIndex(startIdx + offset),
  );
  return {
    currentMonth,
    targetMonth: monthFromIndex(currentIdx + 1),
    startMonth: months[0] ?? currentMonth,
    months,
  };
}

export function createDraft(month = ""): ObservationDraft {
  draftSequence += 1;
  return {
    id: `obs-${draftSequence}`,
    month,
    avgPlayers: "",
  };
}

export function createInitialDrafts(
  referenceDate: Date = new Date(),
): ObservationDraft[] {
  return requiredRecentWindow(referenceDate, MINIMUM_HISTORY_MONTHS).months.map(
    (month) => createDraft(month),
  );
}

export function monthIndex(month: string): number | null {
  const match = /^(\d{4})-(\d{2})$/.exec(month.trim());
  if (!match) {
    return null;
  }
  const year = Number(match[1]);
  const monthNumber = Number(match[2]);
  if (
    !Number.isInteger(year) ||
    year < 1900 ||
    monthNumber < 1 ||
    monthNumber > 12
  ) {
    return null;
  }
  return year * 12 + (monthNumber - 1);
}

export function monthFromIndex(index: number): string {
  const year = Math.floor(index / 12);
  const monthNumber = (index % 12) + 1;
  return `${String(year)}-${String(monthNumber).padStart(2, "0")}`;
}

export function nextMonthValue(month: string): string {
  const index = monthIndex(month);
  if (index === null) {
    return "";
  }
  return monthFromIndex(index + 1);
}

export function formatMonthLabel(month: string): string {
  const index = monthIndex(month);
  if (index === null) {
    return month;
  }
  return new Intl.DateTimeFormat("en", {
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  }).format(new Date(Date.UTC(Math.floor(index / 12), index % 12, 1)));
}

export function latestChronologicalMonth(
  drafts: readonly ObservationDraft[],
): string | null {
  let latestIndex: number | null = null;
  let latestMonth: string | null = null;

  for (const draft of drafts) {
    const index = monthIndex(draft.month);
    if (index === null) {
      continue;
    }
    if (latestIndex === null || index > latestIndex) {
      latestIndex = index;
      latestMonth = monthFromIndex(index);
    }
  }

  return latestMonth;
}

export function appendObservationDraft(
  drafts: readonly ObservationDraft[],
  referenceDate: Date = new Date(),
): { drafts: ObservationDraft[]; added: ObservationDraft } {
  const currentIdx = monthIndex(currentCalendarMonth(referenceDate));
  let earliestIdx: number | null = null;
  let latestIdx: number | null = null;

  for (const draft of drafts) {
    const idx = monthIndex(draft.month);
    if (idx === null) {
      continue;
    }
    if (earliestIdx === null || idx < earliestIdx) {
      earliestIdx = idx;
    }
    if (latestIdx === null || idx > latestIdx) {
      latestIdx = idx;
    }
  }

  let suggestedMonth = "";
  if (latestIdx !== null) {
    if (currentIdx !== null && latestIdx >= currentIdx && earliestIdx !== null) {
      suggestedMonth = monthFromIndex(earliestIdx - 1);
    } else {
      suggestedMonth = monthFromIndex(latestIdx + 1);
    }
  }

  const added = createDraft(suggestedMonth);
  const nextDrafts =
    latestIdx !== null && currentIdx !== null && latestIdx >= currentIdx
      ? [added, ...drafts]
      : [...drafts, added];

  return {
    drafts: nextDrafts,
    added,
  };
}

export function removeObservationDraft(
  drafts: readonly ObservationDraft[],
  id: string,
): ObservationDraft[] {
  if (drafts.length <= 1) {
    return [...drafts];
  }
  return drafts.filter((draft) => draft.id !== id);
}

export function updateObservationDraft(
  drafts: readonly ObservationDraft[],
  id: string,
  patch: Partial<ObservationDraft>,
): { drafts: ObservationDraft[]; updated: ObservationDraft | undefined } {
  let updated: ObservationDraft | undefined;
  const nextDrafts = drafts.map((draft) => {
    if (draft.id !== id) {
      return draft;
    }
    updated = { ...draft, ...patch };
    return updated;
  });
  return { drafts: nextDrafts, updated };
}

export function isDraftIncomplete(draft: ObservationDraft): boolean {
  const hasMonth = draft.month.trim() !== "";
  const hasAvg = draft.avgPlayers.trim() !== "";
  return hasMonth !== hasAvg;
}

export function validatePredictionForm(
  gameName: string,
  drafts: readonly ObservationDraft[],
  options: ValidationOptions = {},
): {
  fieldErrors: FieldErrors;
  request: PredictionRequestBody | null;
  messages: string[];
} {
  const fieldErrors: FieldErrors = { rows: {} };
  const messages: string[] = [];
  const pendingIds = options.pendingIds;
  const trimmedName = gameName.trim();

  if (!trimmedName) {
    fieldErrors.gameName = "Enter the game name.";
    messages.push(fieldErrors.gameName);
  }

  let hasPendingIncomplete = false;
  const parsed: { id: string; month: string; index: number; avg: number }[] = [];

  for (const draft of drafts) {
    const trimmedMonth = draft.month.trim();
    const trimmedAvg = draft.avgPlayers.trim();

    if (trimmedMonth === "" && trimmedAvg === "") {
      continue;
    }

    if (trimmedMonth === "" || trimmedAvg === "") {
      if (pendingIds?.has(draft.id)) {
        hasPendingIncomplete = true;
        continue;
      }
      fieldErrors.rows[draft.id] =
        trimmedMonth === ""
          ? "Choose a calendar month (YYYY-MM) for this average CCU, or remove the row."
          : "Enter the average CCU for this month, or remove the row.";
      continue;
    }

    const index = monthIndex(trimmedMonth);
    if (index === null) {
      fieldErrors.rows[draft.id] =
        "Enter a valid calendar month in YYYY-MM format.";
      continue;
    }

    if (!PLAIN_NUMBER_PATTERN.test(trimmedAvg)) {
      fieldErrors.rows[draft.id] =
        "Average CCU must be a plain number without commas or text.";
      continue;
    }

    const average = Number(trimmedAvg);
    if (!Number.isFinite(average)) {
      fieldErrors.rows[draft.id] = "Average CCU must be a finite number.";
      continue;
    }
    if (average < 0) {
      fieldErrors.rows[draft.id] = "Average CCU must be zero or greater.";
      continue;
    }

    parsed.push({
      id: draft.id,
      month: monthFromIndex(index),
      index,
      avg: average,
    });
  }

  if (Object.keys(fieldErrors.rows).length > 0) {
    messages.push(
      "Complete or fix the highlighted monthly observation rows before requesting a prediction.",
    );
    return { fieldErrors, request: null, messages };
  }

  if (hasPendingIncomplete) {
    return { fieldErrors, request: null, messages };
  }

  if (parsed.length === 0) {
    fieldErrors.sequence = `At least ${MINIMUM_HISTORY_MONTHS} consecutive months are required.`;
    messages.push(fieldErrors.sequence);
    return { fieldErrors, request: null, messages };
  }

  const sorted = [...parsed].sort((left, right) => left.index - right.index);

  const countsByIndex = new Map<number, number>();
  for (const item of sorted) {
    countsByIndex.set(item.index, (countsByIndex.get(item.index) ?? 0) + 1);
  }

  const duplicateMonths: string[] = [];
  for (const item of sorted) {
    if ((countsByIndex.get(item.index) ?? 0) > 1) {
      const label = formatMonthLabel(item.month);
      fieldErrors.rows[item.id] = `Duplicate entry for ${label}. Change or remove one row.`;
      if (!duplicateMonths.includes(label)) {
        duplicateMonths.push(label);
      }
    }
  }

  if (duplicateMonths.length > 0) {
    fieldErrors.sequence = `Each calendar month can appear only once. Remove or update duplicate ${duplicateMonths.join(", ")}.`;
    messages.push(fieldErrors.sequence);
    return { fieldErrors, request: null, messages };
  }

  const missingMonths: string[] = [];
  for (let position = 1; position < sorted.length; position += 1) {
    const previous = sorted[position - 1];
    const current = sorted[position];
    if (!previous || !current || current.index === previous.index + 1) {
      continue;
    }
    for (
      let missingIndex = previous.index + 1;
      missingIndex < current.index;
      missingIndex += 1
    ) {
      missingMonths.push(formatMonthLabel(monthFromIndex(missingIndex)));
    }
  }

  if (missingMonths.length > 0) {
    const preview =
      missingMonths.length <= 4
        ? missingMonths.join(", ")
        : `${missingMonths.slice(0, 3).join(", ")}, and ${missingMonths.length - 3} more`;
    const lengthNote =
      sorted.length < MINIMUM_HISTORY_MONTHS
        ? ` At least ${MINIMUM_HISTORY_MONTHS} consecutive months are required.`
        : "";
    fieldErrors.sequence = `Observations must be consecutive without gaps. Missing ${preview}.${lengthNote}`;
    messages.push(fieldErrors.sequence);
    return { fieldErrors, request: null, messages };
  }

  if (sorted.length < MINIMUM_HISTORY_MONTHS) {
    const remaining = MINIMUM_HISTORY_MONTHS - sorted.length;
    fieldErrors.sequence = `At least ${MINIMUM_HISTORY_MONTHS} consecutive months are required. ${sorted.length} complete month${sorted.length === 1 ? " is" : "s are"} entered — add ${remaining} more.`;
    messages.push(fieldErrors.sequence);
    return { fieldErrors, request: null, messages };
  }

  const latestItem = sorted[sorted.length - 1];
  const window = requiredRecentWindow(options.referenceDate);
  const currentIdx = monthIndex(window.currentMonth);

  if (latestItem && currentIdx !== null) {
    const predictionIdx = latestItem.index + 1;
    const predictionMonth = monthFromIndex(predictionIdx);

    if (latestItem.index > currentIdx) {
      fieldErrors.sequence = `Observations cannot extend beyond ${formatMonthLabel(window.currentMonth)}. Enter at least ${MINIMUM_HISTORY_MONTHS} consecutive months ending in ${formatMonthLabel(window.currentMonth)} (${formatMonthLabel(window.startMonth)} through ${formatMonthLabel(window.currentMonth)}) to forecast ${formatMonthLabel(window.targetMonth)}.`;
      messages.push(fieldErrors.sequence);
      return { fieldErrors, request: null, messages };
    }

    if (predictionIdx <= currentIdx) {
      fieldErrors.sequence = `Past-month predictions are disabled. Your latest observation (${formatMonthLabel(latestItem.month)}) only forecasts ${formatMonthLabel(predictionMonth)}, which is not a future month. Enter at least ${MINIMUM_HISTORY_MONTHS} consecutive months ending in ${formatMonthLabel(window.currentMonth)} (${formatMonthLabel(window.startMonth)} through ${formatMonthLabel(window.currentMonth)}) to forecast ${formatMonthLabel(window.targetMonth)}.`;
      messages.push(fieldErrors.sequence);
      return { fieldErrors, request: null, messages };
    }
  }

  if (messages.length > 0) {
    return { fieldErrors, request: null, messages };
  }

  return {
    fieldErrors,
    messages,
    request: {
      game_name: trimmedName,
      observations: sorted.map((item) => ({
        month: item.month,
        avg_players: item.avg,
      })),
    },
  };
}
