import { useMemo, useState } from "react";

type MetadataMultiSelectProps = {
  id: string;
  label: string;
  helperText: string;
  searchPlaceholder: string;
  options: string[];
  selected: string[];
  disabled?: boolean;
  isLoadingOptions?: boolean;
  tone?: "accent" | "sea" | "brass";
  initialVisibleCount?: number;
  onChange: (next: string[]) => void;
};

const SELECTED_CLASSES = {
  accent:
    "border-steam-blue bg-steam-blue/15 text-steam-blue shadow-[0_0_0_1px_rgba(102,192,244,0.18)]",
  sea: "border-steam-green bg-steam-green/15 text-steam-green shadow-[0_0_0_1px_rgba(87,201,138,0.18)]",
  brass:
    "border-steam-orange bg-steam-orange/15 text-steam-orange shadow-[0_0_0_1px_rgba(229,147,72,0.18)]",
} as const;

const TOP_BORDER_CLASSES = {
  accent: "border-t-steam-blue/70",
  sea: "border-t-steam-green/70",
  brass: "border-t-steam-orange/70",
} as const;

export function MetadataMultiSelect({
  id,
  label,
  helperText,
  searchPlaceholder,
  options,
  selected,
  disabled = false,
  isLoadingOptions = false,
  tone = "accent",
  initialVisibleCount = 36,
  onChange,
}: MetadataMultiSelectProps) {
  const [search, setSearch] = useState("");
  const [showAll, setShowAll] = useState(false);

  const selectedSet = useMemo(
    () => new Set(selected.map((item) => item.toLowerCase())),
    [selected],
  );

  const filteredOptions = useMemo(() => {
    const term = search.trim().toLowerCase();
    const matches = term
      ? options.filter((option) => option.toLowerCase().includes(term))
      : options;
    return [...matches].sort((left, right) => {
      const leftSelected = selectedSet.has(left.toLowerCase());
      const rightSelected = selectedSet.has(right.toLowerCase());
      if (leftSelected !== rightSelected) {
        return leftSelected ? -1 : 1;
      }
      return left.localeCompare(right, "en", { sensitivity: "base" });
    });
  }, [options, search, selectedSet]);

  const hasSearch = search.trim().length > 0;
  const visibleOptions =
    hasSearch || showAll
      ? filteredOptions
      : filteredOptions.slice(0, initialVisibleCount);
  const hiddenCount = Math.max(0, filteredOptions.length - visibleOptions.length);

  function toggleOption(option: string) {
    if (disabled) {
      return;
    }
    const lower = option.toLowerCase();
    if (selectedSet.has(lower)) {
      onChange(selected.filter((item) => item.toLowerCase() !== lower));
      return;
    }
    onChange([...selected, option]);
  }

  return (
    <div
      className={`space-y-3 rounded-lg border border-line border-t-2 bg-canvas/45 p-4 ${TOP_BORDER_CLASSES[tone]}`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-ink">{label}</h3>
          <p className="mt-0.5 text-xs leading-relaxed text-muted">
            {helperText}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span
            className={`rounded border px-2 py-0.5 font-mono text-[0.66rem] font-semibold tabular-nums ${
              selected.length > 0
                ? SELECTED_CLASSES[tone]
                : "border-line bg-raised/60 text-faint"
            }`}
          >
            {selected.length} selected
          </span>
          {selected.length > 0 ? (
            <button
              type="button"
              disabled={disabled}
              onClick={() => onChange([])}
              className="cursor-pointer font-mono text-[0.7rem] text-faint transition hover:text-ink disabled:cursor-not-allowed disabled:opacity-50"
            >
              Clear
            </button>
          ) : null}
        </div>
      </div>

      {options.length > 18 ? (
        <div className="relative">
          <label htmlFor={id} className="sr-only">
            Filter {label}
          </label>
          <input
            id={id}
            type="search"
            value={search}
            disabled={disabled || isLoadingOptions}
            onChange={(event) => setSearch(event.target.value)}
            placeholder={searchPlaceholder}
            className="h-9 w-full rounded-md border border-line bg-canvas/80 px-3 text-xs text-ink placeholder:text-faint outline-none focus:border-steam-blue/65 disabled:opacity-60"
          />
        </div>
      ) : null}

      {isLoadingOptions ? (
        <p className="py-4 text-xs text-faint">Loading catalog options…</p>
      ) : options.length === 0 ? (
        <p className="py-4 text-xs text-steam-orange">
          Catalog options are unavailable. Start the backend API and refresh the
          page.
        </p>
      ) : visibleOptions.length === 0 ? (
        <p className="py-3 text-xs text-faint">
          No catalog options match &ldquo;{search.trim()}&rdquo;.
        </p>
      ) : (
        <div
          role="group"
          aria-label={label}
          className="flex max-h-56 flex-wrap gap-1.5 overflow-y-auto pr-1"
        >
          {visibleOptions.map((option) => {
            const isSelected = selectedSet.has(option.toLowerCase());
            return (
              <button
                key={option}
                type="button"
                disabled={disabled}
                aria-pressed={isSelected}
                onClick={() => toggleOption(option)}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${
                  isSelected
                    ? SELECTED_CLASSES[tone]
                    : "border-line bg-panel/85 text-muted hover:border-faint/50 hover:bg-raised hover:text-ink"
                }`}
              >
                <span
                  aria-hidden="true"
                  className={`size-1.5 rounded-full ${
                    isSelected ? "bg-current" : "bg-faint/50"
                  }`}
                />
                <span>{option}</span>
              </button>
            );
          })}
        </div>
      )}

      {!hasSearch && (hiddenCount > 0 || showAll) && options.length > initialVisibleCount ? (
        <div className="flex justify-end">
          <button
            type="button"
            disabled={disabled}
            onClick={() => setShowAll((prev) => !prev)}
            className="cursor-pointer font-mono text-[0.72rem] font-medium text-steam-blue transition hover:underline disabled:cursor-not-allowed disabled:opacity-50"
          >
            {showAll
              ? `Show fewer ${label.toLowerCase()}`
              : `Show all ${filteredOptions.length} options (+${hiddenCount} more)`}
          </button>
        </div>
      ) : null}
    </div>
  );
}
