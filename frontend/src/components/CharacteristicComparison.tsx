import type { ProfileGameRecommendationItem } from "../lib/api";

type CharacteristicTone = "shared" | "clientOnly" | "peerOnly";

type GroupedTokens = {
  label: string;
  items: string[];
};

const SECTION_STYLES: Record<
  CharacteristicTone,
  {
    container: string;
    heading: string;
    count: string;
    chip: string;
    groupLabel: string;
  }
> = {
  shared: {
    container:
      "rounded-lg border border-sea/25 border-l-2 border-l-sea/75 bg-sea/[0.04] p-3.5",
    heading: "font-mono text-[0.7rem] font-bold tracking-[0.09em] text-sea uppercase",
    count:
      "rounded border border-sea/30 bg-sea/10 px-1.5 py-0.5 font-mono text-[0.65rem] font-semibold text-sea tabular-nums",
    chip: "rounded border border-sea/25 bg-sea/[0.09] px-2 py-0.5 text-xs font-medium text-ink",
    groupLabel:
      "min-w-[4.75rem] shrink-0 font-mono text-[0.64rem] font-semibold tracking-[0.08em] text-faint uppercase",
  },
  clientOnly: {
    container:
      "rounded-lg border border-brass/25 border-l-2 border-l-brass/80 bg-brass/[0.04] p-3.5",
    heading: "font-mono text-[0.7rem] font-bold tracking-[0.09em] text-brass uppercase",
    count:
      "rounded border border-brass/35 bg-brass/12 px-1.5 py-0.5 font-mono text-[0.65rem] font-semibold text-brass tabular-nums",
    chip: "rounded border border-brass/30 bg-brass/[0.11] px-2 py-0.5 text-xs font-medium text-ink",
    groupLabel:
      "min-w-[4.75rem] shrink-0 font-mono text-[0.64rem] font-semibold tracking-[0.08em] text-faint uppercase",
  },
  peerOnly: {
    container:
      "rounded-lg border border-[#c4a7e7]/25 border-l-2 border-l-[#c4a7e7]/80 bg-[#c4a7e7]/[0.04] p-3.5",
    heading: "font-mono text-[0.7rem] font-bold tracking-[0.09em] text-[#d4bdf0] uppercase",
    count:
      "rounded border border-[#c4a7e7]/35 bg-[#c4a7e7]/12 px-1.5 py-0.5 font-mono text-[0.65rem] font-semibold text-[#d4bdf0] tabular-nums",
    chip: "rounded border border-[#c4a7e7]/30 bg-[#c4a7e7]/[0.11] px-2 py-0.5 text-xs font-medium text-ink",
    groupLabel:
      "min-w-[4.75rem] shrink-0 font-mono text-[0.64rem] font-semibold tracking-[0.08em] text-faint uppercase",
  },
};

function countTokens(groups: ReadonlyArray<GroupedTokens>): number {
  return groups.reduce((sum, group) => sum + group.items.length, 0);
}

function ComparisonSection({
  title,
  emptyMessage,
  tone,
  groups,
}: {
  title: string;
  emptyMessage: string;
  tone: CharacteristicTone;
  groups: ReadonlyArray<GroupedTokens>;
}) {
  const styles = SECTION_STYLES[tone];
  const nonEmptyGroups = groups.filter((group) => group.items.length > 0);
  const total = countTokens(nonEmptyGroups);

  return (
    <section aria-label={title} className={styles.container}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className={styles.heading}>{title}</h4>
        <span className={styles.count}>{total}</span>
      </div>

      {nonEmptyGroups.length === 0 ? (
        <p className="mt-2.5 text-xs leading-relaxed text-muted">
          {emptyMessage}
        </p>
      ) : (
        <div className="mt-3 space-y-2.5">
          {nonEmptyGroups.map((group) => (
            <div
              key={`${title}-${group.label}`}
              className="flex flex-col gap-1.5 sm:flex-row sm:items-baseline sm:gap-2.5"
            >
              <span className={styles.groupLabel}>{group.label}</span>
              <div className="flex flex-wrap gap-1.5">
                {group.items.map((item) => (
                  <span
                    key={`${title}-${group.label}-${item}`}
                    className={styles.chip}
                  >
                    {item}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

export function CharacteristicComparison({
  recommendation,
}: {
  recommendation: ProfileGameRecommendationItem;
}) {
  const sharedGroups: GroupedTokens[] = [
    { label: "Genres", items: recommendation.shared_genres },
    { label: "Categories", items: recommendation.shared_categories },
    { label: "Tags", items: recommendation.shared_tags },
  ];

  const clientOnlyGroups: GroupedTokens[] = [
    { label: "Genres", items: recommendation.missing_from_recommended_genres },
    {
      label: "Categories",
      items: recommendation.missing_from_recommended_categories,
    },
    { label: "Tags", items: recommendation.missing_from_recommended_tags },
  ];

  const peerOnlyGroups: GroupedTokens[] = [
    { label: "Genres", items: recommendation.extra_in_recommended_genres },
    {
      label: "Categories",
      items: recommendation.extra_in_recommended_categories,
    },
    { label: "Tags", items: recommendation.extra_in_recommended_tags },
  ];

  return (
    <div className="mt-3.5 space-y-3">
      <ComparisonSection
        title="Shared characteristics"
        emptyMessage="No shared genres, categories, or tags with your game."
        tone="shared"
        groups={sharedGroups}
      />

      <div className="grid gap-3 md:grid-cols-2">
        <ComparisonSection
          title="Only in your game"
          emptyMessage="None — every selected characteristic appears in this game."
          tone="clientOnly"
          groups={clientOnlyGroups}
        />
        <ComparisonSection
          title="Only in this game"
          emptyMessage="None — this game has no additional listed characteristics."
          tone="peerOnly"
          groups={peerOnlyGroups}
        />
      </div>
    </div>
  );
}
