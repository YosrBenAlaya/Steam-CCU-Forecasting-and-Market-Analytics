import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { withFrontendModules } from "./vite-loader.mjs";

await withFrontendModules(
  [
    "/src/lib/recommendations.ts",
    "/src/lib/api.ts",
    "/src/lib/navigation.ts",
    "/src/components/CharacteristicComparison.tsx",
    "/src/components/LifecycleCcuChart.tsx",
    "/src/components/MetadataMultiSelect.tsx",
    "/src/components/SteamHeaderImage.tsx",
    "/src/pages/RecommendationsPage.tsx",
    "/src/context/RoleContext.tsx",
    "/src/context/WorkspaceResultsContext.tsx",
    "/src/context/workspace-results-context.ts",
  ],
  async (
    recLib,
    apiLib,
    navLib,
    charMod,
    chartMod,
    selectMod,
    imageMod,
    pageMod,
    roleMod,
    workspaceMod,
    workspaceCtxMod,
  ) => {
    const {
      buildComparisonStateFromProfile,
      buildExpectedPostLaunchMonths,
      buildSteamHeaderImageUrls,
      computeSimilarityBreakdown,
      describeLaunchDateComparison,
      describePriceComparison,
      elapsedCompletedPostLaunchMonths,
      formatComparisonPeriodLabel,
      formatPriceUsd,
      isComparisonPeriodSupported,
      pickSupportedComparisonPeriod,
    } = recLib;
    const { ApiError, fetchMetadataOptions, fetchProfileRecommendations } = apiLib;
    const { NAV_ITEMS } = navLib;
    const { CharacteristicComparison } = charMod;
    const { LifecycleCcuChart } = chartMod;
    const { MetadataMultiSelect } = selectMod;
    const { SteamHeaderImage } = imageMod;
    const { RecommendationsPage } = pageMod;
    const { RoleProvider } = roleMod;
    const { WorkspaceResultsProvider } = workspaceMod;
    const { WORKSPACE_RESULTS_STORAGE_KEY } = workspaceCtxMod;

    describe("Recommendations formatting & lifecycle helpers", () => {
      it("formats prices and price/launch-date comparisons clearly", () => {
        assert.equal(formatPriceUsd(0), "Free ($0.00)");
        assert.equal(formatPriceUsd(19.99), "$19.99");
        assert.equal(formatPriceUsd(null), "Unknown");

        assert.equal(
          describePriceComparison({
            input_price: 19.99,
            recommended_price: 14.99,
            difference: -5,
            direction: "lower",
          }),
          "$5.00 lower than your game",
        );
        assert.equal(
          describePriceComparison({
            input_price: 0,
            recommended_price: 0,
            difference: 0,
            direction: "same",
          }),
          "Same price (Free ($0.00))",
        );
        assert.equal(
          describeLaunchDateComparison({
            input_launch_date: "2025-06-01",
            recommended_launch_date: "2023-06-01",
            difference_months: -24,
            difference_days: -731,
            relation: "earlier",
          }),
          "24 months earlier than your game",
        );
        assert.equal(formatComparisonPeriodLabel("12m"), "First 12 months");
      });

      it("builds official Steam CDN header URLs and exact weighted Jaccard field contributions", () => {
        const urls = buildSteamHeaderImageUrls(730);
        assert.deepEqual(urls, [
          "https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/730/header.jpg",
          "https://cdn.akamai.steamstatic.com/steam/apps/730/header.jpg",
        ]);
        assert.deepEqual(buildSteamHeaderImageUrls(0), []);
        assert.deepEqual(buildSteamHeaderImageUrls(-1), []);

        const breakdown = computeSimilarityBreakdown({
          app_id: 101,
          name: "Orbital Command",
          release_date: "2024-01-01",
          price: 9.99,
          genres: ["Strategy", "Indie"],
          categories: ["Single-player"],
          tags: ["Tactical"],
          has_ccu_history: true,
          similarity_score: 0.85,
          shared_genres: ["Strategy"],
          shared_categories: ["Single-player"],
          shared_tags: ["Tactical"],
          missing_from_recommended_genres: [],
          missing_from_recommended_categories: [],
          missing_from_recommended_tags: [],
          extra_in_recommended_genres: ["Indie"],
          extra_in_recommended_categories: [],
          extra_in_recommended_tags: [],
          price_comparison: {
            input_price: 14.99,
            recommended_price: 9.99,
            difference: -5,
            direction: "lower",
          },
          launch_date_comparison: {
            input_launch_date: "2025-01-15",
            recommended_launch_date: "2024-01-01",
            difference_months: -12,
            difference_days: -380,
            relation: "earlier",
          },
          explanation: "Shared genres: Strategy",
          ccu_history: [{ month: "2024-01", avg_players: 120 }],
        });
        assert.equal(breakdown.length, 3);
        assert.equal(breakdown[0].field, "tags");
        assert.equal(breakdown[0].contribution, 0.5);
        assert.equal(breakdown[1].field, "genres");
        assert.equal(breakdown[1].sharedCount, 1);
        assert.equal(breakdown[1].unionCount, 2);
        assert.equal(breakdown[1].contribution, 0.15);
        assert.equal(breakdown[2].field, "categories");
        assert.equal(breakdown[2].contribution, 0.2);

        const imgHtml = renderToStaticMarkup(
          createElement(SteamHeaderImage, {
            appId: 730,
            name: "Counter-Strike 2",
            rank: 1,
          }),
        );
        assert.match(
          imgHtml,
          /src="https:\/\/shared\.akamai\.steamstatic\.com\/store_item_assets\/steam\/apps\/730\/header\.jpg"/,
        );
        assert.match(imgHtml, /#1/);

        const fallbackHtml = renderToStaticMarkup(
          createElement(SteamHeaderImage, {
            appId: -1,
            name: "Missing Art",
            rank: 2,
          }),
        );
        assert.doesNotMatch(fallbackHtml, /<img /);
        assert.match(fallbackHtml, /Image unavailable/);
        assert.doesNotMatch(fallbackHtml, /AppID/);
      });

      it("computes elapsed completed months and auto-generated rows accurately", () => {
        const ref = new Date(2026, 3, 15); // April 15, 2026
        assert.equal(elapsedCompletedPostLaunchMonths("2026-04-16", ref), 0);
        assert.equal(elapsedCompletedPostLaunchMonths("2026-04-01", ref), 0);
        assert.equal(elapsedCompletedPostLaunchMonths("2026-03-10", ref), 1);
        assert.equal(elapsedCompletedPostLaunchMonths("2025-10-01", ref), 6);

        assert.equal(isComparisonPeriodSupported("6m", 6), true);
        assert.equal(isComparisonPeriodSupported("12m", 6), false);
        assert.equal(isComparisonPeriodSupported("all", 2), true);
        assert.equal(pickSupportedComparisonPeriod("12m", 4), "all");

        const rows6 = buildExpectedPostLaunchMonths("2025-10-15", "6m", ref);
        assert.deepEqual(rows6, [
          { offset: 0, month: "2025-10" },
          { offset: 1, month: "2025-11" },
          { offset: 2, month: "2025-12" },
          { offset: 3, month: "2026-01" },
          { offset: 4, month: "2026-02" },
          { offset: 5, month: "2026-03" },
        ]);
      });
    });

    describe("Profile recommendations API client", () => {
      it("parses valid metadata options and profile recommendation responses", async () => {
        const originalFetch = globalThis.fetch;
        let capturedRequestBody = null;
        try {
          globalThis.fetch = async (url, init) => {
            if (String(url).includes("metadata-options")) {
              return new Response(
                JSON.stringify({
                  genres: ["Action", "Strategy"],
                  categories: ["Single-player"],
                  tags: ["Tactical"],
                }),
                { status: 200, headers: { "Content-Type": "application/json" } },
              );
            }
            capturedRequestBody = JSON.parse(String(init?.body ?? "{}"));
            return new Response(
              JSON.stringify({
                input_profile: {
                  game_name: "Starlight",
                  launch_date: "2025-01-15",
                  price: 14.99,
                  genres: ["Strategy"],
                  categories: ["Single-player"],
                  tags: ["Tactical"],
                  monthly_ccu: [
                    { month: "2025-01", avg_players: 80 },
                    { month: "2025-02", avg_players: 0 },
                    { month: "2025-03", avg_players: 90 },
                    { month: "2025-04", avg_players: 100 },
                    { month: "2025-05", avg_players: 110 },
                    { month: "2025-06", avg_players: 120 },
                  ],
                },
                comparison_period: "6m",
                recommendations: [
                  {
                    app_id: 101,
                    name: "Orbital Command",
                    release_date: "2024-01-01",
                    price: 9.99,
                    genres: ["Strategy", "Indie"],
                    categories: ["Single-player"],
                    tags: ["Tactical"],
                    has_ccu_history: true,
                    similarity_score: 0.85,
                    shared_genres: ["Strategy"],
                    shared_categories: ["Single-player"],
                    shared_tags: ["Tactical"],
                    missing_from_recommended_genres: [],
                    missing_from_recommended_categories: [],
                    missing_from_recommended_tags: [],
                    extra_in_recommended_genres: ["Indie"],
                    extra_in_recommended_categories: [],
                    extra_in_recommended_tags: [],
                    price_comparison: {
                      input_price: 14.99,
                      recommended_price: 9.99,
                      difference: -5,
                      direction: "lower",
                    },
                    launch_date_comparison: {
                      input_launch_date: "2025-01-15",
                      recommended_launch_date: "2024-01-01",
                      difference_months: -12,
                      difference_days: -380,
                      relation: "earlier",
                    },
                    explanation: "Shared genres: Strategy",
                    ccu_history: [{ month: "2024-01", avg_players: 120 }],
                  },
                ],
                ccu_comparison: {
                  months: ["2024-01"],
                  series: [
                    {
                      app_id: 101,
                      name: "Orbital Command",
                      role: "recommended",
                      has_ccu_history: true,
                      observed_months: 1,
                      values: [120],
                    },
                  ],
                },
                lifecycle_ccu_comparison: {
                  period: "6m",
                  month_offsets: [0, 1, 2, 3, 4, 5],
                  client_month_count: 6,
                  all_recommended_common_max_offset: null,
                  coverage_note: "Aligned from M+0 to M+5.",
                  series: [
                    {
                      app_id: -1,
                      name: "Starlight",
                      role: "client",
                      release_date: "2025-01-15",
                      has_ccu_history: true,
                      has_release_date: true,
                      observed_months: 6,
                      skipped_pre_launch_months: 0,
                      values: [80, 0, 90, 100, 110, 120],
                    },
                    {
                      app_id: 101,
                      name: "Orbital Command",
                      role: "recommended",
                      release_date: "2024-01-01",
                      has_ccu_history: true,
                      has_release_date: true,
                      observed_months: 2,
                      skipped_pre_launch_months: 0,
                      values: [120, null, 0, null, null, null],
                    },
                  ],
                },
                warnings: [],
              }),
              { status: 200, headers: { "Content-Type": "application/json" } },
            );
          };

          const opts = await fetchMetadataOptions();
          assert.deepEqual(opts.genres, ["Action", "Strategy"]);

          const rec = await fetchProfileRecommendations({
            game_name: "Starlight",
            launch_date: "2025-01-15",
            price: 14.99,
            genres: ["Strategy"],
            categories: ["Single-player"],
            tags: ["Tactical"],
            monthly_ccu: [
              { month: "2025-01", avg_players: 80 },
              { month: "2025-02", avg_players: 0 },
              { month: "2025-03", avg_players: 90 },
              { month: "2025-04", avg_players: 100 },
              { month: "2025-05", avg_players: 110 },
              { month: "2025-06", avg_players: 120 },
            ],
            comparison_period: "6m",
          });
          assert.deepEqual(capturedRequestBody?.genres, ["Strategy"]);
          assert.deepEqual(capturedRequestBody?.categories, ["Single-player"]);
          assert.deepEqual(capturedRequestBody?.tags, ["Tactical"]);
          assert.equal(rec.recommendations.length, 1);
          assert.equal(rec.lifecycle_ccu_comparison.series[0].role, "client");
          assert.equal(rec.lifecycle_ccu_comparison.series[1].values[2], 0);
          assert.equal(rec.lifecycle_ccu_comparison.series[1].values[1], null);
        } finally {
          globalThis.fetch = originalFetch;
        }
      });

      it("throws ApiError on malformed profile response", async () => {
        const originalFetch = globalThis.fetch;
        try {
          globalThis.fetch = async () =>
            new Response(JSON.stringify({ bad: true }), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            });

          await assert.rejects(
            () =>
              fetchProfileRecommendations({
                launch_date: "2025-01-15",
                price: 10,
                genres: ["Action"],
                categories: ["Single-player"],
                tags: ["Tactical"],
                monthly_ccu: [],
                comparison_period: "6m",
              }),
            (err) => err instanceof ApiError && err.kind === "invalid_response",
          );
        } finally {
          globalThis.fetch = originalFetch;
        }
      });
    });

    describe("MetadataMultiSelect clickable chips", () => {
      it("renders catalog chips with highlighted selected state and no custom-add button", () => {
        const html = renderToStaticMarkup(
          createElement(MetadataMultiSelect, {
            id: "test-genres",
            label: "Genres",
            helperText: "Select genres.",
            searchPlaceholder: "Filter...",
            options: ["Action", "Indie", "Strategy"],
            selected: ["Strategy"],
            onChange: () => {},
          }),
        );
        assert.match(html, /aria-pressed="true"[^>]*>.*Strategy/);
        assert.match(html, /aria-pressed="false"[^>]*>.*Action/);
        assert.match(html, /1 selected/);
        assert.doesNotMatch(html, />Add<\/button>/);
      });
    });

    describe("LifecycleCcuChart rendering", () => {
      it("renders client series badge, coverage note, M+ ticks, and empty state cleanly", () => {
        const populatedHtml = renderToStaticMarkup(
          createElement(LifecycleCcuChart, {
            comparison: {
              period: "6m",
              month_offsets: [0, 1, 2, 3, 4, 5],
              client_month_count: 6,
              all_recommended_common_max_offset: null,
              coverage_note: "Aligned from launch month (M+0) through M+5.",
              series: [
                {
                  app_id: -1,
                  name: "Starlight",
                  role: "client",
                  release_date: "2025-01-15",
                  has_ccu_history: true,
                  has_release_date: true,
                  observed_months: 6,
                  skipped_pre_launch_months: 0,
                  values: [80, 0, 90, 100, 110, 120],
                },
                {
                  app_id: 101,
                  name: "Orbital Command",
                  role: "recommended",
                  release_date: "2024-01-01",
                  has_ccu_history: true,
                  has_release_date: true,
                  observed_months: 2,
                  skipped_pre_launch_months: 0,
                  values: [120, null, 0, null, null, null],
                },
              ],
            },
          }),
        );
        assert.match(populatedHtml, /Your game/);
        assert.match(populatedHtml, /Aligned from launch month \(M\+0\) through M\+5\./);
        assert.match(populatedHtml, /M\+0/);
        assert.match(populatedHtml, /M\+5/);
        assert.match(populatedHtml, /Orbital Command/);

        const emptyHtml = renderToStaticMarkup(
          createElement(LifecycleCcuChart, {
            comparison: {
              period: "6m",
              month_offsets: [],
              client_month_count: 0,
              all_recommended_common_max_offset: null,
              coverage_note: "No data.",
              series: [],
            },
          }),
        );
        assert.match(emptyHtml, /No post-launch CCU observations in this window/);
        assert.doesNotMatch(emptyHtml, /Calendar months/i);
      });
    });

    describe("RecommendationsPage refined workflow rendering", () => {
      it("renders updated labels, clickable metadata sections, period radios, CCU eligibility disclosure, and removes stale text", () => {
        const navItem = NAV_ITEMS.find((item) => item.to === "/recommendations");
        assert.equal(navItem?.label, "Game Comparison");

        const html = renderToStaticMarkup(
          createElement(RoleProvider, null, createElement(RecommendationsPage)),
        );
        assert.match(html, /Similar Game Comparison/);
        assert.match(html, /1\. Game details/);
        assert.match(html, /2\. Select genres, categories, and tags/);
        assert.match(html, /3\. Comparison period/);
        assert.match(html, /First 6 months/);
        assert.match(html, /First 12 months/);
        assert.match(html, /All available post-launch months/);
        assert.match(html, /Compare with 5 similar games/);
        assert.match(html, /historical post-launch CCU data/i);
        assert.match(html, /may affect similarity scores/i);
        assert.doesNotMatch(html, /Patch-note insights/);
        assert.doesNotMatch(html, /Calendar months/);
        assert.doesNotMatch(html, /Enter an exact game title/);
      });

      it("restores saved client profile, monthly CCU inputs, and Top 5 Similar Games on remount", () => {
        const originalSessionStorage = globalThis.sessionStorage;
        const map = new Map();
        const savedProfileResponse = {
          input_profile: {
            game_name: "Starlight Frontier",
            launch_date: "2025-01-15",
            price: 19.99,
            genres: ["Strategy"],
            categories: ["Single-player"],
            tags: ["Tactical"],
            monthly_ccu: [
              { month: "2025-01", avg_players: 120 },
              { month: "2025-02", avg_players: 0 },
              { month: "2025-03", avg_players: 140 },
              { month: "2025-04", avg_players: 150 },
              { month: "2025-05", avg_players: 160 },
              { month: "2025-06", avg_players: 170 },
            ],
          },
          comparison_period: "6m",
          recommendations: [
            {
              app_id: 101,
              name: "Orbital Command",
              release_date: "2024-01-01",
              price: 9.99,
              genres: ["Strategy"],
              categories: ["Single-player"],
              tags: ["Tactical"],
              has_ccu_history: true,
              similarity_score: 0.85,
              shared_genres: ["Strategy"],
              shared_categories: ["Single-player"],
              shared_tags: ["Tactical"],
              missing_from_recommended_genres: [],
              missing_from_recommended_categories: [],
              missing_from_recommended_tags: [],
              extra_in_recommended_genres: [],
              extra_in_recommended_categories: [],
              extra_in_recommended_tags: [],
              price_comparison: {
                input_price: 19.99,
                recommended_price: 9.99,
                difference: -10,
                direction: "lower",
              },
              launch_date_comparison: {
                input_launch_date: "2025-01-15",
                recommended_launch_date: "2024-01-01",
                difference_months: -12,
                difference_days: -380,
                relation: "earlier",
              },
              explanation: "Shared genres: Strategy",
              ccu_history: [{ month: "2024-01", avg_players: 200 }],
            },
          ],
          ccu_comparison: {
            months: ["2024-01"],
            series: [
              {
                app_id: 101,
                name: "Orbital Command",
                role: "recommended",
                has_ccu_history: true,
                observed_months: 1,
                values: [200],
              },
            ],
          },
          lifecycle_ccu_comparison: {
            period: "6m",
            month_offsets: [0, 1, 2, 3, 4, 5],
            client_month_count: 6,
            all_recommended_common_max_offset: null,
            coverage_note: "Aligned from launch month (M+0) through M+5.",
            series: [
              {
                app_id: -1,
                name: "Starlight Frontier",
                role: "client",
                release_date: "2025-01-15",
                has_ccu_history: true,
                has_release_date: true,
                observed_months: 6,
                skipped_pre_launch_months: 0,
                values: [120, 0, 140, 150, 160, 170],
              },
              {
                app_id: 101,
                name: "Orbital Command",
                role: "recommended",
                release_date: "2024-01-01",
                has_ccu_history: true,
                has_release_date: true,
                observed_months: 1,
                skipped_pre_launch_months: 0,
                values: [200, null, null, null, null, null],
              },
            ],
          },
          warnings: [],
        };

        const restored = buildComparisonStateFromProfile(savedProfileResponse);
        assert.equal(restored.gameName, "Starlight Frontier");
        assert.equal(restored.launchDate, "2025-01-15");
        assert.equal(restored.priceInput, "19.99");
        assert.deepEqual(restored.genres, ["Strategy"]);
        assert.deepEqual(restored.categories, ["Single-player"]);
        assert.deepEqual(restored.tags, ["Tactical"]);
        assert.equal(restored.comparisonPeriod, "6m");
        assert.equal(restored.ccuByMonth["2025-02"], "0");
        assert.equal(restored.ccuByMonth["2025-06"], "170");

        const nowIso = new Date().toISOString();
        map.set(
          WORKSPACE_RESULTS_STORAGE_KEY,
          JSON.stringify({
            forecast: {
              request: {
                game_name: "Starlight Frontier",
                observations: [
                  { month: "2025-01", avg_players: 120 },
                  { month: "2025-02", avg_players: 0 },
                  { month: "2025-03", avg_players: 140 },
                  { month: "2025-04", avg_players: 150 },
                  { month: "2025-05", avg_players: 160 },
                  { month: "2025-06", avg_players: 170 },
                ],
              },
              response: {
                game_name: "Starlight Frontier",
                input_month: "2025-06",
                prediction_month: "2025-07",
                predicted_avg_ccu: 175.5,
                consecutive_history_months: 6,
              },
              generatedAt: nowIso,
            },
            recommendation: {
              kind: "profile",
              response: savedProfileResponse,
              generatedAt: nowIso,
            },
          }),
        );

        globalThis.sessionStorage = {
          getItem: (key) => (map.has(key) ? map.get(key) : null),
          setItem: (key, val) => map.set(key, String(val)),
          removeItem: (key) => map.delete(key),
        };

        try {
          const html = renderToStaticMarkup(
            createElement(
              RoleProvider,
              null,
              createElement(
                WorkspaceResultsProvider,
                null,
                createElement(RecommendationsPage),
              ),
            ),
          );
          assert.match(html, /value="Starlight Frontier"/);
          assert.match(html, /value="2025-01-15"/);
          assert.match(html, /value="19\.99"/);
          assert.match(html, /aria-label="Average CCU for 2025-02 \(M\+1\)"[^>]*value="0"/);
          assert.match(html, /aria-label="Average CCU for 2025-06 \(M\+5\)"[^>]*value="170"/);
          assert.match(html, /Top 5 Similar Games/);
          assert.match(html, /Orbital Command/);
          assert.match(html, /85\.0% match/);
          assert.match(
            html,
            /src="https:\/\/shared\.akamai\.steamstatic\.com\/store_item_assets\/steam\/apps\/101\/header\.jpg"/,
          );
          assert.match(html, /Weighted similarity contribution/);
          assert.match(html, /1 genuine 0/);
        } finally {
          if (originalSessionStorage === undefined) {
            delete globalThis.sessionStorage;
          } else {
            globalThis.sessionStorage = originalSessionStorage;
          }
        }
      });
    });

    describe("CharacteristicComparison layout", () => {
      it("renders three distinct sections with restrained accents, counts, and responsive two-column grid", () => {
        const html = renderToStaticMarkup(
          createElement(CharacteristicComparison, {
            recommendation: {
              app_id: 101,
              name: "Orbital Command",
              release_date: "2024-01-01",
              price: 9.99,
              genres: ["Strategy", "Indie"],
              categories: ["Single-player", "Steam Cloud"],
              tags: ["Tactical", "Space"],
              has_ccu_history: true,
              similarity_score: 0.72,
              shared_genres: ["Strategy"],
              shared_categories: ["Single-player"],
              shared_tags: ["Tactical"],
              missing_from_recommended_genres: ["RPG"],
              missing_from_recommended_categories: [],
              missing_from_recommended_tags: ["Sci-Fi"],
              extra_in_recommended_genres: ["Indie"],
              extra_in_recommended_categories: ["Steam Cloud"],
              extra_in_recommended_tags: ["Space"],
              price_comparison: {
                input_price: 14.99,
                recommended_price: 9.99,
                difference: -5,
                direction: "lower",
              },
              launch_date_comparison: {
                input_launch_date: "2025-01-15",
                recommended_launch_date: "2024-01-01",
                difference_months: -12,
                difference_days: -380,
                relation: "earlier",
              },
              explanation: "Shared genres: Strategy",
              ccu_history: [{ month: "2024-01", avg_players: 120 }],
            },
          }),
        );

        assert.match(html, /Shared characteristics/);
        assert.match(html, /Only in your game/);
        assert.match(html, /Only in this game/);
        assert.match(html, /md:grid-cols-2/);
        assert.match(html, /border-l-sea\/75/);
        assert.match(html, /border-l-brass\/80/);
        assert.match(html, /border-l-\[#c4a7e7\]\/80/);
        assert.match(html, /RPG/);
        assert.match(html, /Sci-Fi/);
        assert.match(html, /Steam Cloud/);
        assert.match(html, /Space/);
        assert.doesNotMatch(html, /\(Genre\)/);
        assert.doesNotMatch(html, /\(Tag\)/);
      });

      it("renders clean empty messages when exclusive sets are empty", () => {
        const html = renderToStaticMarkup(
          createElement(CharacteristicComparison, {
            recommendation: {
              app_id: 202,
              name: "Exact Twin",
              release_date: "2024-01-01",
              price: 14.99,
              genres: ["Strategy"],
              categories: ["Single-player"],
              tags: ["Tactical"],
              has_ccu_history: true,
              similarity_score: 1,
              shared_genres: ["Strategy"],
              shared_categories: ["Single-player"],
              shared_tags: ["Tactical"],
              missing_from_recommended_genres: [],
              missing_from_recommended_categories: [],
              missing_from_recommended_tags: [],
              extra_in_recommended_genres: [],
              extra_in_recommended_categories: [],
              extra_in_recommended_tags: [],
              price_comparison: {
                input_price: 14.99,
                recommended_price: 14.99,
                difference: 0,
                direction: "same",
              },
              launch_date_comparison: {
                input_launch_date: "2024-01-01",
                recommended_launch_date: "2024-01-01",
                difference_months: 0,
                difference_days: 0,
                relation: "same",
              },
              explanation: "Shared genres: Strategy",
              ccu_history: [{ month: "2024-01", avg_players: 100 }],
            },
          }),
        );

        assert.match(html, /every selected characteristic appears in this game/);
        assert.match(html, /no additional listed characteristics/);
      });
    });
  },
);
