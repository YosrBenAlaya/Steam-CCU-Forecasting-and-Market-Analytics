import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { withFrontendModules } from "./vite-loader.mjs";

function makeDrafts(entries) {
  return entries.map(([month, avgPlayers], idx) => ({
    id: `row-${idx + 1}`,
    month,
    avgPlayers,
  }));
}

const TEST_REFERENCE_DATE = new Date(2026, 3, 15);

await withFrontendModules(
  ["/src/lib/observations.ts", "/src/components/ObservationForm.tsx"],
  async (observations, formModule) => {
    const {
      appendObservationDraft,
      createInitialDrafts,
      removeObservationDraft,
      updateObservationDraft,
      validatePredictionForm,
    } = observations;

    describe("Consecutive-month and observation validation", () => {
      it("accepts six consecutive months crossing a calendar year boundary", () => {
        const drafts = makeDrafts([
          ["2025-11", "1200"],
          ["2025-12", "1450"],
          ["2026-01", "1300"],
          ["2026-02", "1180"],
          ["2026-03", "1250"],
          ["2026-04", "1390"],
        ]);

        const result = validatePredictionForm("Cross-Year Game", drafts, {
          referenceDate: TEST_REFERENCE_DATE,
        });
        assert.equal(result.messages.length, 0);
        assert.deepEqual(result.fieldErrors.rows, {});
        assert.equal(result.fieldErrors.sequence, undefined);
        assert.deepEqual(result.request, {
          game_name: "Cross-Year Game",
          observations: [
            { month: "2025-11", avg_players: 1200 },
            { month: "2025-12", avg_players: 1450 },
            { month: "2026-01", avg_players: 1300 },
            { month: "2026-02", avg_players: 1180 },
            { month: "2026-03", avg_players: 1250 },
            { month: "2026-04", avg_players: 1390 },
          ],
        });
      });

      it("sorts out-of-order consecutive observations chronologically", () => {
        const drafts = makeDrafts([
          ["2026-02", "400"],
          ["2025-11", "100"],
          ["2026-04", "600"],
          ["2025-12", "200"],
          ["2026-03", "500"],
          ["2026-01", "300"],
        ]);

        const result = validatePredictionForm("Shuffled Game", drafts, {
          referenceDate: TEST_REFERENCE_DATE,
        });
        assert.equal(result.messages.length, 0);
        assert.deepEqual(
          result.request?.observations.map((item) => item.month),
          ["2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04"],
        );
      });

      it("rejects six scattered months with missing months", () => {
        const drafts = makeDrafts([
          ["2025-01", "100"],
          ["2025-03", "110"],
          ["2025-05", "120"],
          ["2025-07", "130"],
          ["2025-09", "140"],
          ["2025-11", "150"],
        ]);

        const result = validatePredictionForm("Scattered Game", drafts);
        assert.equal(result.request, null);
        assert.match(result.fieldErrors.sequence ?? "", /Missing/i);
        assert.match(result.fieldErrors.sequence ?? "", /February 2025/);
      });

      it("rejects duplicate months and highlights duplicate rows", () => {
        const drafts = makeDrafts([
          ["2025-11", "100"],
          ["2025-12", "110"],
          ["2025-12", "115"],
          ["2026-01", "120"],
          ["2026-02", "130"],
          ["2026-03", "140"],
        ]);

        const result = validatePredictionForm("Duplicate Game", drafts);
        assert.equal(result.request, null);
        assert.match(result.fieldErrors.sequence ?? "", /only once/i);
        assert.ok(result.fieldErrors.rows["row-2"]);
        assert.ok(result.fieldErrors.rows["row-3"]);
      });

      it("rejects fewer than six consecutive observations", () => {
        const drafts = makeDrafts([
          ["2025-11", "100"],
          ["2025-12", "110"],
          ["2026-01", "120"],
          ["2026-02", "130"],
          ["2026-03", "140"],
        ]);

        const result = validatePredictionForm("Short History", drafts);
        assert.equal(result.request, null);
        assert.match(
          result.fieldErrors.sequence ?? "",
          /At least 6 consecutive months are required/i,
        );
      });

      it("rejects negative, invalid CCU values, and invalid month formats", () => {
        const drafts = makeDrafts([
          ["2025-11", "-5"],
          ["2025-12", "1,200"],
          ["2026-13", "300"],
          ["2026-02", "Infinity"],
          ["2026-03", "100"],
          ["2026-04", "120"],
        ]);

        const result = validatePredictionForm("Bad Values", drafts);
        assert.equal(result.request, null);
        assert.match(result.fieldErrors.rows["row-1"] ?? "", /zero or greater/i);
        assert.match(result.fieldErrors.rows["row-2"] ?? "", /plain number/i);
        assert.match(result.fieldErrors.rows["row-3"] ?? "", /YYYY-MM/i);
        assert.match(result.fieldErrors.rows["row-4"] ?? "", /plain number/i);
      });
    });

    describe("Adding and removing observations", () => {
      it("appends the month after the latest chronological observation across year end", () => {
        const initial = makeDrafts([
          ["2025-12", "250"],
          ["2025-11", "200"],
        ]);

        const { drafts: next, added } = appendObservationDraft(initial);
        assert.equal(next.length, 3);
        assert.equal(added.month, "2026-01");
        assert.equal(added.avgPlayers, "");
      });

      it("does not emit misleading sequence errors while a newly added observation is pending", () => {
        const fiveMonths = makeDrafts([
          ["2025-11", "100"],
          ["2025-12", "110"],
          ["2026-01", "120"],
          ["2026-02", "130"],
          ["2026-03", "140"],
        ]);
        const { drafts: withAdded, added } = appendObservationDraft(fiveMonths);
        assert.equal(added.month, "2026-04");

        const pendingResult = validatePredictionForm("Pending Test", withAdded, {
          pendingIds: new Set([added.id]),
        });
        assert.equal(pendingResult.request, null);
        assert.equal(pendingResult.fieldErrors.sequence, undefined);
        assert.equal(pendingResult.fieldErrors.rows[added.id], undefined);

        const submittedIncomplete = validatePredictionForm("Pending Test", withAdded);
        assert.equal(submittedIncomplete.request, null);
        assert.ok(submittedIncomplete.fieldErrors.rows[added.id]);
      });

      it("updates validation cleanly when an observation is removed", () => {
        const sevenMonthsWithDuplicate = makeDrafts([
          ["2025-11", "100"],
          ["2025-12", "110"],
          ["2025-12", "115"],
          ["2026-01", "120"],
          ["2026-02", "130"],
          ["2026-03", "140"],
          ["2026-04", "150"],
        ]);

        const invalid = validatePredictionForm(
          "Editable Game",
          sevenMonthsWithDuplicate,
        );
        assert.equal(invalid.request, null);

        const cleaned = removeObservationDraft(sevenMonthsWithDuplicate, "row-3");
        assert.equal(cleaned.length, 6);

        const valid = validatePredictionForm("Editable Game", cleaned, {
          referenceDate: TEST_REFERENCE_DATE,
        });
        assert.equal(valid.messages.length, 0);
        assert.equal(valid.request?.observations.length, 6);
      });

      it("rejects stale historical observations and prefills recent months dynamically", () => {
        const refDate = new Date(2026, 11, 18);
        const initialDrafts = createInitialDrafts(refDate);
        assert.deepEqual(
          initialDrafts.map((item) => item.month),
          ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"],
        );

        const historicalDrafts = makeDrafts([
          ["2020-01", "100"],
          ["2020-02", "110"],
          ["2020-03", "120"],
          ["2020-04", "130"],
          ["2020-05", "140"],
          ["2020-06", "150"],
        ]);
        const rejectedOld = validatePredictionForm("Old Game", historicalDrafts, {
          referenceDate: refDate,
        });
        assert.equal(rejectedOld.request, null);
        assert.match(rejectedOld.fieldErrors.sequence ?? "", /Past-month predictions are disabled/i);
        assert.match(rejectedOld.fieldErrors.sequence ?? "", /January 2027/i);

        const { drafts: expanded, added } = appendObservationDraft(initialDrafts, refDate);
        assert.equal(expanded.length, 7);
        assert.equal(added.month, "2026-06");
      });

      it("updates a draft immutably and returns the updated entry", () => {
        const drafts = makeDrafts([
          ["2025-11", "100"],
          ["2025-12", ""],
        ]);

        const { drafts: nextDrafts, updated } = updateObservationDraft(
          drafts,
          "row-2",
          { avgPlayers: "250" },
        );
        assert.notEqual(nextDrafts, drafts);
        assert.equal(drafts[1].avgPlayers, "");
        assert.equal(nextDrafts[0], drafts[0]);
        assert.deepEqual(updated, {
          id: "row-2",
          month: "2025-12",
          avgPlayers: "250",
        });
        assert.deepEqual(nextDrafts[1], updated);

        const missing = updateObservationDraft(drafts, "missing-row", {
          avgPlayers: "300",
        });
        assert.equal(missing.updated, undefined);
        assert.deepEqual(missing.drafts, drafts);
      });

      it("renders ObservationForm cleanly for client and administrator views", () => {
        const clientHtml = renderToStaticMarkup(
          createElement(formModule.ObservationForm, { audience: "client" }),
        );
        assert.match(clientHtml, /Monthly history/);
        assert.match(clientHtml, /Request prediction/);
        assert.match(clientHtml, /Not checked/);
        assert.doesNotMatch(clientHtml, /API connected/);
        assert.doesNotMatch(clientHtml, /Service contract/);

        const adminHtml = renderToStaticMarkup(
          createElement(formModule.ObservationForm, {
            audience: "administrator",
          }),
        );
        assert.match(adminHtml, /Service contract/);
        assert.match(adminHtml, /Not checked/);
        assert.doesNotMatch(adminHtml, /API connected/);
      });
    });
  },
);
