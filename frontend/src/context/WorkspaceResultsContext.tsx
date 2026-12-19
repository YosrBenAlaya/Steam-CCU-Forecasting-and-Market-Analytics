import { useCallback, useMemo, useState, type ReactNode } from "react";
import type {
  GameRecommendationsResponse,
  PredictionRequestBody,
  PredictionResponse,
  ProfileRecommendationsResponse,
} from "../lib/api";
import {
  readStoredWorkspaceResults,
  WorkspaceResultsContext,
  writeStoredWorkspaceResults,
  type WorkspaceResultsSnapshot,
} from "./workspace-results-context";

export function WorkspaceResultsProvider({
  children,
}: {
  children: ReactNode;
}) {
  const [snapshot, setSnapshot] = useState<WorkspaceResultsSnapshot>(
    readStoredWorkspaceResults,
  );

  const saveForecast = useCallback(
    (request: PredictionRequestBody, response: PredictionResponse) => {
      setSnapshot((current) => {
        const next: WorkspaceResultsSnapshot = {
          ...current,
          forecast: {
            request,
            response,
            generatedAt: new Date().toISOString(),
          },
        };
        writeStoredWorkspaceResults(next);
        return next;
      });
    },
    [],
  );

  const saveRecommendation = useCallback(
    (response: GameRecommendationsResponse) => {
      setSnapshot((current) => {
        const next: WorkspaceResultsSnapshot = {
          ...current,
          recommendation: {
            response,
            generatedAt: new Date().toISOString(),
          },
        };
        writeStoredWorkspaceResults(next);
        return next;
      });
    },
    [],
  );

  const saveProfileRecommendation = useCallback(
    (response: ProfileRecommendationsResponse) => {
      setSnapshot((current) => {
        const next: WorkspaceResultsSnapshot = {
          ...current,
          recommendation: {
            kind: "profile",
            response,
            generatedAt: new Date().toISOString(),
          },
        };
        writeStoredWorkspaceResults(next);
        return next;
      });
    },
    [],
  );

  const clearResults = useCallback(() => {
    const empty: WorkspaceResultsSnapshot = {
      forecast: null,
      recommendation: null,
    };
    setSnapshot(empty);
    writeStoredWorkspaceResults(empty);
  }, []);

  const value = useMemo(
    () => ({
      latestForecast: snapshot.forecast,
      latestRecommendation: snapshot.recommendation,
      saveForecast,
      saveRecommendation,
      saveProfileRecommendation,
      clearResults,
    }),
    [
      clearResults,
      saveForecast,
      saveProfileRecommendation,
      saveRecommendation,
      snapshot,
    ],
  );

  return (
    <WorkspaceResultsContext.Provider value={value}>
      {children}
    </WorkspaceResultsContext.Provider>
  );
}
