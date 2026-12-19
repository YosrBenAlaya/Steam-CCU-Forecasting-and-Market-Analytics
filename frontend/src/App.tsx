import type { ReactNode } from "react";
import { Link, Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/AppShell";
import { useRole } from "./context/role-context";
import { AnalysisPage } from "./pages/AnalysisPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PredictPage } from "./pages/PredictPage";
import { RecommendationsPage } from "./pages/RecommendationsPage";
import { ReportsPage } from "./pages/ReportsPage";

function HomePage() {
  const { role } = useRole();
  if (role === "client") {
    return <Navigate to="/predict" replace />;
  }
  return <OverviewPage />;
}

function RequireAdministrator({ children }: { children: ReactNode }) {
  const { role } = useRole();
  if (role !== "administrator") {
    return <Navigate to="/predict" replace />;
  }
  return children;
}

function NotFoundPage() {
  return (
    <section className="panel max-w-xl p-6">
      <p className="text-xs font-semibold tracking-[0.16em] text-accent uppercase">
        Missing page
      </p>
      <h1 className="mt-2 font-display text-3xl text-ink">
        That section is not on this desk.
      </h1>
      <p className="mt-3 text-sm leading-relaxed text-muted">
        The dashboard covers overview, data analysis, prediction, game comparison,
        and reports.
      </p>
      <div className="mt-5">
        <Link
          to="/"
          className="inline-flex h-10 items-center justify-center rounded-xl bg-accent-strong px-3.5 text-sm font-semibold text-white"
        >
          Back to the desk
        </Link>
      </div>
    </section>
  );
}

export default function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<HomePage />} />
        <Route
          path="analysis"
          element={
            <RequireAdministrator>
              <AnalysisPage />
            </RequireAdministrator>
          }
        />
        <Route path="predict" element={<PredictPage />} />
        <Route path="recommendations" element={<RecommendationsPage />} />
        <Route path="reports" element={<ReportsPage />} />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  );
}
