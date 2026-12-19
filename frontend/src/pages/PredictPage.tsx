import { ObservationForm } from "../components/ObservationForm";
import { PageHeader } from "../components/ui";
import { useRole } from "../context/role-context";

export function PredictPage() {
  const { role } = useRole();
  const isClient = role === "client";

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-line pb-5">
        <div className="min-w-0 flex-1 [&>header]:mb-0">
          <PageHeader
            kicker={isClient ? "Client" : "Administrator"}
            title="Predict"
            lede={
              isClient
                ? "Enter a display-only game name and six consecutive months of average CCU to forecast the following calendar month."
                : "Collect a display-only game name and consecutive monthly average CCU history for the existing forecasting API. Validation runs client-side before submission."
            }
          />
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-2 rounded-lg border border-line bg-panel px-3 py-2 font-mono text-[0.66rem] text-muted">
          <span className="text-steam-blue">6+ consecutive months</span>
          <span className="text-line">·</span>
          <span className="text-steam-green">1-month ahead</span>
          <span className="text-line">·</span>
          <span className="text-steam-orange">0 valid</span>
        </div>
      </div>

      <ObservationForm audience={isClient ? "client" : "administrator"} />
    </div>
  );
}
