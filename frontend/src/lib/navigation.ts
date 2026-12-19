import type { ComponentType, SVGProps } from "react";
import {
  AnalysisIcon,
  OverviewIcon,
  PredictIcon,
  RecommendIcon,
  ReportsIcon,
} from "../components/Icons";
import type { WorkspaceRole } from "../context/role-context";

export type NavItem = {
  to: string;
  label: string;
  end?: boolean;
  roles: WorkspaceRole[];
  icon: ComponentType<SVGProps<SVGSVGElement>>;
};

export const NAV_ITEMS: NavItem[] = [
  {
    to: "/",
    label: "Overview",
    end: true,
    roles: ["administrator"],
    icon: OverviewIcon,
  },
  {
    to: "/analysis",
    label: "Data Analysis",
    roles: ["administrator"],
    icon: AnalysisIcon,
  },
  {
    to: "/predict",
    label: "Predict",
    roles: ["administrator", "client"],
    icon: PredictIcon,
  },
  {
    to: "/recommendations",
    label: "Game Comparison",
    roles: ["administrator", "client"],
    icon: RecommendIcon,
  },
  {
    to: "/reports",
    label: "Reports",
    roles: ["administrator", "client"],
    icon: ReportsIcon,
  },
];

export function navItemsFor(role: WorkspaceRole): NavItem[] {
  return NAV_ITEMS.filter((item) => item.roles.includes(role));
}
