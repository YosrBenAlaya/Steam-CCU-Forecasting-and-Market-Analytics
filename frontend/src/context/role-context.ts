import { createContext, useContext } from "react";

export type WorkspaceRole = "administrator" | "client";

export type RoleContextValue = {
  role: WorkspaceRole;
  setRole: (role: WorkspaceRole) => void;
};

export const RoleContext = createContext<RoleContextValue | null>(null);

export function useRole(): RoleContextValue {
  const value = useContext(RoleContext);
  if (!value) {
    throw new Error("useRole must be used within RoleProvider.");
  }
  return value;
}
