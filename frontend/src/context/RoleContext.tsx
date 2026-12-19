import { useMemo, useState, type ReactNode } from "react";
import {
  RoleContext,
  type WorkspaceRole,
} from "./role-context";

const STORAGE_KEY = "ccu-forecast-role";

function readStoredRole(): WorkspaceRole {
  try {
    return localStorage.getItem(STORAGE_KEY) === "client"
      ? "client"
      : "administrator";
  } catch {
    return "administrator";
  }
}

export function RoleProvider({ children }: { children: ReactNode }) {
  const [role, setRoleState] = useState<WorkspaceRole>(readStoredRole);

  const value = useMemo(
    () => ({
      role,
      setRole: (nextRole: WorkspaceRole) => {
        setRoleState(nextRole);
        try {
          localStorage.setItem(STORAGE_KEY, nextRole);
        } catch {
          /* The preview role remains in memory when storage is blocked. */
        }
      },
    }),
    [role],
  );

  return <RoleContext.Provider value={value}>{children}</RoleContext.Provider>;
}
