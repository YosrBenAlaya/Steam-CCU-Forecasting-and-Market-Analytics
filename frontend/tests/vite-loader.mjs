import path from "node:path";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const TESTS_DIR = path.dirname(fileURLToPath(import.meta.url));
const FRONTEND_ROOT = path.resolve(TESTS_DIR, "..");

export async function withFrontendModules(modulePaths, run) {
  const server = await createServer({
    root: FRONTEND_ROOT,
    configFile: false,
    logLevel: "silent",
    server: { middlewareMode: true, hmr: false },
    appType: "custom",
    optimizeDeps: { noDiscovery: true },
  });

  try {
    const loaded = await Promise.all(
      modulePaths.map((modulePath) => server.ssrLoadModule(modulePath)),
    );
    await run(...loaded);
  } finally {
    await server.close();
  }
}
