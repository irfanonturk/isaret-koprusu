import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  timeout: 30000,
  workers: 1,
  retries: 0,
  outputDir: "../reports/browser/artifacts",
  reporter: [
    ["list"],
    ["json", { outputFile: "../reports/browser/results.json" }],
  ],
  use: {
    baseURL: "http://127.0.0.1:8766",
    viewport: { width: 1440, height: 1100 },
    permissions: ["camera", "microphone"],
    launchOptions: {
      args: [
        "--use-fake-device-for-media-stream",
        "--use-fake-ui-for-media-stream",
        "--autoplay-policy=no-user-gesture-required",
        "--enable-unsafe-swiftshader",
      ],
    },
  },
  webServer: {
    command:
      "..\\.venv\\Scripts\\python.exe -X utf8 ..\\tests\\browser_server.py",
    url: "http://127.0.0.1:8766/health",
    reuseExistingServer: false,
    timeout: 30000,
  },
});
