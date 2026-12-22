import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./qa",
  timeout: 45000,
  workers: 1,
  retries: 0,
  outputDir: "../reports/verification/browser-artifacts",
  reporter: [
    ["list"],
    ["json", { outputFile: "../reports/verification/browser-assessment.json" }],
  ],
  use: {
    baseURL: "http://127.0.0.1:8766",
    viewport: { width: 1440, height: 1000 },
  },
  projects: [
    {
      name: "chromium",
      use: {
        browserName: "chromium",
        launchOptions: { args: ["--enable-unsafe-swiftshader"] },
      },
    },
    { name: "firefox", use: { browserName: "firefox" } },
    { name: "webkit", use: { browserName: "webkit" } },
  ],
  webServer: {
    command:
      "..\\.venv\\Scripts\\python.exe -X utf8 ..\\tests\\browser_server.py",
    url: "http://127.0.0.1:8766/health",
    reuseExistingServer: false,
    timeout: 30000,
  },
});
