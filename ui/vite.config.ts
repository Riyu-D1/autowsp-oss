import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const apiTarget = "http://127.0.0.1:8765";
const apiPaths = ["/health", "/methods", "/jobs", "/results"];

export default defineConfig({
  plugins: [react()],
  base: "/",
  build: {
    outDir: "dist",
    emptyOutDir: true,
    chunkSizeWarningLimit: 1600,
  },
  server: {
    port: 5173,
    proxy: Object.fromEntries(apiPaths.map((path) => [path, apiTarget])),
  },
  preview: {
    port: 4173,
    proxy: Object.fromEntries(apiPaths.map((path) => [path, apiTarget])),
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test.setup.ts"],
  },
});
