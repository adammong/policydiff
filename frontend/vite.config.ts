import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwind from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwind()],
  define: { "process.env.NODE_ENV": JSON.stringify("production") },
  build: {
    lib: {
      entry: "src/main.tsx",
      name: "PolicyDiffViewer",
      formats: ["iife"],
      fileName: () => "compare.js",
      cssFileName: "compare",
    },
    license: { fileName: "dependencies.md" },
  },
});
