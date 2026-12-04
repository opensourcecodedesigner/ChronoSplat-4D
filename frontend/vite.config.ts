import { defineConfig } from "vite";

export default defineConfig({
  server: {
    port: 5173,
    watch: {
      ignored: ["**/public/*.c4d", "**/outputs/**", "**/uploads/**"]
    },
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp"
    },
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8765",
        changeOrigin: true
      },
      "/health": {
        target: "http://127.0.0.1:8765",
        changeOrigin: true
      },
      "/ws": {
        target: "ws://127.0.0.1:8765",
        ws: true
      }
    }
  },
  build: {
    target: "es2022"
  }
});
