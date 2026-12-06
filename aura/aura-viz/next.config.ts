import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // better-sqlite3 is a native module — keep it out of the bundler.
  serverExternalPackages: ["better-sqlite3"],
  devIndicators: { position: "bottom-right" },
  // The pages read these files at run time; make sure they are shipped with the server code.
  outputFileTracingIncludes: { "/*": ["./data/*.json"], "/**/*": ["./data/*.json"] },
  // The live chat is a Python function (api/aura.py). Vercel serves it in production; in local
  // development `scripts/dev_bot_server.py` serves it and this forwards the path there.
  async rewrites() {
    return process.env.NODE_ENV === "development"
      ? [{ source: "/api/aura", destination: "http://127.0.0.1:8787/api/aura" }]
      : [];
  },
  turbopack: {
    rules: {
      "*.css": { loaders: ["@tailwindcss/turbopack"], as: "*.css" },
    },
  },
};

export default nextConfig;
