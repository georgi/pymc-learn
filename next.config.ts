import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "export",
  basePath: "/pymc-learn",
  images: { unoptimized: true },
};

export default nextConfig;
