import { mkdir, copyFile } from "node:fs/promises";
await mkdir("web/vendor", { recursive: true });
await copyFile(
  "node_modules/lucide/dist/umd/lucide.min.js",
  "web/vendor/lucide.min.js",
);
await copyFile("node_modules/lucide/LICENSE", "web/vendor/LUCIDE-LICENSE.txt");
