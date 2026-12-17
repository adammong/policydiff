import { copyFileSync } from "node:fs";
for (const [src, out] of [
  ["compare.js", "compare.js"],
  ["compare.css", "compare.css"],
  ["dependencies.md", "compare-LICENSE.txt"],
]) {
  copyFileSync("dist/" + src, "../policydiff/" + out);
}
