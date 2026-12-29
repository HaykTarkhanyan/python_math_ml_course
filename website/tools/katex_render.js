// Reads [[tex, display], ...] as JSON from stdin, writes [{html} | {error}, ...] to stdout.
const katex = require("./katex.min.js");

let input = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => (input += chunk));
process.stdin.on("end", () => {
  const out = JSON.parse(input).map(([tex, displayMode]) => {
    try {
      return { html: katex.renderToString(tex, { displayMode, throwOnError: true, strict: false }) };
    } catch (e) {
      if (e instanceof katex.ParseError) return { error: e.message };
      throw e;
    }
  });
  process.stdout.write(JSON.stringify(out));
});
