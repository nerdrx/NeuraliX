#include "server/status.hpp"
#include "server/json.hpp"

#include <sys/time.h>

namespace neuralix::server {

namespace {

uint64_t now_ms() {
    struct timeval tv{};
    gettimeofday(&tv, nullptr);
    return static_cast<uint64_t>(tv.tv_sec) * 1000 + tv.tv_usec / 1000;
}

} // namespace

void StatusRegistry::add(std::unique_ptr<StatusModule> mod) {
    if (!mod) return;
    modules_.push_back(std::move(mod));
}

std::string StatusRegistry::json_all() const {
    JsonValue root = json_object();
    json_set(root, "ts", json_int(static_cast<int>(now_ms() % 2147483647)));
    JsonValue mods = json_object();
    for (const auto& m : modules_) {
        // Module fragments are already-dumped JSON objects; parse+merge so
        // the envelope stays well-formed even if a module misbehaves
        // (parse failure -> null fragment, never a broken document).
        try {
            JsonValue v = json_parse(m->json());
            json_set(mods, m->name(), std::move(v));
        } catch (...) {
            json_set(mods, m->name(), json_null());
        }
    }
    json_set(root, "modules", std::move(mods));
    return json_dump(root);
}

std::string StatusRegistry::html_all() const {
    std::string out = page_shell();
    const std::string marker = "{{MODULES}}";
    auto pos = out.find(marker);
    if (pos == std::string::npos) return out; // shell without marker: return as-is
    std::string frags;
    for (const auto& m : modules_) {
        frags += m->html();
    }
    out.replace(pos, marker.size(), frags);
    return out;
}

void StatusRegistry::poll_all() {
    for (auto& m : modules_) {
        m->on_poll();
    }
}

// ---------------------------------------------------------------------------
// Page shell: dark-themed, dependency-free, polls /status every 1.5 s.
// CSS classes modules may use: .panel, .panel h2, .bar, .bar-fill, .kv,
// .err, .ok. A <noscript> note explains the JSON endpoint.
// Layout rules (M5.8): panels must never force horizontal page scroll —
// grid children default to min-width:auto, so a wide table or long
// unbreakable path would blow out the whole page; minmax(0,1fr) +
// overflow:hidden on the panel contains every spill inside its card.
// ---------------------------------------------------------------------------
std::string page_shell() {
    return R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NeuraliX</title>
<!-- window.__nx init MUST precede the module fragments injected at the
     MODULES marker below: each module's inline script registers
     window.__nx.<name> at parse time. The original M5.6 layout initialized
     it AFTER the fragments, so every renderer threw "cannot set property of
     undefined" and panels stayed stuck on placeholders (only the
     server-side-rendered Build card showed data). NOTE: html_all() replaces
     the FIRST occurrence of the marker, so this comment must not contain
     the marker text literally. -->
<script>window.__nx = window.__nx || {};</script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { background:#0d1117; color:#c9d1d9; font:14px/1.5 system-ui,sans-serif;
         margin:0; padding:24px; }
  h1 { font-size:18px; color:#58a6ff; margin:0 0 4px; }
  .sub { color:#8b949e; font-size:12px; margin-bottom:20px; }
  /* M5.9 fixed layout: every panel has a deterministic grid-area (set by
     each module's panel(..., area) call). Predictable positions, no
     auto-flow drift, the request log gets the full-width primary row so
     its 10 columns are never cut. Grid children keep min-width:0 +
     overflow containment so nothing can blow out the page. */
  .grid { display:grid; gap:16px; align-items:stretch;
          grid-template-columns:repeat(12, minmax(0,1fr));
          grid-template-areas:
            "request request request throughput throughput server server server cache cache cache cache"
            "log log log log log log log log log log log log"
            "errors errors errors errors build build build build build build build build"; }
  #mod-request    { grid-area:request; }
  #mod-throughput { grid-area:throughput; }
  #mod-server     { grid-area:server; }
  #mod-cache      { grid-area:cache; }
  #mod-history    { grid-area:log; }
  #mod-errors     { grid-area:errors; }
  #mod-info       { grid-area:build; }
  .panel { background:#161b22; border:1px solid #30363d; border-radius:8px;
           padding:16px; min-width:0; overflow:hidden;
           display:flex; flex-direction:column; }
  .panel h2 { font-size:12px; text-transform:uppercase; letter-spacing:.08em;
              color:#8b949e; margin:0 0 12px; padding-bottom:8px;
              border-bottom:1px solid #21262d; }
  .panel > :last-child { margin-top:auto; }
  .bar { background:#21262d; border-radius:4px; height:10px; overflow:hidden; }
  .bar-fill { background:linear-gradient(90deg,#1f6feb,#58a6ff); height:100%;
              width:0%; transition:width .4s; }
  .kv { display:flex; justify-content:space-between; gap:12px; padding:3px 0;
        font-variant-numeric:tabular-nums; }
  .kv > span { flex:0 0 auto; color:#8b949e; }
  .kv > b { flex:0 1 auto; min-width:0; color:#e6edf3; font-weight:600;
            text-align:right; overflow:hidden; text-overflow:ellipsis;
            white-space:nowrap; }
  .err { color:#f85149; }
  .ok { color:#3fb950; }
  .dim { color:#8b949e; }
  .tablewrap { overflow-x:auto; max-width:100%; }
  table { width:100%; border-collapse:collapse; font-size:12px;
          white-space:nowrap; }
  th { color:#8b949e; font-weight:600; text-transform:uppercase;
       font-size:11px; letter-spacing:.05em; }
  td,th { text-align:left; padding:5px 8px; border-bottom:1px solid #21262d; }
  tbody tr:hover { background:#1c2129; }
  .spark { font-family:monospace; white-space:pre; color:#58a6ff;
           max-width:100%; overflow:hidden; }
  /* Narrow: stack everything, one card per row, natural height. */
  @media (max-width:900px) {
    body { padding:12px; }
    .grid { grid-template-columns:1fr;
            grid-template-areas:"request" "throughput" "server" "cache"
                                "log" "errors" "build"; }
    .panel { overflow:visible; }
  }
</style>
</head>
<body>
<h1>NeuraliX <span class="dim">live status</span></h1>
<div class="sub">auto-refresh 1.5s &middot; <a style="color:#58a6ff" href="/status">/status JSON</a>
<noscript> &middot; <span class="err">JS disabled — poll /status directly</span></noscript></div>
<div class="grid" id="panels">
{{MODULES}}
</div>
<script>
window.__nx = window.__nx || {}; // per-panel renderers register here
async function poll() {
  try {
    const r = await fetch('/status', {cache: 'no-store'});
    const j = await r.json();
    for (const [name, data] of Object.entries(j.modules || {})) {
      const el = document.getElementById('mod-' + name);
      const fn = window.__nx[name];
      if (el && fn) {
        try { fn(data, el); } catch (e) { /* per-panel errors don't kill the page */ }
      }
    }
  } catch (e) { /* server busy/blocked — next tick retries */ }
  setTimeout(poll, 1500);
}
poll();
</script>
</body>
</html>
)HTML";
}

} // namespace neuralix::server