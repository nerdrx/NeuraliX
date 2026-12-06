#include "server/status_modules.hpp"

#include <string>

#include "runtime/quant_cache.hpp"
#include "server/json.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

#ifndef NEURALIX_VERSION
#define NEURALIX_VERSION "dev"
#endif

namespace neuralix::server {

namespace {

// ---- shared helpers --------------------------------------------------------

std::string esc(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '&': out += "&amp;"; break;
            case '"': out += "&quot;"; break;
            default: out += c;
        }
    }
    return out;
}

double elapsed_sec(const std::chrono::steady_clock::time_point& start) {
    auto d = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double>(d).count();
}

// Panel wrapper: id="mod-<name>" so the shell's poller finds it; the
// optional `area` is a CSS grid-area id from the shell's fixed layout
// (request/throughput/server/cache/log/errors/build) — M5.9 predictability:
// every panel has ONE deterministic home, no auto-flow drift.
std::string panel(const std::string& name, const std::string& title,
                  const std::string& body, const std::string& area = std::string()) {
    std::string style = area.empty() ? std::string() : " style=\"grid-area:" + area + "\"";
    return "<div class=\"panel\"" + style + " id=\"mod-" + name + "\"><h2>" + title +
           "</h2>" + body + "</div>\n";
}

} // namespace

// ---- ServerStatus ring maintenance -----------------------------------------

void ServerStatus::record_request(const RequestRecord& r_in) {
    RequestRecord r = r_in;
    if (r.at_ms == 0) {
        r.at_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch())
                .count());
    }
    history.push_back(r);
    if (history.size() > kHistoryCap) {
        history.erase(history.begin(),
                      history.end() - static_cast<long>(kHistoryCap));
    }
    tokens_total.fetch_add(r.completion_tokens, std::memory_order_relaxed);
    prompt_tokens_total.fetch_add(r.prompt_tokens, std::memory_order_relaxed);
}

void ServerStatus::record_error(uint64_t request_id, const std::string& message) {
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::system_clock::now().time_since_epoch())
                  .count();
    errors.push_back(ErrorRecord{static_cast<uint64_t>(ms), request_id, message});
    if (errors.size() > kErrorCap) {
        errors.erase(errors.begin(),
                     errors.end() - static_cast<long>(kErrorCap));
    }
}

// ---- RequestModule ----------------------------------------------------------

class RequestModule : public StatusModule {
public:
    explicit RequestModule(const ServerStatus& st) : st_(&st) {}
    std::string name() const override { return "request"; }

    std::string json() const override {
        const RequestState& r = st_->req;
        int phase = r.phase.load();
        uint64_t done = r.tokens_done.load();
        uint64_t total = r.tokens_requested.load();
        double tps = r.tok_per_sec.load();
        JsonValue o = json_object();
        json_set(o, "id", json_int(static_cast<int>(r.id.load() % 2147483647)));
        json_set(o, "phase", json_int(phase));
        json_set(o, "phase_name",
                 json_str(phase == 1 ? "prefill"
                         : phase == 2 ? "decode"
                         : phase == 3 ? "done" : "idle"));
        json_set(o, "prompt_tokens", json_int(static_cast<int>(r.prompt_tokens.load())));
        json_set(o, "tokens_done", json_int(static_cast<int>(done)));
        json_set(o, "tokens_requested", json_int(static_cast<int>(total)));
        json_set(o, "tok_per_sec", json_num(tps));
        // Idle requests have a default (epoch) start time — report 0, not 56y.
        json_set(o, "elapsed_sec",
                 json_num(phase == static_cast<int>(RequestPhase::Idle)
                              ? 0.0
                              : elapsed_sec(r.start)));
        json_set(o, "cancel_requested",
                 json_bool(r.cancel_token.load() != 0));
        json_set(o, "cancel_token", json_int(static_cast<int>(r.cancel_token.load() % 2147483647)));
        // ETA only when we have a real rate and remaining work — never fake it.
        JsonValue eta = json_null();
        if (done > 0 && total > done && tps > 0.0) {
            eta = json_num(static_cast<double>(total - done) / tps);
        }
        json_set(o, "eta_sec", std::move(eta));
        return json_dump(o);
    }

    std::string html() const override {
        std::string body =
            "<div class=\"kv\"><span>phase</span><b id=\"rq-phase\">—</b></div>"
            "<div class=\"bar\"><div class=\"bar-fill\" id=\"rq-bar\"></div></div>"
            "<div class=\"kv\"><span>tokens</span><b id=\"rq-tok\">—</b></div>"
            "<div class=\"kv\"><span>speed</span><b id=\"rq-tps\">—</b></div>"
            "<div class=\"kv\"><span>eta</span><b id=\"rq-eta\">—</b></div>"
            "<script>window.__nx.request=function(d,el){"
            "el.querySelector('#rq-phase').textContent=d.phase_name;"
            "var p=d.tokens_requested>0?(100*d.tokens_done/d.tokens_requested):0;"
            "el.querySelector('#rq-bar').style.width=p.toFixed(1)+'%';"
            "el.querySelector('#rq-tok').textContent=d.tokens_done+' / '+d.tokens_requested;"
            "el.querySelector('#rq-tps').textContent=d.tok_per_sec>0?d.tok_per_sec.toFixed(2)+' tok/s':'—';"
            "el.querySelector('#rq-eta').textContent=d.eta_sec!=null?('est. '+Math.ceil(d.eta_sec)+'s'):'—';"
            "};</script>";
        return panel("request", "Current request", body, "request");
    }

private:
    const ServerStatus* st_;
};

// ---- CacheModule ------------------------------------------------------------

class CacheModule : public StatusModule {
public:
    explicit CacheModule(const runtime::QuantDequantCache& c) : cache_(&c) {}
    std::string name() const override { return "cache"; }

    std::string json() const override {
        JsonValue o = json_object();
        // Byte counters as doubles: exact for integers < 2^53, and json_int
        // (32-bit) would truncate multi-GB values.
        json_set(o, "big_bytes", json_num(static_cast<double>(cache_->big_bytes())));
        json_set(o, "small_bytes", json_num(static_cast<double>(cache_->small_bytes())));
        json_set(o, "capacity_bytes", json_num(static_cast<double>(cache_->capacity_bytes())));
        json_set(o, "hits", json_int(static_cast<int>(cache_->hits())));
        json_set(o, "misses", json_int(static_cast<int>(cache_->misses())));
        json_set(o, "evictions", json_int(static_cast<int>(cache_->evictions())));
        uint64_t tot = cache_->big_bytes() + cache_->small_bytes();
        uint64_t cap = cache_->capacity_bytes();
        json_set(o, "fill_pct", json_num(cap ? 100.0 * static_cast<double>(tot) / cap : 0.0));
        return json_dump(o);
    }

    std::string html() const override {
        std::string body =
            "<div class=\"bar\"><div class=\"bar-fill\" id=\"ca-bar\"></div></div>"
            "<div class=\"kv\"><span>used</span><b id=\"ca-used\">—</b></div>"
            "<div class=\"kv\"><span>hits / misses</span><b id=\"ca-hm\">—</b></div>"
            "<div class=\"kv\"><span>evictions</span><b id=\"ca-ev\">—</b></div>"
            "<script>window.__nx.cache=function(d,el){"
            "el.querySelector('#ca-bar').style.width=Math.min(100,d.fill_pct).toFixed(1)+'%';"
            "el.querySelector('#ca-used').textContent=(d.big_bytes/1048576).toFixed(0)+' / '+(d.capacity_bytes/1048576).toFixed(0)+' MB';"
            "el.querySelector('#ca-hm').textContent=d.hits+' / '+d.misses;"
            "el.querySelector('#ca-ev').textContent=d.evictions;"
            "};</script>";
        return panel("cache", "Dequant cache", body, "cache");
    }

private:
    const runtime::QuantDequantCache* cache_;
};

// ---- SystemModule -------------------------------------------------------------

class SystemModule : public StatusModule {
public:
    explicit SystemModule(const ServerStatus& st) : st_(&st) {}
    std::string name() const override { return "system"; }

    static long rss_kb() {
        std::ifstream f("/proc/self/statm");
        long size_pages = 0;
        if (f >> size_pages) return size_pages * 4; // pages -> KB (4K pages)
        return -1;
    }

    std::string json() const override {
        JsonValue o = json_object();
        json_set(o, "model", json_str(st_->model_name));
        json_set(o, "model_path", json_str(st_->model_path));
        json_set(o, "rss_mb", json_num(rss_kb() / 1024.0));
        json_set(o, "uptime_sec",
                 json_num(elapsed_sec(st_->boot)));
        json_set(o, "requests_total",
                 json_int(static_cast<int>(st_->requests_total.load())));
        json_set(o, "tokens_total",
                 json_int(static_cast<int>(st_->tokens_total.load())));
        json_set(o, "prompt_tokens_total",
                 json_int(static_cast<int>(st_->prompt_tokens_total.load())));
        return json_dump(o);
    }

    std::string html() const override {
        std::string body =
            "<div class=\"kv\"><span>model</span><b id=\"sy-model\">—</b></div>"
            "<div class=\"kv\"><span>rss</span><b id=\"sy-rss\">—</b></div>"
            "<div class=\"kv\"><span>uptime</span><b id=\"sy-up\">—</b></div>"
            "<div class=\"kv\"><span>requests</span><b id=\"sy-req\">—</b></div>"
            // llama-swap-style cumulative counters: prompt processing vs
            // token generation (llama-swap also shows cached-prefix tokens —
            // ours land with the M6 radix prefix cache, so no fake column).
            "<div class=\"kv\"><span>prompt tokens</span><b id=\"sy-ptok\">—</b></div>"
            "<div class=\"kv\"><span>generated</span><b id=\"sy-gtok\">—</b></div>"
            "<script>window.__nx.system=function(d,el){"
            "el.querySelector('#sy-model').textContent=d.model;"
            "el.querySelector('#sy-rss').textContent=d.rss_mb.toFixed(0)+' MB';"
            "el.querySelector('#sy-up').textContent=Math.round(d.uptime_sec)+'s';"
            "el.querySelector('#sy-req').textContent=d.requests_total;"
            "el.querySelector('#sy-ptok').textContent=(d.prompt_tokens_total||0).toLocaleString();"
            "el.querySelector('#sy-gtok').textContent=(d.tokens_total||0).toLocaleString();"
            "};</script>";
        return panel("system", "Server", body, "server");
    }

private:
    const ServerStatus* st_;
};

// ---- HistoryModule ------------------------------------------------------------

class HistoryModule : public StatusModule {
public:
    explicit HistoryModule(const ServerStatus& st) : st_(&st) {}
    std::string name() const override { return "history"; }

    std::string json() const override {
        JsonValue arr = json_array();
        for (const auto& r : st_->history) {
            JsonValue o = json_object();
            json_set(o, "id", json_int(static_cast<int>(r.id % 2147483647)));
            json_set(o, "at_ms", json_num(static_cast<double>(r.at_ms)));
            json_set(o, "source", json_str(r.source));
            json_set(o, "task", json_str(r.task));
            json_set(o, "prompt_tokens", json_int(static_cast<int>(r.prompt_tokens)));
            json_set(o, "completion_tokens", json_int(static_cast<int>(r.completion_tokens)));
            json_set(o, "latency_sec", json_num(r.latency_sec));
            json_set(o, "tok_per_sec", json_num(r.tok_per_sec));
            json_set(o, "prefill_sec", json_num(r.prefill_sec));
            json_set(o, "decode_sec", json_num(r.decode_sec));
            json_set(o, "finish", json_str(r.finish));
            json_push(arr, std::move(o));
        }
        return json_dump(arr);
    }

    std::string html() const override {
        // Verbose llama-swap-style log: ID, time, source, task, status,
        // prompt/gen tokens, prefill/decode split, duration.
        std::string body =
            "<div class=\"tablewrap\"><table><thead><tr>"
            "<th>ID</th><th>Time</th><th>Source</th><th>Task</th>"
            "<th>Status</th><th>Prompt</th><th>Gen</th>"
            "<th>Prefill</th><th>Decode</th><th>Dur</th>"
            "</tr></thead><tbody id=\"hi-body\"><tr><td class=\"dim\" colspan=\"10\">"
            "no requests yet</td></tr></tbody></table></div>"
            "<script>window.__nx.history=function(d,el){"
            "// innerHTML safe: same-origin /status JSON; fields are numeric,"
            "// timestamps, or internal strings (finish reason, task label,"
            "// peer ip:port) — never remote/untrusted input."
            "if(!d.length)return;"
            "function fmtT(ms){var t=new Date(ms);"
            "function p(n){return (n<10?'0':'')+n;}"
            "return p(t.getHours())+':'+p(t.getMinutes())+':'+p(t.getSeconds());}"
            "function fmtS(s){return s>0?s.toFixed(2)+'s':'—';}"
            "var rows=d.slice(-10).reverse().map(function(r){"
            "return '<tr><td>#'+r.id+'</td><td>'+fmtT(r.at_ms)+'</td>'"
            "+'<td class=\"dim\">'+(r.source||'—')+'</td>'"
            "+'<td>'+(r.task||'—')+'</td>'"
            "+'<td class=\"'+(r.finish==='stop'?'ok':'dim')+'\">'+r.finish+'</td>'"
            "+'<td>'+r.prompt_tokens+'</td><td>'+r.completion_tokens+'</td>'"
            "+'<td class=\"dim\">'+fmtS(r.prefill_sec)+'</td>'"
            "+'<td class=\"dim\">'+fmtS(r.decode_sec)+'</td>'"
            "+'<td>'+r.latency_sec.toFixed(1)+'s</td></tr>';});"
            "el.querySelector('#hi-body').innerHTML=rows.join('');"
            "};</script>";
        return panel("history", "Request log", body, "log");
    }

private:
    const ServerStatus* st_;
};

// ---- ThroughputModule -------------------------------------------------------------

class ThroughputModule : public StatusModule {
public:
    explicit ThroughputModule(const ServerStatus& st) : st_(&st) {}
    std::string name() const override { return "throughput"; }

    // Sample tok/s once per dashboard poll; keep last 60.
    void on_poll() override {
        samples_.push_back(st_->req.tok_per_sec.load());
        if (samples_.size() > 60) samples_.erase(samples_.begin());
    }

    std::string json() const override {
        JsonValue arr = json_array();
        for (double s : samples_) json_push(arr, json_num(s));
        return json_dump(arr);
    }

    std::string html() const override {
        std::string body =
            "<div class=\"spark\" id=\"tp-spark\">—</div>"
            "<div class=\"kv\"><span>current</span><b id=\"tp-cur\">—</b></div>"
            "<script>window.__nx.throughput=function(d,el){"
            "var max=Math.max(0.001,Math.max.apply(null,d.concat([0])));"
            "var bars='\\u2581';"
            "var idx=['\\u2581','\\u2582','\\u2583','\\u2584','\\u2585','\\u2586','\\u2587','\\u2588'];"
            "for(var i=0;i<d.length;i++){bars+=idx[Math.min(7,Math.round(7*d[i]/max))];}"
            "el.querySelector('#tp-spark').textContent=bars;"
            "el.querySelector('#tp-cur').textContent=(d.length?d[d.length-1]:0).toFixed(2)+' tok/s';"
            "};</script>";
        return panel("throughput", "Throughput (tok/s)", body, "throughput");
    }

private:
    const ServerStatus* st_;
    std::vector<double> samples_; // server-thread only (on_poll runs there)
};

// ---- ErrorModule -----------------------------------------------------------------

class ErrorModule : public StatusModule {
public:
    explicit ErrorModule(const ServerStatus& st) : st_(&st) {}
    std::string name() const override { return "errors"; }

    std::string json() const override {
        JsonValue arr = json_array();
        for (const auto& e : st_->errors) {
            JsonValue o = json_object();
            json_set(o, "at_ms", json_int(static_cast<int>(e.at_ms % 2147483647)));
            json_set(o, "request_id", json_int(static_cast<int>(e.request_id % 2147483647)));
            json_set(o, "message", json_str(e.message));
            json_push(arr, std::move(o));
        }
        return json_dump(arr);
    }

    std::string html() const override {
        std::string body =
            "<div id=\"er-body\" class=\"dim\">no errors</div>"
            "<script>window.__nx.errors=function(d,el){"
            "// innerHTML is safe here: `d` is our own /status JSON from the same"
            "// origin (localhost, single-user); error strings are internal"
            "// exception messages, never remote/untrusted input."
            "if(!d.length){el.querySelector('#er-body').innerHTML='<span class=\"dim\">no errors</span>';return;}"
            "el.querySelector('#er-body').innerHTML=d.slice(-5).reverse().map(function(e){"
            "return '<div class=\\\"err\\\">#'+e.request_id+': '+e.message+'</div>';"
            "}).join('');"
            "};</script>";
        return panel("errors", "Recent errors", body, "errors");
    }

private:
    const ServerStatus* st_;
};

// ---- InfoModule ---------------------------------------------------------------------

class InfoModule : public StatusModule {
public:
    explicit InfoModule(const ServerStatus& st) : st_(&st) {}
    std::string name() const override { return "info"; }

    std::string json() const override {
        JsonValue o = json_object();
        json_set(o, "version", json_str(NEURALIX_VERSION));
        json_set(o, "model", json_str(st_->model_name));
        json_set(o, "model_path", json_str(st_->model_path));
        return json_dump(o);
    }

    std::string html() const override {
        std::string body =
            "<div class=\"kv\"><span>version</span><b>" + std::string(NEURALIX_VERSION) +
            "</b></div>"
            "<div class=\"kv\"><span>model</span><b>" + esc(st_->model_name) + "</b></div>"
            "<div class=\"kv\"><span>path</span><b class=\"dim\">" +
            esc(st_->model_path) + "</b></div>";
        return panel("info", "Build", body, "build");
    }

private:
    const ServerStatus* st_;
};


std::unique_ptr<StatusModule> make_request_module(const ServerStatus& st) {
    return std::make_unique<RequestModule>(st);
}
std::unique_ptr<StatusModule> make_cache_module(const runtime::QuantDequantCache& c) {
    return std::make_unique<CacheModule>(c);
}
std::unique_ptr<StatusModule> make_system_module(const ServerStatus& st) {
    return std::make_unique<SystemModule>(st);
}
std::unique_ptr<StatusModule> make_history_module(const ServerStatus& st) {
    return std::make_unique<HistoryModule>(st);
}
std::unique_ptr<StatusModule> make_throughput_module(const ServerStatus& st) {
    return std::make_unique<ThroughputModule>(st);
}
std::unique_ptr<StatusModule> make_error_module(const ServerStatus& st) {
    return std::make_unique<ErrorModule>(st);
}
std::unique_ptr<StatusModule> make_info_module(const ServerStatus& st) {
    return std::make_unique<InfoModule>(st);
}

} // namespace neuralix::server