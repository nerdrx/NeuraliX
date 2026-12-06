#include "server/api_server.hpp"

#include "server/json.hpp"
#include "server/stream_parser.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <stdexcept>
#include <string>

namespace neuralix::server {

namespace {

std::atomic<uint64_t> g_id_counter{0};

std::string make_id(const char* prefix) {
    const uint64_t n = g_id_counter.fetch_add(1, std::memory_order_relaxed);
    return std::string(prefix) + std::to_string(static_cast<long>(std::time(nullptr))) +
           "-" + std::to_string(n);
}

long now_epoch() { return static_cast<long>(std::time(nullptr)); }

std::vector<uint32_t> to_u32(const std::vector<int32_t>& v) {
    return std::vector<uint32_t>(v.begin(), v.end());
}

std::string finish_reason_of(FinishReason r) {
    switch (r) {
        case FinishReason::StopToken: return "stop";
        case FinishReason::Aborted: return "abort";
        case FinishReason::MaxTokens: break;
    }
    return "length";
}

// ---- chat/completions request parsing -------------------------------------

ChatMessage parse_message(const JsonValue& m) {
    if (!m.is_object()) throw std::runtime_error("message must be an object");
    const JsonValue* role = m.find("role");
    const JsonValue* content = m.find("content");
    if (!role || !role->is_string()) {
        throw std::runtime_error("message missing string 'role'");
    }
    ChatMessage msg;
    msg.role = role->as_string();
    if (content && content->is_string()) {
        msg.content = content->as_string();
    } else if (content && content->is_array()) {
        // Media parts are out of scope for the serving path; accept
        // text-only part objects, reject anything else.
        for (const JsonValue& part : content->as_array()) {
            if (part.is_object() && part.find("type") &&
                part.find("type")->as_string() == "text" &&
                part.find("text") && part.find("text")->is_string()) {
                msg.content += part.find("text")->as_string();
            } else {
                throw std::runtime_error("unsupported content part (media out of scope)");
            }
        }
    } else if (content && content->is_null()) {
        // Allowed (assistant messages with tool calls may have null content).
    } else {
        throw std::runtime_error("message 'content' must be a string or array");
    }
    return msg;
}

} // namespace

ChatRequest parse_chat_request(const std::string& body) {
    const JsonValue v = json_parse(body);
    if (!v.is_object()) throw std::runtime_error("request body must be a JSON object");

    ChatRequest req;
    if (const JsonValue* m = v.find("model"); m && m->is_string()) {
        req.model = m->as_string();
    }
    if (const JsonValue* s = v.find("stream"); s) {
        if (!s->is_bool()) throw std::runtime_error("'stream' must be a boolean");
        req.stream = s->as_bool();
    }
    const JsonValue* mt = v.find("max_tokens");
    if (!mt) mt = v.find("max_completion_tokens");
    if (mt) {
        if (!mt->is_number() || mt->as_number() < 1 || mt->as_number() > 65536) {
            throw std::runtime_error("'max_tokens' out of range [1, 65536]");
        }
        req.max_tokens = mt->as_int(64);
    }
    if (const JsonValue* t = v.find("temperature"); t && t->is_number()) {
        req.temperature = static_cast<float>(t->as_number());
    }
    if (const JsonValue* k = v.find("top_k"); k && k->is_number()) {
        req.top_k = k->as_int(0);
    }
    if (const JsonValue* p = v.find("top_p"); p && p->is_number()) {
        req.top_p = static_cast<float>(p->as_number());
    }
    if (const JsonValue* mp = v.find("min_p"); mp && mp->is_number()) {
        req.min_p = static_cast<float>(mp->as_number());
    }
    if (const JsonValue* rp = v.find("repetition_penalty"); rp && rp->is_number()) {
        req.repetition_penalty = static_cast<float>(rp->as_number());
    }
    if (const JsonValue* sd = v.find("seed"); sd && sd->is_number()) {
        req.seed = static_cast<uint32_t>(sd->as_number());
    }
    if (const JsonValue* re = v.find("reasoning_effort"); re && re->is_string()) {
        req.reasoning_effort = re->as_string();
    }
    if (const JsonValue* st = v.find("stop"); st) {
        if (st->is_string()) req.stop_seq = st->as_string();
        else if (st->is_array() && !st->as_array().empty() &&
                 st->as_array()[0].is_string()) {
            req.stop_seq = st->as_array()[0].as_string();
        }
    }

    const JsonValue* msgs = v.find("messages");
    if (!msgs || !msgs->is_array() || msgs->as_array().empty()) {
        throw std::runtime_error("'messages' must be a non-empty array");
    }
    for (const JsonValue& m : msgs->as_array()) {
        req.messages.push_back(parse_message(m));
    }
    return req;
}

// ---- response builders ------------------------------------------------------

std::string chat_completion_json(const std::string& id, const std::string& model,
                                 long created, const std::string& content,
                                 const std::string& finish_reason,
                                 uint32_t prompt_tokens, uint32_t completion_tokens) {
    JsonValue root = json_object();
    json_set(root, "id", json_str(id));
    json_set(root, "object", json_str("chat.completion"));
    json_set(root, "created", json_int(static_cast<int>(created)));
    json_set(root, "model", json_str(model));
    JsonValue choices = json_array();
    JsonValue choice = json_object();
    json_set(choice, "index", json_int(0));
    JsonValue message = json_object();
    json_set(message, "role", json_str("assistant"));
    json_set(message, "content", json_str(content));
    json_set(choice, "message", message);
    json_set(choice, "finish_reason", json_str(finish_reason));
    json_push(choices, choice);
    json_set(root, "choices", choices);
    JsonValue usage = json_object();
    json_set(usage, "prompt_tokens", json_int(static_cast<int>(prompt_tokens)));
    json_set(usage, "completion_tokens", json_int(static_cast<int>(completion_tokens)));
    json_set(usage, "total_tokens",
             json_int(static_cast<int>(prompt_tokens + completion_tokens)));
    json_set(root, "usage", usage);
    return json_dump(root);
}

std::string chat_chunk_json(const std::string& id, const std::string& model,
                            long created, const std::string& delta_content,
                            const std::string* finish_reason) {
    JsonValue root = json_object();
    json_set(root, "id", json_str(id));
    json_set(root, "object", json_str("chat.completion.chunk"));
    json_set(root, "created", json_int(static_cast<int>(created)));
    json_set(root, "model", json_str(model));
    JsonValue choices = json_array();
    JsonValue choice = json_object();
    json_set(choice, "index", json_int(0));
    JsonValue delta = json_object();
    json_set(delta, "content", json_str(delta_content));
    json_set(choice, "delta", delta);
    if (finish_reason) {
        json_set(choice, "finish_reason", json_str(*finish_reason));
    } else {
        json_set(choice, "finish_reason", json_null());
    }
    json_push(choices, choice);
    json_set(root, "choices", choices);
    return json_dump(root);
}

std::string completion_json(const std::string& id, const std::string& model,
                            long created, const std::string& text,
                            const std::string& finish_reason) {
    JsonValue root = json_object();
    json_set(root, "id", json_str(id));
    json_set(root, "object", json_str("text_completion"));
    json_set(root, "created", json_int(static_cast<int>(created)));
    json_set(root, "model", json_str(model));
    JsonValue choices = json_array();
    JsonValue choice = json_object();
    json_set(choice, "index", json_int(0));
    json_set(choice, "text", json_str(text));
    json_set(choice, "finish_reason", json_str(finish_reason));
    json_push(choices, choice);
    json_set(root, "choices", choices);
    return json_dump(root);
}

std::string error_json(int code, const std::string& message) {
    JsonValue root = json_object();
    JsonValue err = json_object();
    json_set(err, "message", json_str(message));
    json_set(err, "type", json_str(code == 400 ? "invalid_request_error"
                                               : "server_error"));
    json_set(err, "code", json_int(code));
    json_set(root, "error", err);
    return json_dump(root);
}

// ---- route registration ------------------------------------------------------

void register_api_routes(HttpServer& server,
                         std::shared_ptr<GenerationBackend> backend,
                         Metrics& metrics) {
    server.route("GET", "/health",
                 [](const HttpRequest&, HttpResponse& res, SseStream&) {
                     res.set("content-type", "application/json");
                     res.body = R"({"status":"ok"})";
                     return 200;
                 });

    server.route("GET", "/v1/models",
                 [backend](const HttpRequest&, HttpResponse& res, SseStream&) {
                     JsonValue root = json_object();
                     json_set(root, "object", json_str("list"));
                     JsonValue data = json_array();
                     JsonValue m = json_object();
                     json_set(m, "id", json_str(backend->model_name()));
                     json_set(m, "object", json_str("model"));
                     json_set(m, "created", json_int(static_cast<int>(now_epoch())));
                     json_set(m, "owned_by", json_str("neuralix"));
                     json_push(data, m);
                     json_set(root, "data", data);
                     res.set("content-type", "application/json");
                     res.body = json_dump(root);
                     return 200;
                 });

    server.route("GET", "/metrics",
                 [&metrics](const HttpRequest&, HttpResponse& res, SseStream&) {
                     const double up = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - metrics.start).count();
                     JsonValue root = json_object();
                     json_set(root, "requests_total",
                              json_int(static_cast<int>(metrics.requests_total.load())));
                     json_set(root, "tokens_generated",
                              json_int(static_cast<int>(metrics.tokens_generated.load())));
                     json_set(root, "sse_streams",
                              json_int(static_cast<int>(metrics.sse_streams.load())));
                     char buf[32];
                     std::snprintf(buf, sizeof(buf), "%.3f", up);
                     json_set(root, "uptime_s", json_num(std::atof(buf)));
                     res.set("content-type", "application/json");
                     res.body = json_dump(root);
                     return 200;
                 });

    // ---- POST /v1/chat/completions ----------------------------------------
    server.route("POST", "/v1/chat/completions",
                 [backend, &metrics](const HttpRequest& req, HttpResponse& res,
                                     SseStream& sse) {
                     metrics.requests_total.fetch_add(1, std::memory_order_relaxed);
                     ChatRequest chat;
                     try {
                         chat = parse_chat_request(req.body);
                     } catch (const std::exception& e) {
                         res.set("content-type", "application/json");
                         res.body = error_json(400, e.what());
                         return 400;
                     }

                     // Render + tokenize the prompt.
                     std::string prompt_text;
                     try {
                         ChatTemplateOpts opts;
                         opts.reasoning_effort = chat.reasoning_effort;
                         prompt_text = render_chat(chat.messages, opts);
                     } catch (const std::exception& e) {
                         res.set("content-type", "application/json");
                         res.body = error_json(400, e.what());
                         return 400;
                     }
                     std::vector<uint32_t> prompt_ids = backend->encode(prompt_text);
                     std::vector<int32_t> prompt_tokens(prompt_ids.begin(),
                                                        prompt_ids.end());
                     if (prompt_tokens.empty()) {
                         res.set("content-type", "application/json");
                         res.body = error_json(400, "empty prompt after encoding");
                         return 400;
                     }

                     GenerationConfig cfg;
                     cfg.max_new_tokens = chat.max_tokens;
                     cfg.sampling.temperature = chat.temperature;
                     cfg.sampling.top_k = chat.top_k;
                     cfg.sampling.top_p = chat.top_p;
                     cfg.sampling.min_p = chat.min_p;
                     cfg.sampling.repetition_penalty = chat.repetition_penalty;
                     cfg.sampling.seed = chat.seed;
                     cfg.stop_tokens = {backend->eos_id()};
                     // M5.8: observability metadata for request history.
                     cfg.task = "chat";
                     cfg.source = req.peer;
                     // M5.6: per-request cancel token — this request's stream
                     // writes own it; cancelling it aborts ONLY this generation.
                     cfg.cancel_token = backend->reserve_cancel_token();

                     const std::string id = make_id("chatcmpl");
                     const long created = now_epoch();
                     const std::string model =
                         chat.model.empty() ? backend->model_name() : chat.model;

                     if (!chat.stream) {
                         // ---- buffered path --------------------------------
                         GenerationResult gen;
                         if (!backend->generate(prompt_tokens, cfg, nullptr, &gen)) {
                             res.set("content-type", "application/json");
                             res.body = error_json(500, "generation failed");
                             return 500;
                         }
                         metrics.tokens_generated.fetch_add(
                             gen.generated.size(), std::memory_order_relaxed);
                         // Split reasoning/content through the stream parser.
                         std::string reasoning, content;
                         StreamParser parser;
                         parser.on_reasoning = [&](const std::string& s) { reasoning += s; };
                         parser.on_content = [&](const std::string& s) { content += s; };
                         parser.feed(backend->decode(to_u32(gen.generated)));
                         parser.finish();
                         res.set("content-type", "application/json");
                         res.body = chat_completion_json(
                             id, model, created, content,
                             finish_reason_of(gen.finish),
                             static_cast<uint32_t>(prompt_tokens.size()),
                             static_cast<uint32_t>(gen.generated.size()));
                         return 200;
                     }

                     // ---- SSE streaming path --------------------------------
                     if (!sse.start()) return 500;
                     metrics.sse_streams.fetch_add(1, std::memory_order_relaxed);
                     StreamParser parser;
                     parser.on_content = [&](const std::string& s) {
                         if (s.empty()) return;
                         // Write failure = client gone: cancel OUR token only
                         // (concurrent requests keep generating, M5.6).
                         if (!sse.write_event(chat_chunk_json(id, model, created, s, nullptr))) {
                             backend->request_cancel(cfg.cancel_token);
                         }
                     };
                     parser.on_reasoning = [&](const std::string& s) {
                         if (s.empty()) return;
                         if (!sse.write_event(chat_chunk_json(id, model, created, s, nullptr))) {
                             backend->request_cancel(cfg.cancel_token);
                         }
                     };
                     GenerationResult gen;
                     bool ok = backend->generate(
                         prompt_tokens, cfg,
                         [&](int32_t tok) {
                             // Incremental decode: per-token text (UTF-8
                             // boundary splits across tokens are rare in
                             // Qwen vocab; acceptable for M5, M6 adds a
                             // proper incremental detokenizer).
                             const std::string piece =
                                 backend->decode({static_cast<uint32_t>(tok)});
                             parser.feed(piece);
                         },
                         &gen);
                     parser.finish();
                     if (!ok) {
                         sse.write_event(error_json(500, "generation failed"), "error");
                         sse.finish();
                         return 200; // headers already sent
                     }
                     metrics.tokens_generated.fetch_add(
                         gen.generated.size(), std::memory_order_relaxed);
                     const std::string fr = finish_reason_of(gen.finish);
                     sse.write_event(chat_chunk_json(id, model, created, "", &fr));
                     sse.write_event("[DONE]");
                     sse.finish();
                     return 200;
                 });

    // ---- POST /v1/completions (raw text) ------------------------------------
    server.route("POST", "/v1/completions",
                 [backend, &metrics](const HttpRequest& req, HttpResponse& res,
                                     SseStream&) {
                     metrics.requests_total.fetch_add(1, std::memory_order_relaxed);
                     JsonValue v;
                     try {
                         v = json_parse(req.body);
                     } catch (const std::exception& e) {
                         res.set("content-type", "application/json");
                         res.body = error_json(400, e.what());
                         return 400;
                     }
                     if (!v.is_object()) {
                         res.set("content-type", "application/json");
                         res.body = error_json(400, "request body must be a JSON object");
                         return 400;
                     }
                     std::string prompt;
                     if (const JsonValue* p = v.find("prompt"); p && p->is_string()) {
                         prompt = p->as_string();
                     }
                     if (prompt.empty()) {
                         res.set("content-type", "application/json");
                         res.body = error_json(400, "'prompt' must be a string");
                         return 400;
                     }
                     std::vector<uint32_t> ids = backend->encode(prompt);
                     std::vector<int32_t> prompt_tokens(ids.begin(), ids.end());
                     GenerationConfig cfg; // greedy default
                     if (const JsonValue* mt = v.find("max_tokens");
                         mt && mt->is_number()) {
                         cfg.max_new_tokens = mt->as_int(64);
                     }
                     // M5.8: observability metadata for request history.
                     cfg.task = "completion";
                     cfg.source = req.peer;
                     GenerationResult gen;
                     if (!backend->generate(prompt_tokens, cfg, nullptr, &gen)) {
                         res.set("content-type", "application/json");
                         res.body = error_json(500, "generation failed");
                         return 500;
                     }
                     metrics.tokens_generated.fetch_add(
                         gen.generated.size(), std::memory_order_relaxed);
                     const std::string model = backend->model_name();
                     res.set("content-type", "application/json");
                     res.body = completion_json(make_id("cmpl"), model, now_epoch(),
                                                backend->decode(to_u32(gen.generated)),
                                                finish_reason_of(gen.finish));
                     return 200;
                 });
}

} // namespace neuralix::server