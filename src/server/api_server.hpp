#pragma once

#include "server/chat_template.hpp"
#include "server/generator.hpp"
#include "server/http_server.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace neuralix::server {

// GenerationBackend abstracts "run the model" so the API layer is testable
// without a 33 GB GGUF: tests inject a fake, production injects RealBackend
// (Generator + BpeTokenizer + VocabData).
class GenerationBackend {
public:
    virtual ~GenerationBackend() = default;

    // Generate from prompt token ids. on_token fires per generated token
    // (streaming hook). Returns false on executor failure.
    virtual bool generate(const std::vector<int32_t>& prompt_tokens,
                          const GenerationConfig& cfg,
                          const std::function<void(int32_t)>& on_token,
                          GenerationResult* out) = 0;

    virtual std::vector<uint32_t> encode(const std::string& text) const = 0;
    virtual std::string decode(const std::vector<uint32_t>& ids) const = 0;
    virtual int32_t eos_id() const = 0;
    virtual std::string model_name() const = 0;
    virtual uint32_t vocab_size() const = 0;

    // M5.6: client-cancel channel, PER REQUEST (not global). Handlers acquire
    // a cancel token before generating and call request_cancel(token) when
    // their stream write fails (client gone); the backend aborts only the
    // generation owning that token. Safe under M6 concurrent serving:
    // cancelling request A never touches request B.
    // token 0 = "no scope" (backends that don't implement cancellation).
    virtual uint64_t reserve_cancel_token() { return 0; }
    virtual void request_cancel(uint64_t token) { (void)token; }
};

// Process-wide telemetry (served at GET /metrics).
struct Metrics {
    std::atomic<uint64_t> requests_total{0};
    std::atomic<uint64_t> tokens_generated{0};
    std::atomic<uint64_t> sse_streams{0};
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};

// Registers the OpenAI-compatible route set on `server`:
//   GET  /health
//   GET  /v1/models
//   GET  /metrics
//   POST /v1/chat/completions   (buffered JSON or SSE when stream=true)
//   POST /v1/completions        (raw text completion)
// Request parsing is strict: malformed JSON -> 400 with an OpenAI-style
// error object. Unknown fields are ignored (forward compatibility).
void register_api_routes(HttpServer& server,
                         std::shared_ptr<GenerationBackend> backend,
                         Metrics& metrics);

// Exposed for tests: parse + validate a chat/completions request body.
// Throws std::runtime_error (message -> 400 detail) on invalid input.
struct ChatRequest {
    std::string model;
    std::vector<ChatMessage> messages;
    bool stream = false;
    int max_tokens = 64;
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    uint32_t seed = 1234;
    std::string reasoning_effort; // "" = default
    std::string stop_seq;         // single stop string (extra stop token check)
};
ChatRequest parse_chat_request(const std::string& body);

// Exposed for tests: build the OpenAI response JSON for a finished generation.
std::string chat_completion_json(const std::string& id, const std::string& model,
                                 long created, const std::string& content,
                                 const std::string& finish_reason,
                                 uint32_t prompt_tokens, uint32_t completion_tokens);
std::string chat_chunk_json(const std::string& id, const std::string& model,
                            long created, const std::string& delta_content,
                            const std::string* finish_reason /*nullable*/);
std::string completion_json(const std::string& id, const std::string& model,
                            long created, const std::string& text,
                            const std::string& finish_reason);
std::string error_json(int code, const std::string& message);

} // namespace neuralix::server