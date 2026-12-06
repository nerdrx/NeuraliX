#pragma once

#include "server/status.hpp"

namespace neuralix::runtime {
class QuantDequantCache; // fwd — CacheModule reads its atomics
}

namespace neuralix::server {

// Built-in status modules (M5.6). Each renders one dashboard panel; see
// PLAN_STATUS_DASHBOARD.md. Register via the factories below.

// Live request: phase, tokens done/total, elapsed, tok/s, honest ETA
// (null until >=1 token sampled — never fabricated).
std::unique_ptr<StatusModule> make_request_module(const ServerStatus& st);

// Dequant cache pools: fill vs caps, hits/misses/evictions.
std::unique_ptr<StatusModule> make_cache_module(const runtime::QuantDequantCache& cache);

// Process: RSS, uptime, model identity.
std::unique_ptr<StatusModule> make_system_module(const ServerStatus& st);

// Recent finished requests (ring buffer).
std::unique_ptr<StatusModule> make_history_module(const ServerStatus& st);

// tok/s sparkline over recent polls (ASCII in HTML).
std::unique_ptr<StatusModule> make_throughput_module(const ServerStatus& st);

// Recent errors (ring buffer).
std::unique_ptr<StatusModule> make_error_module(const ServerStatus& st);

// Build info: version (NEURALIX_VERSION define or "dev"), config echo.
std::unique_ptr<StatusModule> make_info_module(const ServerStatus& st);

} // namespace neuralix::server