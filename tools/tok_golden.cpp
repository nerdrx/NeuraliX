// Golden tokenizer comparison: NeuraliX BPE vs llama-server /tokenize.
// Usage: tok_golden <gguf_path> [port]
// Loads the vocab, tokenizes sample texts, queries the running llama-server
// /tokenize endpoint, and reports per-sample id-sequence agreement.
#include "server/tokenizer.hpp"
#include "server/bpe.hpp"
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include <curl/curl.h>

using namespace neuralix::server;

static size_t curl_write(void* ptr, size_t sz, size_t nm, void* ud) {
    static_cast<std::string*>(ud)->append(static_cast<char*>(ptr), sz * nm);
    return sz * nm;
}

// Query llama-server /tokenize; returns token ids (content array).
static std::vector<int> llama_tokenize(int port, const std::string& text) {
    std::string url = "http://127.0.0.1:" + std::to_string(port) + "/tokenize";
    // JSON-escape the text (minimal: quotes, backslashes, control chars)
    std::string esc;
    for (char c : text) {
        if (c == '"' || c == '\\') { esc.push_back('\\'); esc.push_back(c); }
        else if ((unsigned char)c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned char)c);
            esc += buf;
        } else esc.push_back(c);
    }
    std::string body = "{\"content\": \"" + esc + "\", \"with_added_tokens\": false, \"parse_special\": true}";

    CURL* curl = curl_easy_init();
    if (!curl) return {};
    std::string response;
    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 30L);
    CURLcode rc = curl_easy_perform(curl);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    if (rc != CURLE_OK) {
        std::cerr << "curl error: " << curl_easy_strerror(rc) << "\n";
        return {};
    }
    // Parse "tokens":[...] — minimal extraction (no JSON lib in-tree yet).
    std::vector<int> ids;
    size_t pos = response.find("\"tokens\"");
    if (pos == std::string::npos) {
        std::cerr << "no tokens field in: " << response.substr(0, 200) << "\n";
        return {};
    }
    pos = response.find('[', pos);
    if (pos == std::string::npos) return {};
    ++pos;
    while (pos < response.size() && response[pos] != ']') {
        if (response[pos] == '-' || (response[pos] >= '0' && response[pos] <= '9')) {
            size_t end = pos;
            while (end < response.size() && response[end] != ',' && response[end] != ']') ++end;
            ids.push_back(std::stoi(response.substr(pos, end - pos)));
            pos = end;
        } else ++pos;
    }
    return ids;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "usage: tok_golden <gguf> [port]\n"; return 2; }
    int port = argc > 2 ? std::atoi(argv[2]) : 18080;

    auto vocab = load_vocab_from_gguf(argv[1]);
    BpeTokenizer tok(vocab);

    const char* samples[] = {
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "neuralix inference engine",
        "  leading and trailing spaces  ",
        "multi\nline\ntext\r\nhere",
        "don't stop believing",
        "12345 67.89 -42",
        "你好，世界",
        "emoji: test",
        "The answer is 42. Really?",
    };
    int agree = 0, total = 0;
    for (const char* s : samples) {
        std::string text(s);
        auto mine = tok.encode(text);
        auto theirs = llama_tokenize(port, text);
        ++total;
        bool match = (mine.size() == theirs.size());
        if (match) {
            for (size_t i = 0; i < mine.size(); ++i) {
                if (mine[i] != (uint32_t)theirs[i]) { match = false; break; }
            }
        }
        std::printf("%-45s mine=%2zu theirs=%2zu %s\n", text.c_str(),
                    mine.size(), theirs.size(), match ? "MATCH" : "MISMATCH");
        if (!match && !theirs.empty()) {
            std::printf("   mine :");
            for (uint32_t id : mine) std::printf(" %u", id);
            std::printf("\n   theirs:");
            for (int id : theirs) std::printf(" %d", id);
            std::printf("\n");
        }
        if (match) ++agree;
    }
    std::printf("\n%s: %d/%d samples agree\n", agree == total ? "PASS" : "FAIL", agree, total);
    return agree == total ? 0 : 1;
}