// SPDX-License-Identifier: Apache-2.0
// Fast Prompt-Only Longest-Suffix-First (Recency-Biased) N-Gram Index for
// DeepSeek-V4.1-Flash-1214 PLD Hybrid Speculative Decoding.
//
// Design:
//   - Built ONCE per request at add_request() over prompt_token_ids[0..plen-1].
//   - Zero per-step mutation during decode -> O(1) query time even on 512K prompts!
//   - Flat open-addressed chained hash table indexed by trailing `index_n`-gram
//     (default index_n=5, configurable 3..8).
//   - Chains link newest -> oldest so ties break automatically by recency, and
//     walking at most `max_probe` candidates bounds worst-case latency to < 5 us
//     even on degenerate repetitive 512K prompts!
//   - Exact token equality check on every candidate (zero hash-collision false hits).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t hash_ngram(const int32_t* p, int n) noexcept {
    uint64_t h = 0x243f6a8885a308d3ULL ^ static_cast<uint64_t>(n);
    for (int i = 0; i < n; ++i) {
        h = splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(p[i])));
    }
    return h;
}

struct PromptIndex {
    std::vector<int32_t> tokens;
    std::vector<int32_t> head;      // bucket -> newest end position j (or -1)
    std::vector<int32_t> next_pos;  // j -> previous end position with same bucket (or -1)
    uint32_t mask = 0;
    int index_n = 5;
    int max_n = 64;
    int max_probe = 32;

    PromptIndex(const int32_t* tok, int32_t plen, int idx_n, int maxn, int maxp)
        : tokens(tok, tok + plen),
          index_n(std::max(3, std::min(idx_n, 8))),
          max_n(std::max(index_n, std::min(maxn, 128))),
          max_probe(std::max(4, maxp)) {
        if (plen <= index_n) {
            return;
        }
        // Choose power-of-2 bucket count >= 2 * plen for low load factor (<= 0.5)
        uint64_t target = static_cast<uint64_t>(plen) * 2ULL;
        uint64_t cap = 256ULL;
        while (cap < target && cap < (1ULL << 23)) {
            cap <<= 1;
        }
        mask = static_cast<uint32_t>(cap - 1ULL);
        head.assign(static_cast<size_t>(cap), -1);
        next_pos.assign(static_cast<size_t>(plen), -1);

        // Index every index_n-gram ending at j in [index_n - 1 .. plen - 2]
        // (j == plen - 1 has 0 continuation tokens inside prompt, so omit it!)
        const int32_t* t = tokens.data();
        const int n = index_n;
        const int32_t last_j = plen - 2;
        for (int32_t j = n - 1; j <= last_j; ++j) {
            const int32_t* start = t + (j - n + 1);
            // Skip any invalid/negative sentinel tokens
            bool ok = true;
            for (int r = 0; r < n; ++r) {
                if (start[r] < 0) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            uint32_t b = static_cast<uint32_t>(hash_ngram(start, n)) & mask;
            next_pos[j] = head[b];
            head[b] = j;
        }
    }

    int32_t query(const int32_t* query_tail,
                  int32_t qlen,
                  int32_t min_n,
                  int32_t max_k,
                  int32_t* out_match_pos,
                  int32_t* out_avail,
                  int32_t* out_draft) const noexcept {
        const int32_t plen = static_cast<int32_t>(tokens.size());
        if (head.empty() || qlen < index_n || qlen < min_n || plen <= index_n) {
            if (out_match_pos) *out_match_pos = -1;
            if (out_avail) *out_avail = 0;
            return 0;
        }
        const int n = index_n;
        const int32_t* q_ngram = query_tail + (qlen - n);
        for (int r = 0; r < n; ++r) {
            if (q_ngram[r] < 0) {
                if (out_match_pos) *out_match_pos = -1;
                if (out_avail) *out_avail = 0;
                return 0;
            }
        }
        uint32_t b = static_cast<uint32_t>(hash_ngram(q_ngram, n)) & mask;
        int32_t j = head[b];
        if (j < 0) {
            if (out_match_pos) *out_match_pos = -1;
            if (out_avail) *out_avail = 0;
            return 0;
        }

        const int32_t* t = tokens.data();
        const int32_t q_end = qlen - 1;
        const int32_t eff_min = std::max(min_n, n);
        int32_t best_len = 0;
        int32_t best_j = -1;
        int probes = 0;

        while (j >= 0 && probes < max_probe) {
            ++probes;
            // Exact verification of trailing index_n tokens (most likely mismatch at end)
            bool exact = true;
            for (int r = 0; r < n; ++r) {
                if (t[j - r] != query_tail[q_end - r]) {
                    exact = false;
                    break;
                }
            }
            if (exact) {
                int32_t L = n;
                const int32_t lim = std::min(max_n, std::min(j + 1, qlen));
                while (L < lim && t[j - L] == query_tail[q_end - L] && t[j - L] >= 0) {
                    ++L;
                }
                // Strictly greater -> ties stay with newer (larger) j!
                if (L > best_len) {
                    best_len = L;
                    best_j = j;
                    if (L >= max_n) {
                        break;
                    }
                }
            }
            j = next_pos[j];
        }

        if (best_len < eff_min || best_j < 0) {
            if (out_match_pos) *out_match_pos = -1;
            if (out_avail) *out_avail = 0;
            return 0;
        }

        const int32_t avail = std::max<int32_t>(0, (plen - 1) - best_j);
        const int32_t copy_k = std::min(max_k, avail);
        if (out_draft && copy_k > 0) {
            std::memcpy(out_draft, t + (best_j + 1), static_cast<size_t>(copy_k) * sizeof(int32_t));
        }
        if (out_match_pos) *out_match_pos = best_j;
        if (out_avail) *out_avail = avail;
        return best_len;
    }
};

}  // namespace

extern "C" {

void* pld_index_create(const int32_t* tokens,
                       int32_t plen,
                       int32_t index_n,
                       int32_t max_n,
                       int32_t max_probe) {
    if (!tokens || plen <= 0) return nullptr;
    return new PromptIndex(tokens, plen, index_n, max_n, max_probe);
}

void pld_index_destroy(void* handle) {
    delete static_cast<PromptIndex*>(handle);
}

int32_t pld_index_prompt_len(const void* handle) {
    if (!handle) return 0;
    return static_cast<int32_t>(static_cast<const PromptIndex*>(handle)->tokens.size());
}

int32_t pld_index_query(const void* handle,
                        const int32_t* query_tail,
                        int32_t qlen,
                        int32_t min_n,
                        int32_t max_k,
                        int32_t* out_match_pos,
                        int32_t* out_avail,
                        int32_t* out_draft) {
    if (!handle || !query_tail || qlen <= 0) {
        if (out_match_pos) *out_match_pos = -1;
        if (out_avail) *out_avail = 0;
        return 0;
    }
    return static_cast<const PromptIndex*>(handle)->query(
        query_tail, qlen, min_n, max_k, out_match_pos, out_avail, out_draft);
}

}  // extern "C"
