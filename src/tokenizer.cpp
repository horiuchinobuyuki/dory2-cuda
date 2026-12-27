#include "d2c/tokenizer.hpp"
#include "d2c/json.hpp"
#include "d2c/unicode_tables.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace d2c {

namespace {

// Decode one UTF-8 codepoint starting at s[pos], returning byte length consumed in out_len.
inline uint32_t decode_utf8_cp(std::string_view s, size_t pos, size_t& out_len) {
    const unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80) {
        out_len = 1;
        return c0;
    }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        if ((c1 & 0xC0) == 0x80) {
            out_len = 2;
            return ((c0 & 0x1Fu) << 6) | (c1 & 0x3Fu);
        }
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
            out_len = 3;
            return ((c0 & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
        }
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        const unsigned char c3 = static_cast<unsigned char>(s[pos + 3]);
        if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
            out_len = 4;
            return ((c0 & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
        }
    }
    out_len = 1;
    return 0xFFFDu;
}

inline void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

inline uint64_t pack_pair(int32_t left, int32_t right) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(right));
}

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

// Jinja2 `| trim` strips Unicode/ASCII whitespace (matching Python str.strip())
std::string trim_str(std::string_view s) {
    // Strip leading whitespace codepoints
    size_t start = 0;
    while (start < s.size()) {
        size_t len = 0;
        uint32_t cp = decode_utf8_cp(s, start, len);
        if (unicode::is_ws(unicode::classify(cp))) {
            start += len;
        } else {
            break;
        }
    }
    if (start >= s.size()) return {};
    // Strip trailing whitespace codepoints by collecting offsets
    size_t end = start;
    size_t cur = start;
    while (cur < s.size()) {
        size_t len = 0;
        uint32_t cp = decode_utf8_cp(s, cur, len);
        cur += len;
        if (!unicode::is_ws(unicode::classify(cp))) {
            end = cur;
        }
    }
    return std::string(s.substr(start, end - start));
}

// Helper for Jinja `render_extra_keys`
void append_extra_keys(std::string& out, const std::vector<std::pair<std::string, std::string>>& extras) {
    for (const auto& [k, v] : extras) {
        out += "\n<";
        out += k;
        out += ">";
        out += v;
        out += "</";
        out += k;
        out += ">";
    }
}

} // namespace

void Tokenizer::init_byte_level_tables() {
    // Standard GPT-2 bytes_to_unicode() bijection
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    std::fill(std::begin(cp_to_byte_), std::end(cp_to_byte_), static_cast<int16_t>(-1));
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
        byte_to_utf8_[b].clear();
        append_utf8_cp(byte_to_utf8_[b], cp);
        if (cp < 512) {
            cp_to_byte_[cp] = static_cast<int16_t>(b);
        }
        byte_token_id_[b] = -1;
    }
}

void Tokenizer::load_mock_byte_tokenizer() {
    init_byte_level_tables();
    mock_mode_ = true;
    id_to_piece_.assign(512, "");
    is_special_.assign(512, 0);
    is_added_.assign(512, 0);
    piece_to_id_.clear();
    added_tokens_.clear();
    bpe_table_.clear();
    bpe_mask_ = 0;

    bos_id_ = 1;
    eos_id_ = 11;
    pad_id_ = 11;
    im_start_id_ = 10;
    im_end_id_ = 11;
    think_start_id_ = 12;
    think_end_id_ = 13;

    auto reg_added = [&](int32_t id, const char* content, bool special) {
        id_to_piece_[id] = content;
        piece_to_id_[content] = id;
        is_added_[id] = 1;
        is_special_[id] = special ? 1 : 0;
        added_tokens_.push_back({content, id, special});
    };
    reg_added(0, "<unk>", true);
    reg_added(1, "<s>", true);
    reg_added(2, "</s>", true);
    reg_added(10, "<|im_start|>", true);
    reg_added(11, "<|im_end|>", true);
    reg_added(12, "<think>", false);
    reg_added(13, "</think>", false);
    reg_added(14, "<tool_call>", false);
    reg_added(15, "</tool_call>", false);
    reg_added(16, "<tool_response>", false);
    reg_added(17, "</tool_response>", false);

    for (int b = 0; b < 256; ++b) {
        int32_t id = 256 + b;
        id_to_piece_[id] = byte_to_utf8_[b];
        piece_to_id_[byte_to_utf8_[b]] = id;
        byte_token_id_[b] = id;
    }
    build_added_trie();
}

void Tokenizer::build_added_trie() {
    added_nodes_.clear();
    added_edges_.clear();
    std::fill(std::begin(added_first_byte_), std::end(added_first_byte_), false);

    if (added_tokens_.empty()) return;

    // Build dynamic trie first, then flatten edges for cache-friendly lookup
    struct TempNode {
        int32_t token_id = -1;
        std::vector<std::pair<uint8_t, int32_t>> children;
    };
    std::vector<TempNode> tmp(1);

    for (const auto& tok : added_tokens_) {
        if (tok.content.empty()) continue;
        added_first_byte_[static_cast<uint8_t>(tok.content[0])] = true;
        int32_t cur = 0;
        for (unsigned char ch : tok.content) {
            int32_t next = -1;
            for (const auto& [ech, child] : tmp[cur].children) {
                if (ech == ch) {
                    next = child;
                    break;
                }
            }
            if (next < 0) {
                next = static_cast<int32_t>(tmp.size());
                tmp[cur].children.push_back({ch, next});
                tmp.emplace_back();
            }
            cur = next;
        }
        tmp[cur].token_id = tok.id;
    }

    added_nodes_.resize(tmp.size());
    for (size_t i = 0; i < tmp.size(); ++i) {
        auto& chs = tmp[i].children;
        std::sort(chs.begin(), chs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        added_nodes_[i].token_id = tmp[i].token_id;
        added_nodes_[i].first_edge = static_cast<int32_t>(added_edges_.size());
        added_nodes_[i].edge_count = static_cast<uint16_t>(chs.size());
        for (const auto& [ch, child] : chs) {
            added_edges_.push_back({ch, child});
        }
    }
}

int32_t Tokenizer::match_added_at(std::string_view text, size_t pos, size_t& match_len) const {
    if (added_nodes_.empty() || pos >= text.size()) return -1;
    if (!added_first_byte_[static_cast<uint8_t>(text[pos])]) return -1;

    int32_t cur = 0;
    int32_t best_id = -1;
    size_t best_len = 0;
    for (size_t i = pos; i < text.size(); ++i) {
        const uint8_t ch = static_cast<uint8_t>(text[i]);
        const auto& node = added_nodes_[cur];
        // Binary search or linear scan over small edge list
        int32_t next = -1;
        int32_t lo = node.first_edge;
        int32_t hi = lo + node.edge_count;
        while (lo < hi) {
            int32_t mid = lo + ((hi - lo) >> 1);
            uint8_t mch = added_edges_[mid].ch;
            if (mch < ch) lo = mid + 1;
            else if (mch > ch) hi = mid;
            else {
                next = added_edges_[mid].child;
                break;
            }
        }
        if (next < 0) break;
        cur = next;
        if (added_nodes_[cur].token_id >= 0) {
            best_id = added_nodes_[cur].token_id;
            best_len = (i - pos) + 1;
        }
    }
    match_len = best_len;
    return best_id;
}

void Tokenizer::load_hf_json(const std::string& tokenizer_json_path) {
    init_byte_level_tables();
    mock_mode_ = false;

    std::ifstream ifs(tokenizer_json_path);
    if (!ifs) {
        throw std::runtime_error("Tokenizer: failed to open " + tokenizer_json_path);
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    JsonValue root = JsonParser::parse(ss.str());

    id_to_piece_.clear();
    is_special_.clear();
    is_added_.clear();
    piece_to_id_.clear();
    added_tokens_.clear();

    const auto& model = root.at("model");
    const auto& vocab = model.at("vocab");
    int64_t max_id = 0;

    if (vocab.is_object()) {
        for (const auto& [piece, id_val] : vocab.as_object()) {
            max_id = std::max(max_id, id_val.as_int(0));
        }
        id_to_piece_.resize(static_cast<size_t>(max_id + 1));
        is_special_.assign(static_cast<size_t>(max_id + 1), 0);
        is_added_.assign(static_cast<size_t>(max_id + 1), 0);
        piece_to_id_.reserve(vocab.as_object().size() * 2);
        for (const auto& [piece, id_val] : vocab.as_object()) {
            int32_t id = static_cast<int32_t>(id_val.as_int(0));
            id_to_piece_[id] = piece;
            piece_to_id_[piece] = id;
        }
    } else {
        throw std::runtime_error("Tokenizer: expected object model.vocab in " + tokenizer_json_path);
    }

    if (root.contains("added_tokens") && root.at("added_tokens").is_array()) {
        for (const auto& tok : root.at("added_tokens").as_array()) {
            int32_t id = static_cast<int32_t>(tok.at("id").as_int(-1));
            const std::string& content = tok.at("content").as_string();
            bool special = tok.at("special").as_bool(false);
            if (id < 0 || content.empty()) continue;
            if (static_cast<size_t>(id) >= id_to_piece_.size()) {
                id_to_piece_.resize(static_cast<size_t>(id) + 1);
                is_special_.resize(static_cast<size_t>(id) + 1, 0);
                is_added_.resize(static_cast<size_t>(id) + 1, 0);
            }
            id_to_piece_[id] = content;
            piece_to_id_[content] = id;
            is_added_[id] = 1;
            is_special_[id] = special ? 1 : 0;
            added_tokens_.push_back({content, id, special});

            if (content == "<s>") bos_id_ = id;
            else if (content == "<|im_start|>") im_start_id_ = id;
            else if (content == "<|im_end|>") { eos_id_ = id; im_end_id_ = id; pad_id_ = id; }
            else if (content == "<think>") think_start_id_ = id;
            else if (content == "</think>") think_end_id_ = id;
        }
    }

    // Populate single-byte token IDs from vocab
    for (int b = 0; b < 256; ++b) {
        auto it = piece_to_id_.find(byte_to_utf8_[b]);
        byte_token_id_[b] = (it != piece_to_id_.end()) ? it->second : -1;
    }

    // Build flat open-addressed BPE merge hash table
    bpe_table_.clear();
    bpe_mask_ = 0;
    if (model.contains("merges") && model.at("merges").is_array()) {
        const auto& merges = model.at("merges").as_array();
        if (!merges.empty()) {
            size_t cap = 1024;
            while (cap < merges.size() * 2) cap <<= 1;
            bpe_table_.assign(cap, BpeEntry{});
            bpe_mask_ = static_cast<uint32_t>(cap - 1);

            for (size_t rank = 0; rank < merges.size(); ++rank) {
                std::string left, right;
                const auto& m = merges[rank];
                if (m.is_array() && m.as_array().size() >= 2) {
                    left = m.as_array()[0].as_string();
                    right = m.as_array()[1].as_string();
                } else if (m.is_string()) {
                    const std::string& ms = m.as_string();
                    auto sp = ms.find(' ');
                    if (sp == std::string::npos) continue;
                    left = ms.substr(0, sp);
                    right = ms.substr(sp + 1);
                } else {
                    continue;
                }
                auto it_l = piece_to_id_.find(left);
                auto it_r = piece_to_id_.find(right);
                if (it_l == piece_to_id_.end() || it_r == piece_to_id_.end()) continue;
                std::string merged = left + right;
                auto it_m = piece_to_id_.find(merged);
                if (it_m == piece_to_id_.end()) continue;

                uint64_t key = pack_pair(it_l->second, it_r->second);
                uint32_t slot = static_cast<uint32_t>(mix64(key)) & bpe_mask_;
                while (bpe_table_[slot].key != UINT64_MAX && bpe_table_[slot].key != key) {
                    slot = (slot + 1) & bpe_mask_;
                }
                if (bpe_table_[slot].key == UINT64_MAX) {
                    bpe_table_[slot] = {key, static_cast<uint32_t>(rank), it_m->second};
                }
            }
        }
    }

    build_added_trie();
}

bool Tokenizer::bpe_lookup(int32_t left, int32_t right, uint32_t& out_rank, int32_t& out_merged) const {
    if (bpe_table_.empty()) return false;
    uint64_t key = pack_pair(left, right);
    uint32_t slot = static_cast<uint32_t>(mix64(key)) & bpe_mask_;
    while (bpe_table_[slot].key != UINT64_MAX) {
        if (bpe_table_[slot].key == key) {
            out_rank = bpe_table_[slot].rank;
            out_merged = bpe_table_[slot].merged_id;
            return true;
        }
        slot = (slot + 1) & bpe_mask_;
    }
    return false;
}

// Exact hand-written matcher for Dory2 pre_tokenizer regex:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
// | \p{N}
// |  ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+
std::vector<std::string_view> Tokenizer::pretokenize_regex(std::string_view text) {
    std::vector<std::string_view> pieces;
    if (text.empty()) return pieces;

    // Decode UTF-8 into codepoints + byte offsets + cached Unicode category masks
    struct CpInfo {
        uint32_t cp;
        uint32_t byte_off;
        uint8_t mask;
    };
    std::vector<CpInfo> cps;
    cps.reserve(text.size());
    size_t bpos = 0;
    while (bpos < text.size()) {
        size_t clen = 0;
        uint32_t cp = decode_utf8_cp(text, bpos, clen);
        cps.push_back({cp, static_cast<uint32_t>(bpos), unicode::classify(cp)});
        bpos += clen;
    }
    const size_t N = cps.size();
    auto byte_end_of = [&](size_t idx) -> size_t {
        return (idx < N) ? static_cast<size_t>(cps[idx].byte_off) : text.size();
    };

    auto is_not_rnLN = [&](size_t i) -> bool {
        uint32_t cp = cps[i].cp;
        if (cp == '\r' || cp == '\n') return false;
        uint8_t m = cps[i].mask;
        return !unicode::is_letter(m) && !unicode::is_number(m);
    };
    auto is_U = [&](size_t i) -> bool { return unicode::is_upper_class(cps[i].mask); };
    auto is_D = [&](size_t i) -> bool { return unicode::is_lower_class(cps[i].mask); };
    auto is_N = [&](size_t i) -> bool { return unicode::is_number(cps[i].mask); };
    auto is_ws = [&](size_t i) -> bool { return unicode::is_ws(cps[i].mask); };
    auto is_punct_other = [&](size_t i) -> bool {
        uint8_t m = cps[i].mask;
        return !unicode::is_ws(m) && !unicode::is_letter(m) && !unicode::is_number(m);
    };

    // Match U* D+ starting at p0 (greedy U* with exact backtracking into D+)
    auto match_Ustar_Dplus = [&](size_t p0) -> size_t {
        if (p0 >= N) return 0;
        size_t u_end = p0;
        while (u_end < N && is_U(u_end)) ++u_end;
        // Try largest i in [p0, u_end] such that i < N and is_D(i)
        for (size_t i = u_end; ; --i) {
            if (i < N && is_D(i)) {
                size_t j = i + 1;
                while (j < N && is_D(j)) ++j;
                return j;
            }
            if (i == p0) break;
        }
        return 0;
    };

    // Match U+ D* starting at p0 (greedy U+, then greedy D*)
    auto match_Uplus_Dstar = [&](size_t p0) -> size_t {
        if (p0 >= N || !is_U(p0)) return 0;
        size_t j = p0 + 1;
        while (j < N && is_U(j)) ++j;
        while (j < N && is_D(j)) ++j;
        return j;
    };

    size_t pos = 0;
    while (pos < N) {
        size_t end = 0;

        // Branch 1: [^\r\n\p{L}\p{N}]? U* D+
        if (is_not_rnLN(pos)) {
            end = match_Ustar_Dplus(pos + 1);
        }
        if (end == 0) {
            end = match_Ustar_Dplus(pos);
        }

        // Branch 2: [^\r\n\p{L}\p{N}]? U+ D*
        if (end == 0) {
            if (is_not_rnLN(pos)) {
                end = match_Uplus_Dstar(pos + 1);
            }
            if (end == 0) {
                end = match_Uplus_Dstar(pos);
            }
        }

        // Branch 3: \p{N}
        if (end == 0 && is_N(pos)) {
            end = pos + 1;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        if (end == 0) {
            size_t p = pos;
            if (cps[p].cp == ' ' && p + 1 < N && is_punct_other(p + 1)) {
                ++p;
            }
            if (is_punct_other(p)) {
                ++p;
                while (p < N && is_punct_other(p)) ++p;
                while (p < N && (cps[p].cp == '\r' || cps[p].cp == '\n' || cps[p].cp == '/')) ++p;
                end = p;
            }
        }

        // Branch 5: \s*[\r\n]+
        if (end == 0 && is_ws(pos)) {
            size_t ws_end = pos;
            size_t last_rn = N;
            while (ws_end < N && is_ws(ws_end)) {
                if (cps[ws_end].cp == '\r' || cps[ws_end].cp == '\n') {
                    last_rn = ws_end;
                }
                ++ws_end;
            }
            if (last_rn != N) {
                end = last_rn + 1;
            } else {
                // Branch 6: \s+(?!\S)
                if (ws_end == N) {
                    end = ws_end;
                } else if (ws_end - pos >= 2) {
                    end = ws_end - 1;
                } else {
                    // Branch 7: \s+
                    end = ws_end;
                }
            }
        }

        // Safety fallback (unreachable for valid UTF-8, since every codepoint is covered above)
        if (end <= pos) end = pos + 1;

        size_t b0 = cps[pos].byte_off;
        size_t b1 = byte_end_of(end);
        pieces.push_back(text.substr(b0, b1 - b0));
        pos = end;
    }

    return pieces;
}

void Tokenizer::encode_bpe_piece(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;

    // Fast path: if byte-level encoded whole piece exists directly in vocab?
    // NOTE: In HF BPE, a piece can only become a single token if BPE merges actually reach it!
    // So we always run exact BPE merges over the initial byte tokens (which is fast: pieces are tiny).
    const size_t n = piece.size();
    if (n == 1) {
        int32_t id = byte_token_id_[static_cast<uint8_t>(piece[0])];
        if (id >= 0) out.push_back(id);
        return;
    }

    struct Node {
        int32_t id;
        int32_t prev;
        int32_t next;
        bool alive;
    };
    std::vector<Node> nodes(n);
    for (size_t i = 0; i < n; ++i) {
        nodes[i].id = byte_token_id_[static_cast<uint8_t>(piece[i])];
        nodes[i].prev = static_cast<int32_t>(i) - 1;
        nodes[i].next = (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1;
        nodes[i].alive = true;
    }

    if (bpe_table_.empty()) {
        for (const auto& nd : nodes) {
            if (nd.id >= 0) out.push_back(nd.id);
        }
        return;
    }

    // HF BPE merges: pick lowest-rank pair; tie-break by leftmost position
    struct Cand {
        uint32_t rank;
        int32_t left_idx;
        int32_t right_idx;
        int32_t merged_id;
        bool operator>(const Cand& o) const {
            if (rank != o.rank) return rank > o.rank;
            return left_idx > o.left_idx;
        }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

    auto try_push = [&](int32_t li, int32_t ri) {
        if (li < 0 || ri < 0) return;
        uint32_t rank = 0;
        int32_t merged = -1;
        if (bpe_lookup(nodes[li].id, nodes[ri].id, rank, merged)) {
            pq.push({rank, li, ri, merged});
        }
    };

    for (size_t i = 0; i + 1 < n; ++i) {
        try_push(static_cast<int32_t>(i), static_cast<int32_t>(i + 1));
    }

    while (!pq.empty()) {
        Cand top = pq.top();
        pq.pop();
        if (!nodes[top.left_idx].alive || !nodes[top.right_idx].alive) continue;
        if (nodes[top.left_idx].next != top.right_idx) continue;

        // Re-verify merge still matches current IDs (guards stale queue entries)
        uint32_t check_rank = 0;
        int32_t check_merged = -1;
        if (!bpe_lookup(nodes[top.left_idx].id, nodes[top.right_idx].id, check_rank, check_merged) ||
            check_rank != top.rank) {
            continue;
        }

        nodes[top.left_idx].id = top.merged_id;
        nodes[top.right_idx].alive = false;
        int32_t nxt = nodes[top.right_idx].next;
        nodes[top.left_idx].next = nxt;
        if (nxt >= 0) nodes[nxt].prev = top.left_idx;

        if (nodes[top.left_idx].prev >= 0) {
            try_push(nodes[top.left_idx].prev, top.left_idx);
        }
        if (nxt >= 0) {
            try_push(top.left_idx, nxt);
        }
    }

    for (int32_t idx = 0; idx >= 0; idx = nodes[idx].next) {
        if (nodes[idx].alive && nodes[idx].id >= 0) {
            out.push_back(nodes[idx].id);
        }
    }
}

void Tokenizer::encode_segment(std::string_view seg, std::vector<int32_t>& out) const {
    if (seg.empty()) return;
    if (mock_mode_) {
        for (unsigned char c : seg) {
            out.push_back(256 + c);
        }
        return;
    }
    auto pieces = pretokenize_regex(seg);
    for (std::string_view p : pieces) {
        encode_bpe_piece(p, out);
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool add_bos) const {
    std::vector<int32_t> out;
    if (add_bos) out.push_back(bos_id_);
    if (text.empty()) return out;

    // Split on added_tokens (leftmost-longest match) before regex pre-tokenization
    size_t seg_start = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t mlen = 0;
        int32_t aid = match_added_at(text, pos, mlen);
        if (aid >= 0) {
            if (pos > seg_start) {
                encode_segment(text.substr(seg_start, pos - seg_start), out);
            }
            out.push_back(aid);
            pos += mlen;
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    if (seg_start < text.size()) {
        encode_segment(text.substr(seg_start), out);
    }
    return out;
}

std::string Tokenizer::decode_token(int32_t id, bool skip_special_tokens) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return {};
    if (skip_special_tokens && is_special_[id]) return {};
    const std::string& piece = id_to_piece_[id];
    if (is_added_[id]) {
        return piece;
    }
    // Reverse GPT-2 ByteLevel mapping
    std::string bytes;
    bytes.reserve(piece.size());
    size_t pos = 0;
    while (pos < piece.size()) {
        size_t len = 0;
        uint32_t cp = decode_utf8_cp(piece, pos, len);
        pos += len;
        if (cp < 512 && cp_to_byte_[cp] >= 0) {
            bytes.push_back(static_cast<char>(cp_to_byte_[cp]));
        } else {
            append_utf8_cp(bytes, cp);
        }
    }
    return bytes;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        out += decode_token(id, skip_special_tokens);
    }
    return out;
}

std::string Tokenizer::sanitize_utf8(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char c0 = static_cast<unsigned char>(s[i]);
        if (c0 < 0x80) {
            out.push_back(static_cast<char>(c0));
            ++i;
        } else if (c0 >= 0xC2 && c0 <= 0xDF && i + 1 < n) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if ((c1 & 0xC0) == 0x80) {
                out.append(s.data() + i, 2);
                i += 2;
                continue;
            }
            out += "\xEF\xBF\xBD";
            ++i;
        } else if (c0 >= 0xE0 && c0 <= 0xEF && i + 2 < n) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            bool valid = ((c1 & 0xC0) == 0x80) && ((c2 & 0xC0) == 0x80);
            if (c0 == 0xE0 && c1 < 0xA0) valid = false;
            if (c0 == 0xED && c1 >= 0xA0) valid = false; // UTF-16 surrogates
            if (valid) {
                out.append(s.data() + i, 3);
                i += 3;
                continue;
            }
            out += "\xEF\xBF\xBD";
            ++i;
        } else if (c0 >= 0xF0 && c0 <= 0xF4 && i + 3 < n) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
            bool valid = ((c1 & 0xC0) == 0x80) && ((c2 & 0xC0) == 0x80) && ((c3 & 0xC0) == 0x80);
            if (c0 == 0xF0 && c1 < 0x90) valid = false;
            if (c0 == 0xF4 && c1 >= 0x90) valid = false;
            if (valid) {
                out.append(s.data() + i, 4);
                i += 4;
                continue;
            }
            out += "\xEF\xBF\xBD";
            ++i;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return out;
}

std::string Tokenizer::consume_utf8_stream(std::string& pending, bool flush) {
    if (pending.empty()) return {};
    if (flush) {
        std::string res = sanitize_utf8(pending);
        pending.clear();
        return res;
    }
    // Check if the tail ends with a valid incomplete multi-byte UTF-8 prefix (1..3 bytes)
    const size_t n = pending.size();
    size_t keep = 0;
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        unsigned char c = static_cast<unsigned char>(pending[n - back]);
        if ((c & 0xC0) == 0x80) continue; // continuation byte
        size_t expected = 1;
        if (c >= 0xC2 && c <= 0xDF) expected = 2;
        else if (c >= 0xE0 && c <= 0xEF) expected = 3;
        else if (c >= 0xF0 && c <= 0xF4) expected = 4;
        if (back < expected) {
            keep = back;
        }
        break;
    }
    if (keep == n) return {};
    std::string emit = sanitize_utf8(std::string_view(pending.data(), n - keep));
    pending.erase(0, n - keep);
    return emit;
}

std::string Tokenizer::apply_chat_template(const std::vector<ChatMessage>& messages,
                                           const ChatTemplateOptions& opts) {
    std::string system_message;
    size_t start_idx = 0;
    if (!messages.empty() && messages[0].role == "system") {
        system_message = messages[0].content;
        start_idx = 1;
    }

    const size_t num_loop = messages.size() - start_idx;
    int last_user_idx = -1;
    for (size_t i = 0; i < num_loop; ++i) {
        if (messages[start_idx + i].role == "user") {
            last_user_idx = static_cast<int>(i);
        }
    }

    std::string out;
    out.reserve(512);

    // System header (system_message is always defined in official chat_template.jinja)
    out += "<|im_start|>system\n";
    out += system_message;

    if (!opts.tools.empty()) {
        if (!system_message.empty()) {
            out += "\n\n";
        }
        out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const auto& tool : opts.tools) {
            out += "\n<function>\n<name>";
            out += tool.name;
            out += "</name>";
            if (!tool.description.empty()) {
                out += "\n<description>";
                out += trim_str(tool.description);
                out += "</description>";
            }
            out += "\n<parameters>";
            for (const auto& p : tool.parameters) {
                out += "\n<parameter>\n<name>";
                out += p.name;
                out += "</name>";
                if (!p.type.empty()) {
                    out += "\n<type>";
                    out += p.type;
                    out += "</type>";
                }
                if (!p.description.empty()) {
                    out += "\n<description>";
                    out += trim_str(p.description);
                    out += "</description>";
                }
                if (!p.enum_json.empty()) {
                    out += "\n<enum>";
                    out += p.enum_json;
                    out += "</enum>";
                }
                append_extra_keys(out, p.extra_keys);
                out += "\n</parameter>";
            }
            append_extra_keys(out, tool.extra_param_keys);
            if (!tool.required_json.empty()) {
                out += "\n<required>";
                out += tool.required_json;
                out += "</required>";
            }
            out += "\n</parameters>";
            append_extra_keys(out, tool.extra_tool_keys);
            out += "\n</function>";
        }
        out += "\n</tools>\n\n"
               "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
               "<tool_call>\n"
               "<function=example_function_name>\n"
               "<parameter=example_parameter_1>\n"
               "value_1\n"
               "</parameter>\n"
               "<parameter=example_parameter_2>\n"
               "This is the value for the second parameter\n"
               "that can span\n"
               "multiple lines\n"
               "</parameter>\n"
               "</function>\n"
               "</tool_call>\n\n"
               "<IMPORTANT>\n"
               "Reminder:\n"
               "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
               "- Required parameters MUST be specified\n"
               "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
               "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
               "</IMPORTANT>";
    }
    out += "<|im_end|>\n";

    // Loop messages
    for (size_t i = 0; i < num_loop; ++i) {
        const auto& msg = messages[start_idx + i];
        if (msg.role == "assistant") {
            std::string content;
            if (!trim_str(msg.reasoning_content).empty()) {
                content = "<think>\n" + msg.reasoning_content + "</think>" + msg.content;
            } else {
                content = msg.content;
                if (content.find("<think>") == std::string::npos &&
                    content.find("</think>") == std::string::npos) {
                    content = "<think></think>" + content;
                }
            }

            const bool before_last_user = (static_cast<int>(i) < last_user_idx);
            const bool truncate_this = opts.truncate_history_thinking && before_last_user;

            if (!msg.tool_calls.empty()) {
                out += "<|im_start|>assistant\n";
                if (!trim_str(content).empty()) {
                    if (!truncate_this) {
                        out += trim_str(content);
                        out += '\n';
                    } else {
                        std::string c = content;
                        auto close_pos = c.rfind("</think>");
                        if (close_pos != std::string::npos) {
                            c = c.substr(close_pos + 8);
                        } else {
                            auto open_pos = c.find("<think>");
                            if (open_pos != std::string::npos) {
                                c = c.substr(0, open_pos);
                            }
                        }
                        c = "<think></think>" + c;
                        if (!c.empty()) {
                            out += c;
                            out += '\n';
                        }
                    }
                } else {
                    out += "<think></think>";
                }

                for (const auto& tc : msg.tool_calls) {
                    out += "<tool_call>\n<function=";
                    out += tc.name;
                    out += ">\n";
                    for (const auto& [arg_name, arg_val] : tc.arguments) {
                        out += "<parameter=";
                        out += arg_name;
                        out += ">\n";
                        out += arg_val;
                        out += "\n</parameter>\n";
                    }
                    out += "</function>\n</tool_call>\n";
                }
                out += "<|im_end|>\n";
            } else {
                if (!truncate_this) {
                    out += "<|im_start|>assistant\n";
                    out += trim_str(content);
                    out += "<|im_end|>\n";
                } else {
                    std::string c = content;
                    if (c.find("<think>") != std::string::npos &&
                        c.find("</think>") != std::string::npos) {
                        auto close_pos = c.rfind("</think>");
                        c = "<think></think>" + c.substr(close_pos + 8);
                    }
                    c = trim_str(c);
                    out += "<|im_start|>assistant\n";
                    if (!c.empty()) {
                        out += c;
                    }
                    out += "<|im_end|>\n";
                }
            }
        } else if (msg.role == "user" || msg.role == "system") {
            out += "<|im_start|>";
            out += msg.role;
            out += '\n';
            if (msg.role == "user" && static_cast<int>(i) == last_user_idx && opts.medium_effort) {
                out += msg.content;
                out += "\n\n{reasoning effort: efficient}";
            } else {
                out += msg.content;
            }
            out += "<|im_end|>\n";
        } else if (msg.role == "tool") {
            if (i > 0 && messages[start_idx + i - 1].role != "tool") {
                out += "<|im_start|>user\n";
            }
            out += "<tool_response>\n";
            out += msg.content;
            out += "\n</tool_response>\n";
            if (i + 1 == num_loop || messages[start_idx + i + 1].role != "tool") {
                out += "<|im_end|>\n";
            }
        } else {
            out += "<|im_start|>";
            out += msg.role;
            out += '\n';
            out += msg.content;
            out += "<|im_end|>\n";
        }
    }

    if (opts.add_generation_prompt) {
        if (opts.enable_thinking) {
            out += "<|im_start|>assistant\n<think>\n";
        } else {
            out += "<|im_start|>assistant\n<think></think>";
        }
    }
    return out;
}

} // namespace d2c
