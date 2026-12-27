#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace d2c {

struct ChatToolCall {
    std::string name;
    // Preserves argument insertion order; values are raw strings or pre-serialized JSON for objects/arrays
    std::vector<std::pair<std::string, std::string>> arguments;
};

struct ChatToolParam {
    std::string name;
    std::string type;
    std::string description;
    std::string enum_json; // Optional JSON array string e.g. ["celsius", "fahrenheit"]
    std::vector<std::pair<std::string, std::string>> extra_keys;
};

struct ChatTool {
    std::string name;
    std::string description;
    std::vector<ChatToolParam> parameters;
    std::string required_json; // Optional JSON array string e.g. ["city"]
    std::vector<std::pair<std::string, std::string>> extra_param_keys;
    std::vector<std::pair<std::string, std::string>> extra_tool_keys;
};

struct ChatMessage {
    std::string role;              // "system" | "user" | "assistant" | "tool"
    std::string content;
    std::string reasoning_content; // Optional reasoning_content for assistant turns
    std::vector<ChatToolCall> tool_calls;
};

struct ChatTemplateOptions {
    bool add_generation_prompt = true;
    bool enable_thinking = true;
    bool medium_effort = false;
    bool truncate_history_thinking = true;
    std::vector<ChatTool> tools;
};

// Pure C++20 Byte-Level BPE tokenizer + Dory 2.0 chat_template.jinja renderer.
// Matches NVIDIA-Nemotron-Labs-Dory2.0-4B HuggingFace PreTrainedTokenizerFast 100%.
class Tokenizer {
public:
    Tokenizer() = default;

    // Load HuggingFace tokenizer.json (and optional model directory)
    void load_hf_json(const std::string& tokenizer_json_path);

    // Lightweight byte-level fallback tokenizer for CPU mock tests without model files
    void load_mock_byte_tokenizer();

    // Encode UTF-8 text into token IDs (add_special_tokens defaults to false matching Dory2 tokenizer_config)
    std::vector<int32_t> encode(std::string_view text, bool add_bos = false) const;

    // Decode token IDs back to UTF-8 text
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_token(int32_t id, bool skip_special_tokens = false) const;

    // Strict RFC 3629 UTF-8 stream helpers (avoid U+FFFD across multi-byte token boundaries)
    static std::string sanitize_utf8(std::string_view s);
    static std::string consume_utf8_stream(std::string& pending, bool flush);

    // Exact implementation of official NVIDIA-Nemotron-Labs-Dory2.0-4B chat_template.jinja
    static std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                           const ChatTemplateOptions& opts = {});

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }
    int32_t pad_id() const { return pad_id_; }
    bool is_stop_token(int32_t id) const {
        return id == eos_id_ || id == im_end_id_ || id == 2;
    }
    bool is_special_token(int32_t id) const {
        return id >= 0 && static_cast<size_t>(id) < is_special_.size() && is_special_[id] != 0;
    }
    int vocab_size() const { return static_cast<int>(id_to_piece_.size()); }

    // Exposed for unit testing the Tekken/Dory2 Unicode regex pre-tokenizer
    static std::vector<std::string_view> pretokenize_regex(std::string_view text);

private:
    struct AddedToken {
        std::string content;
        int32_t id = -1;
        bool special = false;
    };

    // Open-addressed hash table for O(1) BPE pair merge rank lookup
    struct BpeEntry {
        uint64_t key = UINT64_MAX;
        uint32_t rank = UINT32_MAX;
        int32_t merged_id = -1;
    };

    struct AddedTrieNode {
        int32_t token_id = -1;
        int32_t first_edge = -1;
        uint16_t edge_count = 0;
    };
    struct AddedTrieEdge {
        uint8_t ch = 0;
        int32_t child = -1;
    };

    void init_byte_level_tables();
    void build_added_trie();
    bool bpe_lookup(int32_t left, int32_t right, uint32_t& out_rank, int32_t& out_merged) const;
    void encode_segment(std::string_view seg, std::vector<int32_t>& out) const;
    void encode_bpe_piece(std::string_view piece, std::vector<int32_t>& out) const;
    int32_t match_added_at(std::string_view text, size_t pos, size_t& match_len) const;

    std::vector<std::string> id_to_piece_;
    std::vector<uint8_t> is_special_;
    std::vector<uint8_t> is_added_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::vector<AddedToken> added_tokens_;

    // Prefix trie over added_tokens (exact leftmost-longest match)
    std::vector<AddedTrieNode> added_nodes_;
    std::vector<AddedTrieEdge> added_edges_;
    bool added_first_byte_[256] = {};

    // Flat open-addressed BPE merge table
    std::vector<BpeEntry> bpe_table_;
    uint32_t bpe_mask_ = 0;

    // GPT-2 byte-level bijection tables
    std::string byte_to_utf8_[256];
    int32_t byte_token_id_[256] = {};
    int16_t cp_to_byte_[512] = {}; // GPT-2 byte-level codepoints all live in [0, 323]

    int32_t bos_id_ = 1;
    int32_t eos_id_ = 11;
    int32_t pad_id_ = 11;
    int32_t im_start_id_ = 10;
    int32_t im_end_id_ = 11;
    int32_t think_start_id_ = 12;
    int32_t think_end_id_ = 13;
    bool mock_mode_ = false;
};

} // namespace d2c
