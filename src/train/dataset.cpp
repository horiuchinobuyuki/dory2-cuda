#include "d2c/train/dataset.hpp"
#include "d2c/json.hpp"

#include <algorithm>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace d2c::train {

bool PackedSftBatch::can_attend(int32_t q, int32_t k) const {
    if (q < 0 || k < 0 || q >= total_tokens || k >= total_tokens) return false;
    if (k > q) return false;
    if (doc_ids[q] != doc_ids[k]) return false;
    if (branch_ids.empty()) return true;
    int8_t bq = branch_ids[q];
    int8_t bk = branch_ids[k];
    return (bk == 0) || (bk == bq);
}

bool PrefixSharedDpoItem::can_attend(int32_t q, int32_t k) const {
    const int32_t n = static_cast<int32_t>(packed_ids.size());
    if (q < 0 || k < 0 || q >= n || k >= n) return false;
    if (k > q) return false;
    int8_t bq = branch_ids[q];
    int8_t bk = branch_ids[k];
    return (bk == 0) || (bk == bq);
}

PrefixSharedDpoItem build_prefix_shared_dpo(const DpoSample& sample, int32_t max_seq_len) {
    PrefixSharedDpoItem item;
    item.has_ref_logp = sample.has_ref_logp;
    item.ref_chosen_logp = sample.ref_chosen_logp;
    item.ref_rejected_logp = sample.ref_rejected_logp;

    const int32_t c_cap = std::min<int32_t>(static_cast<int32_t>(sample.chosen_ids.size()), max_seq_len);
    const int32_t r_cap = std::min<int32_t>(static_cast<int32_t>(sample.rejected_ids.size()), max_seq_len);
    const int32_t max_p = std::min({c_cap, r_cap, std::max<int32_t>(0, sample.prompt_len)});

    // Longest common prefix within prompt (keep at least 1 token in each suffix if possible)
    int32_t lcp = 0;
    while (lcp < max_p && sample.chosen_ids[lcp] == sample.rejected_ids[lcp]) {
        ++lcp;
    }
    // Keep last prompt token at the end of shared prefix (predicts first completion token of each branch!)
    // Actually: position (lcp - 1) predicts token at lcp, which differs between chosen and rejected!
    // So shared prefix ends at (lcp - 1) if lcp > 0, leaving [lcp-1 .. end] in each branch!
    int32_t prefix_len = (lcp > 1) ? (lcp - 1) : 0;
    int32_t c_len = c_cap - prefix_len;
    int32_t r_len = r_cap - prefix_len;
    if (c_len <= 0 || r_len <= 0) {
        prefix_len = 0;
        c_len = c_cap;
        r_len = r_cap;
    }

    item.prefix_len = prefix_len;
    item.chosen_len = c_len;
    item.rejected_len = r_len;
    const int32_t total = prefix_len + c_len + r_len;
    item.packed_ids.reserve(total);
    item.labels.reserve(total);
    item.position_ids.reserve(total);
    item.branch_ids.reserve(total);

    // 1. Shared prefix [0 .. prefix_len - 1] (always masked: labels = -100)
    for (int32_t i = 0; i < prefix_len; ++i) {
        item.packed_ids.push_back(sample.chosen_ids[i]);
        item.labels.push_back(-100);
        item.position_ids.push_back(i);
        item.branch_ids.push_back(0);
    }

    // 2. Chosen suffix [prefix_len .. c_cap - 1]
    for (int32_t i = 0; i < c_len; ++i) {
        const int32_t orig_pos = prefix_len + i;
        item.packed_ids.push_back(sample.chosen_ids[orig_pos]);
        item.position_ids.push_back(orig_pos);
        item.branch_ids.push_back(1);
        if (orig_pos + 1 < c_cap && (orig_pos + 1) >= sample.prompt_len) {
            item.labels.push_back(sample.chosen_ids[orig_pos + 1]);
            item.chosen_loss_tokens++;
        } else {
            item.labels.push_back(-100);
        }
    }

    // 3. Rejected suffix [prefix_len .. r_cap - 1]
    for (int32_t i = 0; i < r_len; ++i) {
        const int32_t orig_pos = prefix_len + i;
        item.packed_ids.push_back(sample.rejected_ids[orig_pos]);
        item.position_ids.push_back(orig_pos);
        item.branch_ids.push_back(2);
        if (orig_pos + 1 < r_cap && (orig_pos + 1) >= sample.prompt_len) {
            item.labels.push_back(sample.rejected_ids[orig_pos + 1]);
            item.rejected_loss_tokens++;
        } else {
            item.labels.push_back(-100);
        }
    }

    return item;
}

std::vector<PackedSftBatch> pack_sft_samples(
    const std::vector<SftSample>& samples,
    int32_t max_tokens_per_batch,
    int32_t max_prefix_branches,
    int32_t min_shared_prefix) {
    struct TreeUnit {
        std::vector<int32_t> input_ids;
        std::vector<int32_t> labels;
        std::vector<int32_t> position_ids;
        std::vector<int8_t>  branch_ids;
        std::vector<float>   ref_logprobs;
        bool has_ref = false;
        int32_t effective_tokens = 0;
        int32_t loss_tokens = 0;
    };

    // Group samples by masked prefix hash when Auto Shared-Prefix Tree Packing is enabled
    std::vector<TreeUnit> units;
    std::vector<bool> used(samples.size(), false);

    if (max_prefix_branches > 1 && min_shared_prefix > 0) {
        auto hash_prefix = [&](const SftSample& s) -> uint64_t {
            if (static_cast<int32_t>(s.input_ids.size()) <= min_shared_prefix) return 0;
            for (int32_t i = 0; i < min_shared_prefix; ++i) {
                if (s.labels[i] != -100) return 0; // Only share strictly masked prompt tokens!
            }
            uint64_t h = 14695981039346656037ULL;
            for (int32_t i = 0; i < min_shared_prefix; ++i) {
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(s.input_ids[i]));
                h *= 1099511628211ULL;
            }
            return h ? h : 1ULL;
        };

        std::unordered_map<uint64_t, std::vector<size_t>> buckets;
        for (size_t i = 0; i < samples.size(); ++i) {
            uint64_t h = hash_prefix(samples[i]);
            if (h != 0) buckets[h].push_back(i);
        }

        for (auto& [h, idxs] : buckets) {
            if (idxs.size() < 2) continue;
            size_t cur = 0;
            while (cur + 1 < idxs.size()) {
                // Build a prefix tree of up to max_prefix_branches samples within budget
                const auto& s0 = samples[idxs[cur]];
                std::vector<size_t> grp = {idxs[cur]};
                int32_t lcp = static_cast<int32_t>(s0.input_ids.size());
                // Cap lcp at masked prefix length (minus 1 so branch starts at last prompt token)
                int32_t masked_end = 0;
                while (masked_end < lcp && s0.labels[masked_end] == -100) ++masked_end;
                lcp = (masked_end > 1) ? (masked_end - 1) : 0;

                int32_t total_toks = static_cast<int32_t>(s0.input_ids.size());
                size_t j = cur + 1;
                while (j < idxs.size() && static_cast<int32_t>(grp.size()) < max_prefix_branches) {
                    const auto& sj = samples[idxs[j]];
                    int32_t new_lcp = 0;
                    const int32_t lim = std::min<int32_t>(lcp, static_cast<int32_t>(sj.input_ids.size()) - 1);
                    while (new_lcp < lim && sj.input_ids[new_lcp] == s0.input_ids[new_lcp] && sj.labels[new_lcp] == -100) {
                        ++new_lcp;
                    }
                    if (new_lcp < min_shared_prefix) break;
                    int32_t add_len = static_cast<int32_t>(sj.input_ids.size()) - new_lcp;
                    int32_t next_total = new_lcp;
                    for (size_t gi : grp) next_total += static_cast<int32_t>(samples[gi].input_ids.size()) - new_lcp;
                    next_total += add_len;
                    if (next_total > max_tokens_per_batch) break;
                    lcp = new_lcp;
                    total_toks = next_total;
                    grp.push_back(idxs[j]);
                    ++j;
                }

                if (grp.size() >= 2 && lcp >= min_shared_prefix) {
                    TreeUnit u;
                    u.input_ids.reserve(total_toks);
                    u.labels.reserve(total_toks);
                    u.position_ids.reserve(total_toks);
                    u.branch_ids.reserve(total_toks);
                    u.ref_logprobs.reserve(total_toks);
                    u.has_ref = true;
                    for (size_t gi : grp) {
                        if (samples[gi].ref_logprobs.empty()) u.has_ref = false;
                    }
                    // Shared prefix (branch 0)
                    for (int32_t p = 0; p < lcp; ++p) {
                        u.input_ids.push_back(s0.input_ids[p]);
                        u.labels.push_back(-100);
                        u.position_ids.push_back(p);
                        u.branch_ids.push_back(0);
                        u.ref_logprobs.push_back(0.0f);
                    }
                    // Independent branches 1..B
                    for (size_t b = 0; b < grp.size(); ++b) {
                        const auto& sb = samples[grp[b]];
                        used[grp[b]] = true;
                        u.effective_tokens += static_cast<int32_t>(sb.input_ids.size());
                        size_t ref_cursor = 0;
                        for (size_t p = static_cast<size_t>(lcp); p < sb.input_ids.size(); ++p) {
                            u.input_ids.push_back(sb.input_ids[p]);
                            u.labels.push_back(sb.labels[p]);
                            u.position_ids.push_back(static_cast<int32_t>(p));
                            u.branch_ids.push_back(static_cast<int8_t>(b + 1));
                            if (sb.labels[p] != -100) {
                                u.loss_tokens++;
                                u.ref_logprobs.push_back(
                                    (u.has_ref && ref_cursor < sb.ref_logprobs.size()) ? sb.ref_logprobs[ref_cursor++] : 0.0f);
                            } else {
                                u.ref_logprobs.push_back(0.0f);
                            }
                        }
                    }
                    units.push_back(std::move(u));
                }
                cur = (grp.size() >= 2) ? j : (cur + 1);
            }
        }
    }

    // Remaining standalone samples
    for (size_t i = 0; i < samples.size(); ++i) {
        if (used[i] || samples[i].input_ids.empty()) continue;
        const auto& s = samples[i];
        int32_t len = std::min<int32_t>(static_cast<int32_t>(s.input_ids.size()), max_tokens_per_batch);
        TreeUnit u;
        u.input_ids.assign(s.input_ids.begin(), s.input_ids.begin() + len);
        u.labels.assign(s.labels.begin(), s.labels.begin() + len);
        u.position_ids.resize(len);
        std::iota(u.position_ids.begin(), u.position_ids.end(), 0);
        u.branch_ids.assign(len, 0);
        u.has_ref = !s.ref_logprobs.empty();
        u.ref_logprobs.assign(len, 0.0f);
        size_t ref_cursor = 0;
        for (int32_t p = 0; p < len; ++p) {
            if (u.labels[p] != -100) {
                u.loss_tokens++;
                if (u.has_ref && ref_cursor < s.ref_logprobs.size()) {
                    u.ref_logprobs[p] = s.ref_logprobs[ref_cursor++];
                }
            }
        }
        u.effective_tokens = len;
        units.push_back(std::move(u));
    }

    // First-Fit Decreasing (FFD) bin packing into PackedSftBatch
    std::vector<size_t> order(units.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return units[a].input_ids.size() > units[b].input_ids.size();
    });

    std::vector<PackedSftBatch> batches;
    for (size_t ui : order) {
        const auto& u = units[ui];
        const int32_t ulen = static_cast<int32_t>(u.input_ids.size());
        PackedSftBatch* target = nullptr;
        for (auto& b : batches) {
            if (b.total_tokens + ulen <= max_tokens_per_batch) {
                target = &b;
                break;
            }
        }
        if (!target) {
            batches.emplace_back();
            target = &batches.back();
            target->cu_seqlens.push_back(0);
            target->has_ref_logp = u.has_ref;
        }
        const int32_t doc_id = static_cast<int32_t>(target->cu_seqlens.size()) - 1;
        target->input_ids.insert(target->input_ids.end(), u.input_ids.begin(), u.input_ids.end());
        target->labels.insert(target->labels.end(), u.labels.begin(), u.labels.end());
        target->position_ids.insert(target->position_ids.end(), u.position_ids.begin(), u.position_ids.end());
        target->doc_ids.insert(target->doc_ids.end(), ulen, doc_id);
        target->branch_ids.insert(target->branch_ids.end(), u.branch_ids.begin(), u.branch_ids.end());
        target->ref_logprobs.insert(target->ref_logprobs.end(), u.ref_logprobs.begin(), u.ref_logprobs.end());
        target->has_ref_logp = target->has_ref_logp && u.has_ref;
        target->total_tokens += ulen;
        target->effective_tokens += u.effective_tokens;
        target->total_loss_tokens += u.loss_tokens;
        target->cu_seqlens.push_back(target->total_tokens);
    }

    return batches;
}

namespace {

std::vector<ChatMessage> parse_messages_array(const JsonValue& arr_val) {
    std::vector<ChatMessage> msgs;
    for (const auto& item : arr_val.as_array()) {
        ChatMessage m;
        m.role = item.at("role").as_string();
        m.content = item.at("content").as_string();
        if (item.contains("reasoning_content")) {
            m.reasoning_content = item.at("reasoning_content").as_string();
        }
        msgs.push_back(std::move(m));
    }
    return msgs;
}

SftSample tokenize_prompt_completion(
    const Tokenizer& tok,
    const std::string& prompt_text,
    const std::string& full_text,
    int32_t max_seq_len) {
    auto p_ids = tok.encode(prompt_text, false);
    auto f_ids = tok.encode(full_text, false);
    if (static_cast<int32_t>(f_ids.size()) > max_seq_len) {
        f_ids.resize(max_seq_len);
    }
    SftSample s;
    s.input_ids = f_ids;
    s.labels.assign(f_ids.size(), -100);
    const size_t p_len = std::min(p_ids.size(), f_ids.size());
    for (size_t i = (p_len > 0 ? p_len - 1 : 0); i + 1 < f_ids.size(); ++i) {
        if (i + 1 >= p_len) {
            s.labels[i] = f_ids[i + 1];
            s.loss_tokens++;
        }
    }
    return s;
}

} // namespace

std::vector<SftSample> load_sft_jsonl(
    const std::string& path,
    const Tokenizer& tokenizer,
    int32_t max_seq_len,
    bool train_all_assistant_turns,
    bool enable_thinking) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open SFT JSONL: " + path);

    std::vector<SftSample> out;
    std::string line;
    ChatTemplateOptions opts;
    opts.enable_thinking = enable_thinking;

    while (std::getline(ifs, line)) {
        if (line.empty() || line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        JsonValue row = JsonParser::parse(line);
        SftSample s;

        if (row.contains("messages")) {
            auto msgs = parse_messages_array(row.at("messages"));
            if (msgs.empty()) continue;
            // Find last assistant turn (or all assistant turns)
            if (!train_all_assistant_turns) {
                int last_a = -1;
                for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) {
                    if (msgs[i].role == "assistant") { last_a = i; break; }
                }
                if (last_a < 0) continue;
                std::vector<ChatMessage> prefix_msgs(msgs.begin(), msgs.begin() + last_a);
                opts.add_generation_prompt = true;
                std::string p_txt = Tokenizer::apply_chat_template(prefix_msgs, opts);
                opts.add_generation_prompt = false;
                std::string f_txt = Tokenizer::apply_chat_template(msgs, opts);
                s = tokenize_prompt_completion(tokenizer, p_txt, f_txt, max_seq_len);
            } else {
                opts.add_generation_prompt = false;
                std::string f_txt = Tokenizer::apply_chat_template(msgs, opts);
                auto f_ids = tokenizer.encode(f_txt, false);
                if (static_cast<int32_t>(f_ids.size()) > max_seq_len) f_ids.resize(max_seq_len);
                s.input_ids = f_ids;
                s.labels.assign(f_ids.size(), -100);
                // Mark every assistant turn span
                for (size_t m = 0; m < msgs.size(); ++m) {
                    if (msgs[m].role != "assistant") continue;
                    std::vector<ChatMessage> pre(msgs.begin(), msgs.begin() + m);
                    std::vector<ChatMessage> inc(msgs.begin(), msgs.begin() + m + 1);
                    opts.add_generation_prompt = true;
                    auto pre_ids = tokenizer.encode(Tokenizer::apply_chat_template(pre, opts), false);
                    opts.add_generation_prompt = false;
                    auto inc_ids = tokenizer.encode(Tokenizer::apply_chat_template(inc, opts), false);
                    size_t lo = pre_ids.size();
                    size_t hi = std::min(inc_ids.size(), f_ids.size());
                    for (size_t i = (lo > 0 ? lo - 1 : 0); i + 1 < hi; ++i) {
                        if (i + 1 >= lo) {
                            s.labels[i] = f_ids[i + 1];
                            s.loss_tokens++;
                        }
                    }
                }
            }
        } else if (row.contains("prompt") && row.contains("completion")) {
            std::string p = row.at("prompt").as_string();
            std::string c = row.at("completion").as_string();
            s = tokenize_prompt_completion(tokenizer, p, p + c, max_seq_len);
        } else if (row.contains("text")) {
            auto ids = tokenizer.encode(row.at("text").as_string(), false);
            if (static_cast<int32_t>(ids.size()) > max_seq_len) ids.resize(max_seq_len);
            s.input_ids = ids;
            s.labels.assign(ids.size(), -100);
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                s.labels[i] = ids[i + 1];
                s.loss_tokens++;
            }
        } else {
            continue;
        }

        if (row.contains("ref_logprobs") && row.at("ref_logprobs").is_array()) {
            for (const auto& v : row.at("ref_logprobs").as_array()) {
                s.ref_logprobs.push_back(static_cast<float>(v.as_double()));
            }
        }
        if (s.loss_tokens > 0) out.push_back(std::move(s));
    }
    return out;
}

std::vector<DpoSample> load_dpo_jsonl(
    const std::string& path,
    const Tokenizer& tokenizer,
    int32_t max_seq_len,
    bool enable_thinking) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open DPO JSONL: " + path);

    std::vector<DpoSample> out;
    std::string line;
    ChatTemplateOptions opts;
    opts.enable_thinking = enable_thinking;

    while (std::getline(ifs, line)) {
        if (line.empty() || line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        JsonValue row = JsonParser::parse(line);
        DpoSample ds;

        if (row.contains("chosen_messages") && row.contains("rejected_messages")) {
            auto c_msgs = parse_messages_array(row.at("chosen_messages"));
            auto r_msgs = parse_messages_array(row.at("rejected_messages"));
            if (c_msgs.empty() || r_msgs.empty()) continue;
            // Shared prefix messages
            size_t common = 0;
            while (common + 1 < c_msgs.size() && common + 1 < r_msgs.size() &&
                   c_msgs[common].role == r_msgs[common].role &&
                   c_msgs[common].content == r_msgs[common].content) {
                ++common;
            }
            std::vector<ChatMessage> pre(c_msgs.begin(), c_msgs.begin() + common);
            opts.add_generation_prompt = true;
            auto p_ids = tokenizer.encode(Tokenizer::apply_chat_template(pre, opts), false);
            opts.add_generation_prompt = false;
            ds.chosen_ids = tokenizer.encode(Tokenizer::apply_chat_template(c_msgs, opts), false);
            ds.rejected_ids = tokenizer.encode(Tokenizer::apply_chat_template(r_msgs, opts), false);
            ds.prompt_len = static_cast<int32_t>(p_ids.size());
        } else if (row.contains("prompt") && row.contains("chosen") && row.contains("rejected")) {
            std::string p = row.at("prompt").as_string();
            std::string c = row.at("chosen").as_string();
            std::string r = row.at("rejected").as_string();
            auto p_ids = tokenizer.encode(p, false);
            ds.chosen_ids = tokenizer.encode(p + c, false);
            ds.rejected_ids = tokenizer.encode(p + r, false);
            ds.prompt_len = static_cast<int32_t>(p_ids.size());
        } else {
            continue;
        }

        if (static_cast<int32_t>(ds.chosen_ids.size()) > max_seq_len) ds.chosen_ids.resize(max_seq_len);
        if (static_cast<int32_t>(ds.rejected_ids.size()) > max_seq_len) ds.rejected_ids.resize(max_seq_len);
        if (row.contains("ref_chosen_logp") && row.contains("ref_rejected_logp")) {
            ds.has_ref_logp = true;
            ds.ref_chosen_logp = static_cast<float>(row.at("ref_chosen_logp").as_double());
            ds.ref_rejected_logp = static_cast<float>(row.at("ref_rejected_logp").as_double());
        }
        if (static_cast<int32_t>(ds.chosen_ids.size()) > ds.prompt_len &&
            static_cast<int32_t>(ds.rejected_ids.size()) > ds.prompt_len) {
            out.push_back(std::move(ds));
        }
    }
    return out;
}

} // namespace d2c::train
