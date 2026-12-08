#include "llama-adapter.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <map>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>

// vec

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }

    return tensors[il];
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir != nullptr) {
        cur = ggml_add(ctx, cur, layer_dir);
    }

    return cur;
}

bool llama_adapter_cvec::init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(tensors.empty());
    GGML_ASSERT(ctxs.empty());
    GGML_ASSERT(bufs.empty());

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ hparams.n_layer()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    // make tensors
    tensors.reserve(hparams.n_layer());
    tensors.push_back(nullptr); // there's never a tensor for layer 0
    for (size_t il = 1; il < hparams.n_layer(); il++) {
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
        tensors.push_back(tensor);
    }

    // allocate tensors / buffers and zero
    bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        layer_start = -1;
        layer_end   = -1;
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (tensors.empty()) {
        if (!init(model)) {
            return false;
        }
    }

    layer_start = il_start;
    layer_end   = il_end;

    for (size_t il = 1; il < hparams.n_layer(); il++) {
        assert(tensors[il] != nullptr);

        const size_t off = n_embd * (il - 1); // buffer doesn't have data for layer 0, since it's never present
        if (off + n_embd <= len) {
            ggml_backend_tensor_set(tensors[il], data + off, 0, n_embd * ggml_element_size(tensors[il]));
        }
    }

    return true;
}

// lora

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const std::string name(w->name);

    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

ggml_tensor * llama_adapter_lora::get_draft_weight(const char * name) const {
    if (draft_weights.empty()) {
        return nullptr;
    }
    const auto it = draft_weights.find(name);
    return it == draft_weights.end() ? nullptr : it->second;
}

ggml_tensor * llama_adapter_lora::get_draft_scale(const char * name) const {
    const auto it = draft_weights.find(std::string(name) + ".scale");
    return it == draft_weights.end() ? nullptr : it->second;
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter) {
    ggml_context * ctx_init;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter from file");
    }

    ggml_context_ptr ctx { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);
    bool dense = false;
    bool scaled_weights = false;
    bool allow_nvfp4 = false;

    // check metadata
    {
        const gguf_context * gguf_ctx = ctx_gguf.get();

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

        // get metadata as string
        for (int i = 0; i < gguf_get_n_kv(gguf_ctx); i++) {
            gguf_type type = gguf_get_kv_type(gguf_ctx, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(gguf_ctx, i)), gguf_get_arr_n(gguf_ctx, i))
                : gguf_type_name(type);
            const char * name = gguf_get_key(gguf_ctx, i);
            const size_t MAX_VALUE_LEN = 40;
            const std::string value = gguf_kv_to_str(gguf_ctx, i, MAX_VALUE_LEN);

            if (type != GGUF_TYPE_ARRAY) {
                adapter.gguf_kv.emplace(name, value);
            }

            std::string print_value = value.size() > MAX_VALUE_LEN ? format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str()) : value;
            replace_all(print_value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), print_value.c_str());
        }

        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(gguf_ctx, id));
        };
        auto get_kv_f32 = [&](const std::string & key) -> float {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? 0.0f : gguf_get_val_f32(gguf_ctx, id);
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        if (general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model.arch) {
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        dense = adapter_type == "solospec_dense";
        if (adapter_type != "lora" && !dense) {
            throw std::runtime_error("unsupported adapter.type: " + adapter_type);
        }
        if (dense && model.arch != LLM_ARCH_NEMOTRON_H && model.arch != LLM_ARCH_NEMOTRON_H_MOE) {
            throw std::runtime_error("dense SoloSpec requires a Nemotron H target");
        }

        const char * encoding_key = "solospec.dense_weight_encoding";
        const int encoding_id = gguf_find_key(gguf_ctx, encoding_key);
        if (encoding_id >= 0) {
            if (!dense || gguf_get_kv_type(gguf_ctx, encoding_id) != GGUF_TYPE_STRING) {
                throw std::runtime_error("unsupported SoloSpec dense weight encoding");
            }
            const auto encoding = get_kv_str(encoding_key);
            allow_nvfp4 = encoding == "nvfp4_scaled_f8_e4m3_bf16_round";
            if (encoding != "f8_e4m3_bf16_round" && !allow_nvfp4) {
                throw std::runtime_error("unsupported SoloSpec dense weight encoding: " + encoding);
            }
            scaled_weights = true;
        }

        adapter.alpha = get_kv_f32(llm_kv(LLM_KV_ADAPTER_LORA_ALPHA));

        // parse alora invocation sequence vector
        const auto & key = llm_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
        const int kid = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (kid >= 0) {
            if (dense) {
                throw std::runtime_error("dense SoloSpec does not support aLoRA invocation tokens");
            }
            if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_ARRAY) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            const auto arr_type = gguf_get_arr_type(ctx_gguf.get(), kid);
            if (arr_type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("invalid gguf element type for " + key);
            }
            const size_t seq_len = gguf_get_arr_n(ctx_gguf.get(), kid);
            const void * data = gguf_get_arr_data(ctx_gguf.get(), kid);
            adapter.alora_invocation_tokens.resize(seq_len);
            std::copy(
                (const llama_token *)data,
                (const llama_token *)data + seq_len,
                adapter.alora_invocation_tokens.begin());
        }
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf.get());
    if (dense && n_tensors == 0) {
        throw std::runtime_error("dense SoloSpec adapter contains no weights");
    }

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            if (!buft_ctx) {
                return nullptr;
            }
            ctx_map[buft] = buft_ctx;
            adapter.ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };
        return it->second;
    };

    // get extra buffer types of the CPU
    // TODO: a more general solution for non-CPU extra buft should be implemented in the future
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12593#pullrequestreview-2718659948
    std::vector<ggml_backend_buffer_type_t> buft_extra;
    {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }
        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_extra.emplace_back(*extra_bufts);
                ++extra_bufts;
            }
        }
    }

    auto get_model_tensor = [&](const std::string & name) {
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (!model_tensor || !model_tensor->buffer) {
            throw std::runtime_error("adapter tensor '" + name + "' does not have an allocated tensor in the base model");
        }
        return model_tensor;
    };

    auto get_dev_ctx = [&](const ggml_tensor * model_tensor) {
        auto * buft = ggml_backend_buffer_get_type(model_tensor->buffer);

        // do not load loras to extra buffer types (i.e. bufts for repacking) -> use the CPU in that case
        for (auto & ex : buft_extra) {
            if (ex == buft) {
                LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error(format("%s: no CPU backend found", __func__));
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);

                break;
            }
        }

        LLAMA_LOG_DEBUG("%s: adapter for '%s' -> '%s'\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));
        auto * dev_ctx = ctx_for_buft(buft);
        if (!dev_ctx) {
            throw std::runtime_error("failed to allocate adapter tensor context");
        }
        return dev_ctx;
    };

    auto dup_tensor = [](ggml_context * dev_ctx, ggml_tensor * src) {
        auto * dst = ggml_dup_tensor(dev_ctx, src);
        ggml_set_name(dst, src->name);
        return dst;
    };

    // Record the source and destination pairs for the common data upload.
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> tensors;
    if (dense) {
        static constexpr char scale_suffix[] = ".scale";
        const LLM_TN tn(model.arch);
        for (auto * src = ggml_get_first_tensor(ctx.get()); src; src = ggml_get_next_tensor(ctx.get(), src)) {
            const std::string name(src->name);
            if (scaled_weights && name.size() > sizeof(scale_suffix) - 1 &&
                    name.compare(name.size() - (sizeof(scale_suffix) - 1), sizeof(scale_suffix) - 1, scale_suffix) == 0) {
                continue;
            }
            const auto * model_tensor = model.get_tensor(name.c_str());
            int64_t n_in = 0;
            int64_t n_out = 0;
            for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) {
                const auto & layer = model.layers[il];
                if (layer.ssm_in_z && name == tn(LLM_TENSOR_SSM_IN, "weight", il)) {
                    model_tensor = layer.ssm_in_x_up;
                    n_in = layer.ssm_in_z->ne[0];
                    n_out = layer.ssm_in_z->ne[1] + layer.ssm_in_x_up->ne[1] +
                            layer.ssm_in_x_down->ne[1] - layer.ssm_in_x_up->ne[0];
                    break;
                }
                if (layer.ssm_out_down && name == tn(LLM_TENSOR_SSM_OUT, "weight", il)) {
                    model_tensor = layer.ssm_out_up;
                    n_in = layer.ssm_out_down->ne[0];
                    n_out = layer.ssm_out_up->ne[1];
                    break;
                }
                if (model_tensor && (model_tensor == layer.ssm_in || model_tensor == layer.ssm_out ||
                        model_tensor == layer.wqkv || model_tensor == layer.wq || model_tensor == layer.wk ||
                        model_tensor == layer.wv || model_tensor == layer.wo)) {
                    n_in = model_tensor->ne[0];
                    n_out = model_tensor->ne[1];
                    if (model_tensor == layer.ssm_in && layer.ssm_in_x_up) {
                        n_out += layer.ssm_in_x_up->ne[1];
                    }
                    break;
                }
            }
            const bool valid_type = scaled_weights ?
                (src->type == GGML_TYPE_F8_E4M3 || (allow_nvfp4 && src->type == GGML_TYPE_NVFP4)) :
                (src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16 || src->type == GGML_TYPE_BF16);
            if (!model_tensor || !model_tensor->buffer || !ggml_is_matrix(src) ||
                    src->ne[0] != n_in || src->ne[1] != n_out || !valid_type) {
                throw std::runtime_error("dense SoloSpec tensor '" + name + "' must match a supported base mixer projection");
            }

            auto * dev_ctx = get_dev_ctx(model_tensor);
            auto * dst = dup_tensor(dev_ctx, src);
            if (!adapter.draft_weights.emplace(name, dst).second) {
                throw std::runtime_error("duplicate dense SoloSpec tensor '" + name + "'");
            }
            tensors.emplace_back(src, dst);
            if (scaled_weights) {
                const std::string scale_name = name + scale_suffix;
                auto * scale_src = ggml_get_tensor(ctx.get(), scale_name.c_str());
                if (!scale_src || scale_src->type != GGML_TYPE_F32 || !ggml_is_scalar(scale_src)) {
                    throw std::runtime_error("packed SoloSpec tensor '" + name + "' requires an F32 scalar '" + scale_name + "'");
                }
                auto * scale_dst = dup_tensor(dev_ctx, scale_src);
                if (!adapter.draft_weights.emplace(scale_name, scale_dst).second) {
                    throw std::runtime_error("duplicate dense SoloSpec tensor '" + scale_name + "'");
                }
                tensors.emplace_back(scale_src, scale_dst);
            }
        }
        if (scaled_weights && tensors.size() != static_cast<size_t>(n_tensors)) {
            throw std::runtime_error("packed SoloSpec adapter has an unpaired scale tensor");
        }
    } else {
        std::map<std::string, llama_adapter_lora_weight> ab_map;
        auto str_endswith = [](const std::string & str, const std::string & suffix) {
            return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
        };

        for (auto * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
            std::string name(cur->name);
            if (str_endswith(name, ".lora_a")) {
                replace_all(name, ".lora_a", "");
                ab_map[name].a = cur;
            } else if (str_endswith(name, ".lora_b")) {
                replace_all(name, ".lora_b", "");
                ab_map[name].b = cur;
            } else if (!str_endswith(name, "_norm.weight")) {
                throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
            }
        }

        for (const auto & [name, w] : ab_map) {
            if (!w.a || !w.b) {
                throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
            }

            const auto * model_tensor = get_model_tensor(name);
            // Folded matmuls feed the LoRA delta the primal input. A latent lookup table stores rotated rows.
            if (model.hdmd.inverse_blocks.count(name)) {
                throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
            }

            if (str_endswith(name, "token_embd.weight")) {
                // The embedding path expects non-transposed B and flips A and B.
                if (model_tensor->ne[0] != w.b->ne[1] || model_tensor->ne[1] != w.a->ne[1]) {
                    throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
                }
            } else {
                if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
                    throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
                }
                if (w.a->ne[1] != w.b->ne[0]) {
                    throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
                }
            }

            auto * dev_ctx = get_dev_ctx(model_tensor);
            auto * tensor_a = dup_tensor(dev_ctx, w.a);
            auto * tensor_b = dup_tensor(dev_ctx, w.b);
            adapter.ab_map.emplace(name, llama_adapter_lora_weight(tensor_a, tensor_b));
            tensors.emplace_back(w.a, tensor_a);
            tensors.emplace_back(w.b, tensor_b);
        }
    }

    // allocate tensors / buffers and zero
    {
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s %s buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()),
                    dense ? "dense SoloSpec" : "LoRA", ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            adapter.bufs.emplace_back(std::move(buf));
        }
    }

    // set tensor data
    {
        std::vector<uint8_t> read_buf;
        const size_t file_size = gguf_file.size();
        const size_t data_offset = gguf_get_data_offset(ctx_gguf.get());
        for (const auto & [orig, dev] : tensors) {
            const int64_t index = gguf_find_tensor(ctx_gguf.get(), orig->name);
            if (index < 0) {
                throw std::runtime_error(format("adapter tensor '%s' has no GGUF metadata", orig->name));
            }
            const size_t offset = gguf_get_tensor_offset(ctx_gguf.get(), index);
            const size_t size = ggml_nbytes(orig);
            if (data_offset > file_size || offset > file_size - data_offset || size > file_size - data_offset - offset) {
                throw std::runtime_error(format("adapter tensor '%s' data is not within the file bounds", orig->name));
            }
            read_buf.resize(size);
            gguf_file.seek(data_offset + offset, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), size);
            if (scaled_weights && orig->type == GGML_TYPE_F32) {
                float scale;
                memcpy(&scale, read_buf.data(), sizeof(scale));
                if (!std::isfinite(scale) || scale <= 0.0f) {
                    throw std::runtime_error(format("packed SoloSpec tensor '%s' has an invalid scale", orig->name));
                }
            }
            ggml_backend_tensor_set(dev, read_buf.data(), 0, size);
        }
    }

    // register adapter with model
    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from %s adapter\n", __func__, tensors.size(), dense ? "dense SoloSpec" : "LoRA");
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = llama_adapter_lora_init_from_file_ptr(model, file);
    fclose(file);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());

        delete adapter;
    }

    return nullptr;
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto & it = adapter->gguf_kv.find(key);
    if (it == adapter->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int)adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter == nullptr) {
        return;
    }

    if (adapter->model != nullptr) {
        adapter->model->loras.erase(adapter);
        adapter->model = nullptr;
    }

    delete adapter;
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter) {
    if (!adapter) {
        return 0;
    }
    return adapter->alora_invocation_tokens.size();
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}
