#pragma once
// Included by the patched GGUF reader after the GGUF types are defined.
// Flash has 43 transformer blocks. The compression schedule also names one NextN step.
namespace strata::deepseek4 {
inline constexpr int width=4096, hidden=2048, experts=256, selected=6, vocab=129280;
inline constexpr int blocks=43, hash_layers=3;
inline std::string check(const GgufFile& f) {
    const auto* arch = f.get("general.architecture");
    if (!arch || arch->s != "deepseek4") return "expected deepseek4";
    const std::map<std::string,double> geometry = {
        {"block_count",blocks}, {"nextn_predict_layers",1}, {"embedding_length",width},
        {"expert_count",experts}, {"expert_used_count",selected}, {"expert_shared_count",1},
        {"expert_feed_forward_length",hidden}, {"expert_gating_func",4}, {"expert_weights_scale",1.5},
        {"expert_weights_norm",1}, {"hash_layer_count",hash_layers}, {"vocab_size",vocab},
        {"attention.head_count",64}, {"attention.head_count_kv",1}, {"attention.sliding_window",128},
        {"attention.key_length",512}, {"attention.value_length",512}, {"attention.indexer.top_k",512},
        {"attention.q_lora_rank",1024}, {"attention.output_lora_rank",1024},
        {"hyper_connection.count",4}, {"hyper_connection.sinkhorn_iterations",20},
        {"rope.dimension_count",64}
    };
    for (const auto& [key, expected] : geometry) {
        const auto* v=f.get("deepseek4."+key);
        if (!v || !v->is_num() || v->num()!=expected) return "invalid deepseek4."+key;
    }
    const auto *ratios=f.get("deepseek4.attention.compress_ratios");
    const auto *limits=f.get("deepseek4.swiglu_clamp_exp");
    if (!ratios || ratios->type!=MetaType::ARRAY || ratios->items.size()!=blocks+1 ||
        !ratios->items.back().is_num() || ratios->items.back().num()!=0 ||
        !limits || limits->type!=MetaType::ARRAY || limits->items.size()!=blocks)
        return "invalid per-layer metadata";
    std::map<std::string,const TensorInfo*> index;
    std::vector<std::pair<uint64_t,uint64_t>> spans;
    for (const auto& t : f.tensors()) {
        const uint64_t bytes=tensor_payload_bytes(t);
        if (!index.emplace(t.name,&t).second || !bytes || !f.alignment() || t.offset%f.alignment()
            || t.offset>f.file_size()-f.data_start() || bytes>f.file_size()-f.data_start()-t.offset)
            return "invalid or truncated tensor "+t.name;
        spans.emplace_back(t.offset,t.offset+bytes);
    }
    std::sort(spans.begin(),spans.end());
    for (size_t i=1;i<spans.size();++i)
        if (spans[i].first<spans[i-1].second) return "overlapping tensor payloads";
    auto require=[&](const std::string& name, uint32_t type, std::vector<uint64_t> dims) {
        auto it=index.find(name);
        if (it==index.end() || it->second->type!=type || it->second->shape!=dims)
            throw std::invalid_argument("missing or incompatible tensor "+name);
        index.erase(it);
    };
    try {
        require("token_embd.weight",1,{width,vocab});
        require("output.weight",8,{width,vocab});
        require("output_norm.weight",0,{width});
        require("output_hc_base.weight",0,{4});
        require("output_hc_fn.weight",1,{16384,4});
        require("output_hc_scale.weight",0,{1});
        for (int l=0;l<blocks;++l) {
            const std::string b="blk."+std::to_string(l)+".";
            const uint64_t ratio=l<2 ? 0 : l%2 ? 128 : 4;
            if (!ratios->items[l].is_num() || ratios->items[l].num()!=ratio ||
                !limits->items[l].is_num() || limits->items[l].num()!=10) return "invalid layer policy "+b;
            require(b+"ffn_gate_inp.weight",1,{width,experts});
            require(b+"ffn_norm.weight",0,{width});
            if (l<hash_layers) require(b+"ffn_gate_tid2eid.weight",26,{selected,vocab});
            else require(b+"exp_probs_b.bias",0,{experts});
            for (std::string name : {"gate","up"}) {
                require(b+"ffn_"+name+"_exps.weight",12,{width,hidden,experts});
                require(b+"ffn_"+name+"_shexp.weight",8,{width,hidden});
            }
            require(b+"ffn_down_exps.weight",12,{hidden,width,experts});
            require(b+"ffn_down_shexp.weight",8,{hidden,width});
            for (std::string name : {"hc_attn","hc_ffn"}) {
                require(b+name+"_base.weight",0,{24});
                require(b+name+"_fn.weight",1,{16384,24});
                require(b+name+"_scale.weight",0,{3});
            }
            require(b+"attn_kv.weight",8,{width,512});
            require(b+"attn_kv_a_norm.weight",0,{512});
            require(b+"attn_norm.weight",0,{width});
            require(b+"attn_output_a.weight",8,{width,8192});
            require(b+"attn_output_b.weight",8,{8192,width});
            require(b+"attn_q_a.weight",8,{width,1024});
            require(b+"attn_q_a_norm.weight",0,{1024});
            require(b+"attn_q_b.weight",8,{1024,32768});
            require(b+"attn_sinks.weight",0,{64});
            if (ratio) {
                const uint64_t n=ratio==4 ? 1024 : 512;
                require(b+"attn_compressor_ape.weight",1,{n,ratio});
                require(b+"attn_compressor_gate.weight",1,{width,n});
                require(b+"attn_compressor_kv.weight",1,{width,n});
                require(b+"attn_compressor_norm.weight",0,{512});
            }
            if (ratio==4) {
                require(b+"indexer.attn_q_b.weight",1,{1024,8192});
                require(b+"indexer.proj.weight",1,{width,64});
                require(b+"indexer_compressor_ape.weight",1,{256,4});
                require(b+"indexer_compressor_gate.weight",1,{width,256});
                require(b+"indexer_compressor_kv.weight",1,{width,256});
                require(b+"indexer_compressor_norm.weight",0,{128});
            }
        }
    } catch (const std::invalid_argument& e) { return e.what(); }
    return index.empty() ? "" : "unexpected tensor "+index.begin()->first;
}
} // namespace strata::deepseek4
