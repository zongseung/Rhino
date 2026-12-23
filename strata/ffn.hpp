#pragma once
#include "strata/artifact/dequant.hpp"
#include <array>
#include <numeric>

namespace strata::deepseek4 {
using Vec=std::vector<float>;
struct Route {
    std::array<int,selected> ids{};
    std::array<float,selected> weights{};
};

struct Scalar {
    static float dot(unsigned type,const uint8_t* row,const float* x,int n) {
        float out=0, block[256];
        int step=type==8 ? 32 : 256;
        for (int i=0;i<n;i+=step) {
            switch (type) {
            case 1: dequantize_f16(row,block,step); row+=512; break;
            case 8: dequantize_q8_0(row,block); row+=34; break;
            case 12: dequantize_q4_K(row,block); row+=144; break;
            default: throw std::invalid_argument("unsupported FFN matrix");
            }
            for (int j=0;j<step;++j) out+=block[j]*x[i+j];
        }
        return out;
    }

    static void route(const float* logits,const float* bias,Route& r) {
        std::array<float,experts> p;
        for (int i=0;i<experts;++i) {
            float x=logits[i];
            p[i]=std::sqrt(x>20 ? x : x< -20 ? std::exp(x) : std::log1p(std::exp(x)));
        }
        if (bias) {
            std::array<int,experts> order;
            std::iota(order.begin(),order.end(),0);
            std::partial_sort(order.begin(),order.begin()+selected,order.end(),[&](int a,int b) {
                const float u=p[a]+bias[a], v=p[b]+bias[b];
                return u==v ? a<b : u>v;
            });
            std::copy_n(order.begin(),selected,r.ids.begin());
        }
        float sum=0;
        for (int id:r.ids) sum+=p.at(id);
        for (int i=0;i<selected;++i) r.weights[i]=p[r.ids[i]]/std::max(sum,0x1p-14f)*1.5f;
    }

    static void mid(float* out,const float* gate,const float* up,float limit) {
        for (int j=0;j<hidden;++j) {
            const float g=limit ? std::min(gate[j],limit) : gate[j];
            const float u=limit ? std::clamp(up[j],-limit,limit) : up[j];
            const float z=std::exp(-std::abs(g));
            out[j]=g*((g>=0 ? 1.0f : z)/(1+z))*u;
        }
    }
};

struct Result { Route route; Vec routed,shared,output; };

// Input is one post-normalization FFN vector. Only one matrix is staged at a time.
class FlashFFN {
    std::shared_ptr<const GgufFile> owner;
    const GgufFile& file;
    const std::string prefix;
    int layer;
    void read(const std::string& key,void* dst,size_t n,int slot=0) const {
        const auto* t=file.find(prefix+key);
        if (!t || !n || slot<0 || size_t(slot)>=tensor_payload_bytes(*t)/n ||
            !file.pread_at(file.data_start()+t->offset+uint64_t(slot)*n,dst,n))
            throw std::runtime_error("bad slice "+prefix+key);
        const auto* p=static_cast<const uint8_t*>(dst);
        if (std::all_of(p,p+n,[](uint8_t b){return b==0;}))
            throw std::runtime_error("empty slice, check local shard: "+prefix+key);
    }
    template<class Ops>
    Vec project(const std::string& key,const Vec& x,int slot=0) const {
        const auto* t=file.find(prefix+key);
        if (!t || t->shape[0]!=x.size()) throw std::invalid_argument("FFN input size");
        const size_t rows=t->shape[1];
        const size_t bytes=tensor_payload_bytes(*t)/(t->shape.size()==3 ? experts : 1);
        std::vector<uint8_t> buffer(bytes);
        read(key,buffer.data(),bytes,slot);
        Vec y(rows);
        if constexpr (std::is_same_v<decltype(Ops::dot), std::nullptr_t const>) {
            Ops::multiply(t->type,buffer,x,y);
        } else {
            for (size_t r=0;r<rows;++r)
                y[r]=Ops::dot(t->type,buffer.data()+r*(bytes/rows),x.data(),int(x.size()));
        }
        for (float v:y) if (!std::isfinite(v)) throw std::runtime_error("non-finite "+key);
        return y;
    }
    template<class Ops>
    Vec expert(const Vec& x,int id,float weight,bool shared) const {
        const std::string suffix=shared ? "_shexp.weight" : "_exps.weight";
        auto g=project<Ops>("ffn_gate"+suffix,x,id);
        auto u=project<Ops>("ffn_up"+suffix,x,id);
        Vec mid(hidden);
        Ops::mid(mid.data(),g.data(),u.data(),shared ? 0.0f : 10.0f);
        for (auto& v:mid) v*=weight;
        return project<Ops>("ffn_down"+suffix,mid,id);
    }
public:
    FlashFFN(const std::string& path,int l)
        :FlashFFN(std::make_shared<GgufFile>(path,16u<<20),l) {}
    FlashFFN(std::shared_ptr<const GgufFile> model,int l)
        :owner(std::move(model)),file(*owner),prefix("blk."+std::to_string(l)+"."),layer(l) {
        if (l<0 || l>=blocks)
            throw std::invalid_argument("expected DeepSeek V4 Flash block 0..42");
        auto error=check_engine_architecture(file,DeepSeek4FFNTarget{});
        if (!error.empty()) throw std::runtime_error(error);
    }
    size_t tensor_count() const { return file.tensors().size(); }
    template<class Ops=Scalar>
    Result forward(const Vec& x,int token) const {
        if (token<0 || token>=vocab || x.size()!=width) throw std::invalid_argument("bad token or FFN input");
        auto logits=project<Ops>("ffn_gate_inp.weight",x);
        Result result;
        auto& r=result.route;
        std::array<float,experts> bias;
        if (layer<hash_layers) {
            static_assert(sizeof(int)==4);
            read("ffn_gate_tid2eid.weight",r.ids.data(),sizeof(r.ids),token);
            for (int id:r.ids) if (id<0 || id>=experts) throw std::runtime_error("bad hash expert");
        } else {
            read("exp_probs_b.bias",bias.data(),sizeof(bias));
            for (auto b:bias) if (!std::isfinite(b)) throw std::runtime_error("non-finite bias");
        }
        Ops::route(logits.data(),layer<hash_layers ? nullptr : bias.data(),r);
        result.routed.assign(width,0);
        for (int k=0;k<selected;++k) {
            auto out=expert<Ops>(x,r.ids[k],r.weights[k],false);
            for (int j=0;j<width;++j) result.routed[j]+=out[j];
        }
        result.shared=expert<Ops>(x,0,1,true);
        result.output.resize(width);
        for (int j=0;j<width;++j) result.output[j]=result.routed[j]+result.shared[j];
        return result;
    }
};
} // namespace strata::deepseek4
