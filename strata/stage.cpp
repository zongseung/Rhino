#include "ffn.hpp"
#include "attention.h"
#include <iostream>
#include <limits>
using namespace strata::deepseek4;
using File=std::shared_ptr<const strata::GgufFile>;
constexpr unsigned hc=4*width;
using State=std::unique_ptr<flash_state,decltype(&flash_free)>;
static State make_state(unsigned n) {
    State s(flash_create(n),flash_free);
    if (!s) throw std::invalid_argument("capacity outside verification range");
    return s;
}
static void require(bool ok,const char* msg) { if(!ok) throw std::runtime_error(msg); }
static void finite_vec(const Vec& v) {
    require(std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);}),"nonfinite activation");
}

class Bundle {
    File file;
    std::vector<flash_field> fields;
    std::vector<uint8_t> data;
public:
    explicit Bundle(File f):file(std::move(f)){data.reserve(160u<<20);}
    void load(flash_state* s,int l) {
        data.clear(); fields.clear();
        std::string p=l<0?"":"blk."+std::to_string(l)+".";
        auto add=[&](const char *name){
            std::string k=name;
            if (k=="indexer_attn_q_b" || k=="indexer_proj") k[7]='.';
            auto t=file->find(p+k+".weight");
            require(t!=nullptr,"required tensor absent");
            size_t n=tensor_payload_bytes(*t), off=data.size();
            require(n && n+off<=(160u<<20),"invalid block size");
            fields.push_back({name,off,n,t->shape[0],t->shape.size()==2?t->shape[1]:0,t->type});
            data.resize(off+n);
            require(file->pread_at(file->data_start()+t->offset,data.data()+off,n),"tensor read failed");
            require(std::any_of(data.begin()+off,data.end(),[](auto x){return x!=0;}),"empty sparse weight");
        };
        if(l<0) {
            for(auto k:{"output_hc_fn","output_hc_scale","output_hc_base","output_norm"}) add(k);
        } else {
            for(auto k:{"hc_attn_fn","hc_attn_scale","hc_attn_base","attn_norm","attn_q_a",
                "attn_q_a_norm","attn_q_b","attn_kv","attn_kv_a_norm","attn_sinks","attn_output_a",
                "attn_output_b","hc_ffn_fn","hc_ffn_base","hc_ffn_scale","ffn_norm"}) add(k);
            if(l>=2) for(auto k:{"attn_compressor_ape","attn_compressor_kv","attn_compressor_gate","attn_compressor_norm"}) add(k);
            if(l>=2 && l%2==0) for(auto k:{"indexer_attn_q_b","indexer_proj","indexer_compressor_ape",
                "indexer_compressor_kv","indexer_compressor_gate","indexer_compressor_norm"}) add(k);
        }
        bind(s);
    }
    void bind(flash_state* s) { flash_bind(s,data.data(),data.size(),fields.data(),fields.size()); }
};
static void check_kv(flash_state* state,int l,unsigned n) {
    unsigned kv[3]; flash_stats(state,l,kv);
    unsigned ratio=l<2?0:l%2?128:4;
    require(kv[0]==std::min(n,128u) && kv[1]==(ratio?n/ratio:0) && kv[2]==(ratio==4?n/4:0),"KV row mismatch");
}
static void check_trial(File file,int l,unsigned n) {
    require(n>0 && n<=256,"trial prefix length outside 1..256");
    auto ref=make_state(n+12), trial=make_state(n+12);
    Bundle weights(file);
    weights.load(ref.get(),l);
    weights.bind(trial.get());
    Vec input((n+12)*hc),x(input.size()),y(input.size()),candidates(4*hc),draft(4*hc);
    for(size_t i=0;i<input.size();++i) input[i]=0.08f*std::sin(0.031f*i)+0.12f*std::cos(0.007f*i);
    for(auto *s:{ref.get(),trial.get()})
        require(flash_attention(s,l,0,input.data(),x.data(),n,1),"trial prefill");
    unsigned pos=n;
    uint64_t round=0;
    for(unsigned keep:{0u,1u,2u,3u,4u}) {
        ++round;

        // Rejected suffixes deliberately differ from the next true input.
        for(unsigned i=0;i<4*hc;i++)
            candidates[i]=input[pos*hc+i]*(i<keep*hc ? 1.0f : -1.0f);
        require(flash_try(trial.get(),l,pos,round,candidates.data(),draft.data(),4),"try");
        check_kv(trial.get(),l,pos);
        require(!flash_resolve(trial.get(),l,round+1,1),"wrong round");
        require(!flash_resolve(trial.get(),l,round,5),"overcommit");
        require(!flash_attention(trial.get(),l,pos,input.data(),y.data(),1,0),"write during trial");
        require(flash_resolve(trial.get(),l,round,keep),"resolve");
        require(!flash_resolve(trial.get(),l,round,keep),"double commit");
        require(!flash_try(trial.get(),l,pos+keep,round,candidates.data(),draft.data(),1),"stale round");
        if(keep) {
            require(flash_attention(ref.get(),l,pos,input.data()+pos*hc,x.data(),keep,0),"reference");
            require(std::equal(x.begin(),x.begin()+keep*hc,draft.begin()),"accepted output differs");
        }
        pos+=keep;
        check_kv(trial.get(),l,pos);
    }
    std::cerr<<"trial layer="<<l<<" prefix="<<n<<" keep=0,1,2,3,4 exact"<<std::endl;
}
static void check_attention(File file,int l,unsigned n) {
    require(n>1 && n<=256,"attention check length outside 2..256");
    auto a=make_state(n+1),b=make_state(n+1);
    Bundle weights(file);
    weights.load(a.get(),l); weights.bind(b.get());
    Vec input((n+1)*hc),x(input.size()),y(input.size());
    for(size_t i=0;i<input.size();++i) input[i]=0.08f*std::sin(0.031f*i)+0.12f*std::cos(0.007f*i);
    require(flash_attention(a.get(),l,0,input.data(),x.data(),n+1,0),"serial");
    require(flash_attention(b.get(),l,0,input.data(),y.data(),n,1),"batch");
    require(!flash_attention(b.get(),l,n-1,input.data(),y.data(),1,0),"duplicate position accepted");
    require(flash_attention(b.get(),l,n,input.data()+n*hc,y.data()+n*hc,1,0),"decode");
    check_kv(a.get(),l,n+1); check_kv(b.get(),l,n+1);
    finite_vec(x);finite_vec(y);
    double worst=0;
    for(unsigned i=0;i<=n;++i) {
        double norm=0,diff=0;
        for(unsigned j=i*hc;j<(i+1)*hc;++j) {
            double delta=x[j]-y[j]; norm+=double(x[j])*x[j];diff+=delta*delta;
        }
        require(norm>0,"zero output");
        worst=std::max(worst,std::sqrt(diff/norm));
    }
    unsigned kv[3]; flash_stats(b.get(),l,kv);
    std::cerr<<"attention layer="<<l<<" tokens="<<n+1<<" raw="<<kv[0]<<" compressed="<<kv[1]
             <<" index="<<kv[2]<<" worst_relative_L2="<<worst<<std::endl;
    require(worst<=1e-4,"serial/batch divergence");
}
#ifdef RIHNO_PRECISION
static void check_precision(File file,int l,unsigned n) {
    const unsigned ratio=l%2?128:4;
    require(l>=2 && n>=ratio && n<=256 && (n+1)%ratio!=0,
            "need compressed rows and no new compressed row on decode, up to 256 tokens");
    Bundle weights(file);
    Vec input((n+1)*hc),prefill(n*hc),out(hc),reference(hc);
    for(size_t i=0;i<input.size();++i) input[i]=0.08f*std::sin(0.031f*i)+0.12f*std::cos(0.007f*i);
    for(int mode=0;mode<3;mode++) {
        flash_precision_begin(mode);
        auto s=make_state(n+1);
        if (!mode) weights.load(s.get(),l);
        else weights.bind(s.get());
        require(flash_attention(s.get(),l,0,input.data(),prefill.data(),n,1),"prefill");
        check_kv(s.get(),l,n);
        const double error=std::sqrt(flash_precision_error());
        require(std::isfinite(error),"empty or nonfinite KV");
        require(flash_attention(s.get(),l,n,input.data()+n*hc,out.data(),1,0),"decode");
        finite_vec(out);
        if(!mode) { reference=out; continue; }
        double diff=0, norm=0;
        for(unsigned j=0;j<hc;j++) {
            double delta=double(reference[j])-out[j];
            diff+=delta*delta;
            norm+=double(reference[j])*reference[j];
        }
        require(norm>0,"zero reference");
        std::cout<<"layer="<<l<<" prefill="<<n<<" format="<<(mode==2?"bf16":"fp16")
                 <<" kv_relative_L2="<<error<<" output_relative_L2="<<std::sqrt(diff/norm)<<std::endl;
    }
}
#endif
#ifndef VERIFY_ONLY
#include "runner.hpp"
#endif
int main(int argc,char** argv) try {
    if(argc!=5) throw std::invalid_argument("MODEL check|trial|precision LAYER PREFILL or MODEL worker|trial-worker FIRST LAST");
    auto file=std::make_shared<strata::GgufFile>(argv[1],16u<<20);
    const auto err=strata::check_engine_architecture(*file,strata::DeepSeek4FFNTarget{});
    if(!err.empty()) throw std::invalid_argument(err);
    int first=std::stoi(argv[3]),last=std::stoi(argv[4]);
    require(first>=0 && first<blocks,"invalid layer");
    if(std::string(argv[2])=="check") check_attention(file,first,last);
    else if(std::string(argv[2])=="trial") check_trial(file,first,last);
#ifdef RIHNO_PRECISION
    else if(std::string(argv[2])=="precision") check_precision(file,first,last);
#endif
#ifndef VERIFY_ONLY
    else if(std::string(argv[2])=="trial-worker") run_trial_worker(file,first,last);
    else if(std::string(argv[2])=="worker") run_worker(file,first,last);
#endif
    else throw std::invalid_argument("invalid operation");
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"stage error: "<<e.what()<<std::endl;
    return 1;
}
