#pragma once
// Binary stdin/stdout only, one outstanding token. The runner owns KV per layer.
// This compatibility harness deliberately does not implement a public listener.
static uint64_t calls=0;
#if defined(DEVICE_CUDA) || defined(DEVICE_METAL)
void start_device();
void multiply_device(unsigned,const unsigned char*,size_t,const float*,float*,unsigned,unsigned);
struct Accelerated: Scalar {
    static constexpr auto dot=nullptr;
    static void multiply(unsigned type,const std::vector<uint8_t>& w,const Vec& x,Vec& y) {
        require(x.size()<=4096 && y.size()<=4096 && w.size()<=(10u<<20),"matrix exceeds stage budget");
        int block,bytes;
        require((type==1 || type==8 || type==12) && strata::block_geometry(type,block,bytes)
            && x.size()%block==0 && w.size()==x.size()/block*bytes*y.size(),"invalid device matrix");
        multiply_device(type,w.data(),w.size(),x.data(),y.data(),x.size(),y.size());
        ++calls;
        if (std::getenv("RIHNO_CHECK_DOTS")) {
            double max_diff=0;
            for (unsigned r=0;r<y.size();++r) {
                float ref=Scalar::dot(type,w.data()+r*(w.size()/y.size()),x.data(),x.size());
                max_diff=std::max(max_diff,std::abs(double(ref)-y[r]));
            }
            if (max_diff!=0) std::cerr<<"call="<<calls<<" type="<<type<<" max_diff="<<max_diff<<std::endl;
        }
    }
};
using Compute=Accelerated;
#else
using Compute=Scalar;
static void start_device() {}
#endif
static void embed(const File& f,unsigned id,Vec& h) {
    const auto* t=f->find("token_embd.weight");
    uint8_t row[width*2];
    require(f->pread_at(f->data_start()+t->offset+id*sizeof row,row,sizeof row),"embedding");
    strata::dequantize_f16(row,h.data(),width);
    require(std::any_of(h.begin(),h.begin()+width,[](float x){return x!=0;}),"empty embedding");
    for(int i=1;i<4;++i) std::copy_n(h.begin(),width,h.begin()+i*width);
}
static Vec logits(const File& f,const Vec& norm) {
    const auto* t=f->find("output.weight");
    constexpr unsigned rows=1024, row_bytes=width/32*34;
    std::vector<uint8_t> buffer;
    Vec all(vocab);
    for(unsigned r=0;r<vocab;r+=rows) {
        unsigned n=std::min<unsigned>(rows,vocab-r);
        buffer.resize(n*row_bytes);
        require(f->pread_at(f->data_start()+t->offset+size_t(r)*row_bytes,buffer.data(),buffer.size()),"output read");
#if defined(DEVICE_CUDA) || defined(DEVICE_METAL)
        Vec part(n);
        Accelerated::multiply(8,buffer,norm,part);
        std::copy(part.begin(),part.end(),all.begin()+r);
#else
        for(unsigned i=0;i<n;++i) all[r+i]=Scalar::dot(8,buffer.data()+i*row_bytes,norm.data(),width);
#endif
    }
    finite_vec(all);
    require(*std::max_element(all.begin(),all.end())>0,"empty output");
    return all;
}
static void run_worker(File f,int first,int last) {
    require(first<=last && last<blocks,"bad layer range");
    start_device();
    auto s=make_state(256);
    Bundle weights(f);
    std::vector<FlashFFN> ff;
    ff.reserve(last-first+1);
    for(int i=first;i<=last;++i) ff.emplace_back(f,i);
    Vec h(hc),a(hc),norm(width);
    std::cerr<<"ready layers="<<first<<".."<<last<<std::endl;
    std::cout<<"READY "<<first<<" "<<last<<std::endl;
    for(unsigned pos=0;pos<256;++pos) {
        uint32_t packet[3];
        if(!std::cin.read((char*)packet,sizeof packet)) {
            require(std::cin.eof() && !std::cin.gcount(),"truncated packet");
            return;
        }
        auto [p,id,emit]=packet;
        require(p==pos && id<vocab && emit<2,"bad position, token or flag");
        if(!first) embed(f,id,h);
        else require(bool(std::cin.read((char*)h.data(),hc*4)),"missing tensor");
        finite_vec(h);
        for(int l=first;l<=last;++l) {
            weights.load(s.get(),l);
            require(flash_attention(s.get(),l,pos,h.data(),a.data(),1,0),"attention position");
            check_kv(s.get(),l,pos+1);
            flash_ffn_in(s.get(),a.data(),norm.data());
            finite_vec(norm);
            auto y=ff[l-first].forward<Compute>(norm,id);
            flash_ffn_out(s.get(),a.data(),y.output.data(),h.data());
            finite_vec(h);
        }
        Vec out;
        if(emit && last==42) {
            weights.load(s.get(),-1);
            flash_head(s.get(),h.data(),norm.data());
            out=logits(f,norm);
        }
        std::cerr<<"pos="<<pos<<" layers="<<first<<".."<<last<<" gpu_calls="<<calls<<std::endl;
        std::cout.write((char*)h.data(),h.size()*4);
        if(!out.empty()) std::cout.write((char*)out.data(),out.size()*4);
        std::cout.flush();
        require(bool(std::cout),"stream closed");
    }
}

// Isolated verification mode. Each connection owns a fresh session. On a
// partial acknowledgement the coordinator discards all five processes.
static void run_trial_worker(File f,int first,int last) {
    require(first<=last && last<blocks,"bad layer range");
    start_device();
    auto s=make_state(256);
    Bundle weights(f);
    std::vector<FlashFFN> ff;
    ff.reserve(last-first+1);
    for(int l=first;l<=last;++l) ff.emplace_back(f,l);
    std::cerr<<"ready layers="<<first<<".."<<last<<std::endl;
    std::cout<<"TRIAL1 "<<first<<" "<<last<<std::endl;
    unsigned pos=0;
    uint32_t previous=0;
    while(pos<256) {
        uint32_t header[3], ids[4];
        if(!std::cin.read((char*)header,sizeof header)) {
            require(std::cin.eof() && !std::cin.gcount(),"truncated trial");
            return;
        }
        auto [round,start,n]=header;
        require(round>previous && start==pos && n && n<=4 && n<=256-pos,"bad trial");
        require(bool(std::cin.read((char*)ids,n*4)),"missing token ids");
        Vec h(n*hc),a(n*hc),norm(width),row(hc);
        for(unsigned i=0;i<n;i++) {
            require(ids[i]<vocab,"bad id");
            if(!first) {
                embed(f,ids[i],row);
                std::copy(row.begin(),row.end(),h.begin()+i*hc);
            }
        }
        if(first) require(bool(std::cin.read((char*)h.data(),h.size()*4)),"missing residuals");
        finite_vec(h);
        for(int l=first;l<=last;l++) {
            weights.load(s.get(),l);
            require(flash_try(s.get(),l,pos,round,h.data(),a.data(),n),"trial failed");
            check_kv(s.get(),l,pos);
            for(unsigned i=0;i<n;i++) {
                flash_ffn_in(s.get(),a.data()+i*hc,norm.data());
                finite_vec(norm);
                auto y=ff[l-first].forward<Compute>(norm,ids[i]);
                flash_ffn_out(s.get(),a.data()+i*hc,y.output.data(),h.data()+i*hc);
            }
            finite_vec(h);
        }
        std::cout.write((char*)h.data(),h.size()*4);
        if(last==42) {
            weights.load(s.get(),-1);
            for(unsigned i=0;i<n;i++) {
                flash_head(s.get(),h.data()+i*hc,norm.data());
                Vec scores=logits(f,norm);
                std::cout.write((char*)scores.data(),scores.size()*4);
            }
        }
        std::cout.flush();
        uint32_t decision[2];
        require(bool(std::cin.read((char*)decision,sizeof decision)),"missing decision");
        require(decision[0]==round && decision[1]<=n,"invalid decision");
        for(int l=first;l<=last;l++) {
            require(flash_resolve(s.get(),l,round,decision[1]),"resolve failed");
            check_kv(s.get(),l,pos+decision[1]);
        }
        pos+=decision[1];
        previous=round;
        uint32_t ack[]={round,pos};
        std::cerr<<"round="<<round<<" pos="<<pos<<" keep="<<decision[1]<<" gpu_calls="<<calls<<std::endl;
        std::cout.write((char*)ack,sizeof ack).flush();
        require(bool(std::cout),"stream closed");
    }
}
