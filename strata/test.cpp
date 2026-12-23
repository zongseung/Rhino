#include "ffn.hpp"
#include <iostream>
using namespace strata::deepseek4;
extern "C" float reference_dot(unsigned,const uint8_t*,const float*,int);
extern "C" void reference_route(const float*,const float*,int*,float*);
extern "C" void reference_mid(float*,const float*,const float*,float);
struct Ds4 {
    static constexpr auto dot=reference_dot;
    static constexpr auto mid=reference_mid;
    static void route(const float* logits,const float* bias,Route& r) {
        reference_route(logits,bias,r.ids.data(),r.weights.data());
    }
};

template<class T>
void compare(const char* name,const T& a,const T& b) {
    double diff=0,norm=0,peak=0;
    for (size_t i=0;i<a.size();++i) {
        double d=double(a[i])-b[i];
        diff+=d*d;
        norm+=double(b[i])*b[i];
        peak=std::max(peak,std::abs(d));
    }
    double relative=std::sqrt(diff/norm);
    std::cout<<name<<" relative_l2="<<relative<<" max_abs="<<peak<<'\n';
    if (!std::isfinite(relative) || relative>0.0001) throw std::runtime_error("parity failed");
}

static void test_layer(const char* path,int layer) {
    FlashFFN model(path,layer);
    std::cout<<"deepseek4 tensors="<<model.tensor_count()<<" layer="<<layer<<std::endl;
    Vec x(width);
    for (int i=0;i<width;++i) x[i]=std::sin(i*0.71f)+std::cos(i*0.13f);
    const auto a=model.forward(x,42);
    const auto b=model.forward<Ds4>(x,42);
    std::cout<<"experts";
    for (int id:a.route.ids) std::cout<<" "<<id;
    std::cout<<'\n';
    if (a.route.ids!=b.route.ids) throw std::runtime_error("routing mismatch");
    compare("weights",a.route.weights,b.route.weights);
    compare("routed",a.routed,b.routed);
    compare("shared",a.shared,b.shared);
    compare("ffn",a.output,b.output);
}

int main(int argc,char** argv) try {
    if (argc<3) throw std::invalid_argument("expected MODEL LAYER...");
    for (int i=2;i<argc;++i) {
        size_t consumed=0;
        int layer=std::stoi(argv[i],&consumed);
        if (consumed!=std::strlen(argv[i])) throw std::invalid_argument("invalid layer");
        test_layer(argv[1],layer);
    }
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
