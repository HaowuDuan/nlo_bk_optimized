// Single-trajectory FP64 K2+Kf on its own Sobol map. No fast-math.
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
namespace fp64 {
constexpr int R=570, T=128;
using F=double;
struct alignas(16) D { F x,y,z,w; };
__device__ inline F poly(D p,F x){return p.x+x*(p.y+x*(p.z+x*p.w));}
__device__ inline F scale(F logq,const D *tab){
    F t=fma(logq,32.,512.);
    int k=__double2int_rd(t);
    if(k<0 || k>=2048) return NAN;
    F u=(t-k)-.5;
    return poly(tab[2*k],u)+u*u*u*u*poly(tab[2*k+1],u);
}
// Preserve the original 128-way binary tree, finalize within one warp.
__device__ inline F reduce(F x) {
    __shared__ F shared[T];
    int t=threadIdx.x;
    shared[t]=x; __syncthreads();
    if(t<64) shared[t]+=shared[t+64];
    __syncthreads();
    if(t<32){
        x=shared[t]+shared[t+32];
        #pragma unroll
        for(int k=16;k;k>>=1) x+=__shfl_down_sync(0xffffffff,x,k);
    }
    return x;
}
// double expm1(-x) equals -1 past x=40. Avoid the infinite argument
// for the explicit S=0 exterior, also when both logarithms are -infinity.
__device__ inline F unitdiff(F a,F b){
    F t=expm1(-fmin(fabs(a-b),40.));
    return a==b ? 0. : (a>=b ? -t : t);
}
__device__ inline F expo(F x){
    return x==-INFINITY ? 0. : exp(x);
}
// exp(w)*(exp(a)-exp(b)) = exp(w+max(a,b))*unitdiff(a,b).
// Both exterior logs may be -infinity. A zero difference then stays zero.
__device__ inline F integrand(const F *s,const F *v,int parent,F sc) {
    F c1=s[4]+s[3],c3=s[4]+s[1];
    F u1=unitdiff(s[1],c1),u3=unitdiff(s[3],c3),u2=unitdiff(s[2],s[0]);
    F a=expo(s[0]+fmax(s[1],c1))*u1;
    F bsw=expo(s[2]+fmax(s[3],c3))*u3;
    F top=fmax(s[2],s[0]);
    F f=-v[8]*expo(s[1]+top)*u2;
    F fs=v[9]*expo(s[3]+top)*u2;
    // The r-dependent half of the K2 cutoff is encoded as the first
    // parent index for which abs(k2)/r^4 <= 1e10. See fast.prepare.
    F k=(v[10]>parent && fabs(a)<1.e-10) ? 0. : v[6]*a;
    F sw=(v[11]>parent && fabs(bsw)<1.e-10) ? 0. : v[7]*bsw;
    F t2=.5*(k+sw)*sc,tf=.5*(f+fs)*sc;
    return (isfinite(t2)?t2:0.)+(isfinite(tf)?tf:0.);
}
template<bool cached> __global__ void sum_block(const F* __restrict__ geo,
      const int* __restrict__ off,const F* __restrict__ g,const D* __restrict__ coef,
      const F* __restrict__ rt,const D* __restrict__ table,F* partial,int m,int nblock,int start){
    int block=start+blockIdx.x,j=block*T+threadIdx.x;
    int parent=blockIdx.y+1;
    F value=0.;
    if(j<m){
        F lr=g[parent],v[12],s[5];
        #pragma unroll
        for(int i=0;i<12;++i) v[i]=geo[i*m+j];
        #pragma unroll
        for(int i=0;i<5;++i){
            int k=parent+off[i*m+j];
            int index=k<0 ? R : (k>=R ? R+1 : k);
            F x=lr+v[i]-g[min(max(k,0),R)];
            s[i]=poly(coef[R+2+index],x);
        }
        F sc=cached ? rt[static_cast<int64_t>(blockIdx.y)*m+j] : scale(rt[0]-(lr+v[5]),table);
        value=integrand(s,v,parent,sc);
    }
    F sum=reduce(value);
    if(!threadIdx.x) partial[blockIdx.y*nblock+block]=sum;
}
__global__ void finish(const F *part,F *out,int nblock,int m){
    F sum=0.;
    for(int i=threadIdx.x;i<nblock;i+=T) sum+=part[blockIdx.x*nblock+i];
    F tot=reduce(sum);
    if(!threadIdx.x)out[blockIdx.x]=tot/m;
}
}
using namespace fp64;
extern "C" int evaluate(cudaStream_t st,int mode,int m,const F *g,const D *coef,
     const F *geom,const int *offset,const F *rt,const D *table,F *part,F *out){
    int nblock=(m+T-1)/T;
    for(int start=0;start<nblock;start+=512){
        int count=std::min(512,nblock-start);
        #define LAUNCH(V) sum_block<V><<<dim3(count,R),T,0,st>>>(geom,offset,g,coef,rt,table,part,m,nblock,start)
        if(mode) {LAUNCH(true);} else {LAUNCH(false);}
        #undef LAUNCH
    }
    finish<<<R,T,0,st>>>(part,out,nblock,m);
    return cudaGetLastError();
}


__global__ void fill_cache(const F* g,const F* geo,const F* rt,const D* table,F* out,int m) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<m) out[static_cast<int64_t>(blockIdx.y)*m+j]=scale(rt[0]-(g[blockIdx.y+1]+geo[5*m+j]),table);
}
extern "C" int fill(cudaStream_t st,int m,const F* g,const F* geo,const F* rt,const D* table,F* out){
    fill_cache<<<dim3((m+255)/256,R),256,0,st>>>(g,geo,rt,table,out,m);
    return cudaGetLastError();
}
