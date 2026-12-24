"""Causal attention on Apple GPU: hand-written Metal kernels, from the textbook version to a matrix-unit-aware one, against MLX's own."""
import sys; from util import *; import mlx.core as mx
HEAD = "#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
# v0: one thread per (head, query): dot products, softmax, weighted sum, all scalar
V0 = """uint h=thread_position_in_grid.y, i=thread_position_in_grid.x; const int L=q_shape[1], D=q_shape[2]; const float s=1.0f/sqrt((float)D); device const T*Q=q+(h*L+i)*D; device const T*K=k+h*L*D; device const T*V=v+h*L*D; float acc[D_]={0}; float m=-INFINITY, Z=0;
for(int j=0;j<=int(i);j++){float d=0; for(int c=0;c<D;c++)d+=float(Q[c])*float(K[j*D+c]); d*=s; float nm=max(m,d), r=exp(m-nm), e=exp(d-nm); for(int c=0;c<D;c++)acc[c]=acc[c]*r+e*float(V[j*D+c]); Z=Z*r+e; m=nm;} for(int c=0;c<D;c++)out[(h*L+i)*D+c]=T(acc[c]/Z);"""
# v1: same, vectorised by 4 and with the max updated once per block of keys
V1 = """uint h=thread_position_in_grid.y, i=thread_position_in_grid.x; const int L=q_shape[1], D=D_, W=D_/4; const float s=1.0f/sqrt((float)D); device const vec<T,4>*Q=(device const vec<T,4>*)(q+(h*L+i)*D); device const vec<T,4>*K=(device const vec<T,4>*)(k+h*L*D); device const vec<T,4>*V=(device const vec<T,4>*)(v+h*L*D); vec<T,4> ql[W]; for(int c=0;c<W;c++)ql[c]=Q[c]*T(s); float4 acc[W]; for(int c=0;c<W;c++)acc[c]=0; float m=-INFINITY, Z=0; const int B=8;
for(int j0=0;j0<=int(i);j0+=B){int n=min(B,int(i)+1-j0); float d[B]; float nm=m; for(int b=0;b<n;b++){vec<T,4> t=0; device const vec<T,4>*kk=K+(j0+b)*W; for(int c=0;c<W;c++)t=fma(ql[c],kk[c],t); d[b]=float(t.x)+float(t.y)+float(t.z)+float(t.w); nm=max(nm,d[b]);} float r=exp(m-nm); m=nm; Z*=r; for(int b=0;b<n;b++){d[b]=exp(d[b]-m); Z+=d[b];} for(int c=0;c<W;c++){float4 a=acc[c]*r; for(int b=0;b<n;b++)a+=d[b]*float4(V[(j0+b)*W+c]); acc[c]=a;}} device vec<T,4>*O=(device vec<T,4>*)(out+(h*L+i)*D); for(int c=0;c<W;c++)O[c]=vec<T,4>(acc[c]/Z);"""
# v2: one SIMD group (32 threads) handles 32 queries x 32 keys tiles with 8x8 matrix instructions; scores live in registers / threadgroup memory
V2 = """typedef matrix<T,8,8> M; const int L=q_shape[1]; const T s=T(1.0f/sqrt((float)D_)); const uint h=threadgroup_position_in_grid.y; const int i0=int(threadgroup_position_in_grid.x)*TQ; const uint sg=simdgroup_index_in_threadgroup, sl=thread_index_in_simdgroup;
device const T*Q=q+(h*L+i0)*D_; device const T*K=k+h*L*D_; device const T*V=v+h*L*D_; device T*O=out+(h*L+i0)*D_;
// each SIMD group owns 8 queries
const int qs=int(sg)*8; simdgroup_matrix<T,8,8> qm[D_/8], ac[D_/8]; for(int c=0;c<D_/8;c++){qm[c]=simdgroup_matrix<T,8,8>(0);simdgroup_load(qm[c],Q+qs*D_+c*8,D_); ac[c]=simdgroup_matrix<T,8,8>(0);}
threadgroup T*S=tg+sg*8*TK; float m[8], Z[8]; const int row=sl/4; // lanes 0..31 hold rows (sl/4) in groups of 4
for(int a=0;a<8;a++){m[a]=-INFINITY;Z[a]=0;} const int last=i0+qs+7;
for(int j0=0;j0<=last;j0+=TK){
 const int nk=min(TK,(last+8-j0)/8*8);
 for(int t=0;t<nk;t+=8){simdgroup_matrix<T,8,8> r(0),km; for(int c=0;c<D_/8;c++){simdgroup_load(km,K+(j0+t)*D_+c*8,D_,ulong2(0,0),true); simdgroup_multiply_accumulate(r,qm[c],km,r);} simdgroup_store(r,S+t,TK);}
 simdgroup_barrier(mem_flags::mem_threadgroup);
 // softmax update: lane sl works on row sl%8 , columns sl/8 + 4*u
 T f[8]; for(int a=0;a<8;a++){const int lim=min(nk-1,i0+qs+a-j0); float nm=-INFINITY; for(int u=int(sl);u<=lim;u+=32)nm=max(nm,float(S[a*TK+u])*float(s)); nm=max(m[a],simd_max(nm)); float e=0; for(int u=int(sl);u<nk;u+=32){float w=u<=lim?exp(float(S[a*TK+u])*float(s)-nm):0; S[a*TK+u]=T(w); e+=w;} float r=lim<0?1.0f:exp(m[a]-nm); if(m[a]==-INFINITY)r=0; if(lim>=0)m[a]=nm; Z[a]=Z[a]*r+simd_sum(e); f[a]=T(r);}
 simdgroup_barrier(mem_flags::mem_threadgroup);
 simdgroup_matrix<T,8,8> R(0); { threadgroup T*dg=tg+NSG*8*TK+sg*64; if(sl<8)for(int b=0;b<8;b++)dg[sl*8+b]=int(sl)==b?f[sl]:T(0); simdgroup_barrier(mem_flags::mem_threadgroup); simdgroup_load(R,dg,8);} 
 for(int c=0;c<D_/8;c++)ac[c]=R*ac[c];
 for(int t=0;t<nk;t+=8){simdgroup_matrix<T,8,8> w,vm; simdgroup_load(w,S+t,TK); for(int c=0;c<D_/8;c++){simdgroup_load(vm,V+(j0+t)*D_+c*8,D_); simdgroup_multiply_accumulate(ac[c],w,vm,ac[c]);}}
}
{ threadgroup T*dg=tg+NSG*8*TK+sg*64; if(sl<8)for(int b=0;b<8;b++)dg[sl*8+b]=int(sl)==b?T(1.0f/Z[sl]):T(0); simdgroup_barrier(mem_flags::mem_threadgroup); simdgroup_matrix<T,8,8> R; simdgroup_load(R,dg,8); for(int c=0;c<D_/8;c++){ac[c]=R*ac[c]; simdgroup_store(ac[c],O+qs*D_+c*8,D_);} }"""
# v3: loops swapped. Only the TK/8 score tiles stay in registers; queries are reloaded and accumulators live in threadgroup memory, so nothing spills when D grows
V3 = V2.replace("simdgroup_matrix<T,8,8> qm[D_/8], ac[D_/8]; for(int c=0;c<D_/8;c++){qm[c]=simdgroup_matrix<T,8,8>(0);simdgroup_load(qm[c],Q+qs*D_+c*8,D_); ac[c]=simdgroup_matrix<T,8,8>(0);}", "threadgroup T*A=tg+NSG*(8*TK+64)+sg*8*D_; for(int c=int(sl);c<8*D_;c+=32)A[c]=0; simdgroup_barrier(mem_flags::mem_threadgroup);")
V3 = V3.replace("for(int t=0;t<nk;t+=8){simdgroup_matrix<T,8,8> r(0),km; for(int c=0;c<D_/8;c++){simdgroup_load(km,K+(j0+t)*D_+c*8,D_,ulong2(0,0),true); simdgroup_multiply_accumulate(r,qm[c],km,r);} simdgroup_store(r,S+t,TK);}",
 "simdgroup_matrix<T,8,8> r[TK/8]; for(int t=0;t<TK/8;t++)r[t]=simdgroup_matrix<T,8,8>(0); for(int c=0;c<D_/8;c++){simdgroup_matrix<T,8,8> qc,km; simdgroup_load(qc,Q+qs*D_+c*8,D_); for(int t=0;t<nk/8;t++){simdgroup_load(km,K+(j0+8*t)*D_+c*8,D_,ulong2(0,0),true); simdgroup_multiply_accumulate(r[t],qc,km,r[t]);}} for(int t=0;t<nk/8;t++)simdgroup_store(r[t],S+8*t,TK);")
i, j = V3.index(" for(int c=0;c<D_/8;c++)ac[c]=R*ac[c];"), V3.index("{ threadgroup T*dg=tg+NSG*8*TK+sg*64; if(sl<8)for(int b=0;b<8;b++)dg[sl*8+b]=int(sl)==b?T(1.0f/Z[sl])")
V3 = V3[:i] + " for(int t=0;t<nk/8;t++)simdgroup_load(r[t],S+8*t,TK); for(int c=0;c<D_/8;c++){simdgroup_matrix<T,8,8> a,vm; simdgroup_load(a,A+c*8,D_); a=R*a; for(int t=0;t<nk/8;t++){simdgroup_load(vm,V+(j0+8*t)*D_+c*8,D_); simdgroup_multiply_accumulate(a,r[t],vm,a);} simdgroup_store(a,A+c*8,D_);} simdgroup_barrier(mem_flags::mem_threadgroup);\n}\n" + V3[j:].replace("{ac[c]=R*ac[c]; simdgroup_store(ac[c],O+qs*D_+c*8,D_);}", "{simdgroup_matrix<T,8,8> a; simdgroup_load(a,A+c*8,D_); a=R*a; simdgroup_store(a,O+qs*D_+c*8,D_);}")
# v4: GEMM micro-kernel blocking. The width is cut in slices of 64 (8 tiles): v2's fast register layout is kept, and each reload is amortised over TK keys
V4 = V3[:V3.index(" simdgroup_matrix<T,8,8> r[TK/8];")] if " simdgroup_matrix<T,8,8> r[TK/8];" in V3 else V3[:V3.index("simdgroup_matrix<T,8,8> r[TK/8];")]
V4 += """for(int g=0;g<D_/64;g++){simdgroup_matrix<T,8,8> qm[8]; for(int c=0;c<8;c++){qm[c]=simdgroup_matrix<T,8,8>(0);simdgroup_load(qm[c],Q+qs*D_+g*64+c*8,D_);}
  for(int t=0;t<nk;t+=8){simdgroup_matrix<T,8,8> r(0),km; if(g)simdgroup_load(r,S+t,TK); for(int c=0;c<8;c++){simdgroup_load(km,K+(j0+t)*D_+g*64+c*8,D_,ulong2(0,0),true); simdgroup_multiply_accumulate(r,qm[c],km,r);} simdgroup_store(r,S+t,TK);} simdgroup_barrier(mem_flags::mem_threadgroup);}"""
_m = V3[V3.index("simdgroup_barrier(mem_flags::mem_threadgroup);\n // softmax"):V3.index(" for(int t=0;t<nk/8;t++)simdgroup_load(r[t],S+8*t,TK);")]
V4 += "\n" + _m + """ for(int g=0;g<D_/64;g++){simdgroup_matrix<T,8,8> ac[8]; for(int c=0;c<8;c++){simdgroup_load(ac[c],A+g*64+c*8,D_); ac[c]=R*ac[c];}
  for(int t=0;t<nk;t+=8){simdgroup_matrix<T,8,8> w,vm; simdgroup_load(w,S+t,TK); for(int c=0;c<8;c++){simdgroup_load(vm,V+(j0+t)*D_+g*64+c*8,D_); simdgroup_multiply_accumulate(ac[c],w,vm,ac[c]);}} for(int c=0;c<8;c++)simdgroup_store(ac[c],A+g*64+c*8,D_);} simdgroup_barrier(mem_flags::mem_threadgroup);
}
""" + V3[V3.rindex("{ threadgroup T*dg="):]
_c = {}
def kern(name):
    if name not in _c: _c[name] = mx.fast.metal_kernel(name=name, input_names=["q", "k", "v"], output_names=["out"], header=HEAD, source={"v0": V0, "v1": V1, "v2": "threadgroup T tg[NSG*(8*TK+64)];\n" + V2, "v3": "threadgroup T tg[NSG*(8*TK+64+8*D_)];\n" + V3, "v4": "threadgroup T tg[NSG*(8*TK+64+8*D_)];\n" + V4}[name])
    return _c[name]
def attn(name, q, k, v, TK=32, NSG=4):
    H, L, D = q.shape; T = q.dtype
    if name == "mlx": return mx.fast.scaled_dot_product_attention(q[None], k[None], v[None], scale=D**-.5, mask="causal")[0]
    if name == "naive": s = (q @ k.transpose(0, 2, 1)) * D**-.5; m = mx.triu(mx.full((L, L), -1e4 if T == mx.float16 else -1e9, T), 1); return mx.softmax(s + m, -1, precise=True) @ v
    if name in ("v0", "v1"): return kern(name)(inputs=[q, k, v], template=[("T", T), ("D_", D)], grid=(L, H, 1), threadgroup=(32, 1, 1), output_shapes=[q.shape], output_dtypes=[T])[0]
    TQ = 8 * NSG; return kern(name)(inputs=[q, k, v], template=[("T", T), ("D_", D), ("TK", TK), ("TQ", TQ), ("NSG", NSG)], grid=(L // TQ * 32 * NSG, H, 1), threadgroup=(32 * NSG, 1, 1), output_shapes=[q.shape], output_dtypes=[T])[0]
if __name__ == "__main__":
    for D in (64, 128):
        for T in (mx.float32, mx.float16):
            mx.random.seed(1); q, k, v = (mx.random.normal((4, 512, D)).astype(T) for _ in range(3)); g = lambda x: np.array(x.astype(mx.float32), dtype=np.float64); Q, K, V = g(q), g(k), g(v); S = Q @ K.transpose(0, 2, 1) / D**.5; S[:, np.triu_indices(512, 1)[0], np.triu_indices(512, 1)[1]] = -np.inf; W = np.exp(S - S.max(-1, keepdims=True)); ref = (W / W.sum(-1, keepdims=True)) @ V
            for n in ("mlx", "naive", "v0", "v1", "v2", "v3", "v4"): o = g(attn(n, q, k, v)); print(D, T, n, "rel err %.1e" % (np.linalg.norm(o - ref) / np.linalg.norm(ref)))
