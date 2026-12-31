// G3 right arm + Sharpa adapter to upstream VAMP RRTC. MuJoCo owns the
// scene meshes, contact masks, static transforms and narrow phase.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <mujoco/mujoco.h>
#include <vamp/planning/rrtc.hh>
#include <vamp/planning/simplify.hh>
#include <chrono>
#include <random>
namespace py = pybind11;
using namespace vamp;
using V = FloatVector<8>;
using Q = FloatVector<29>;
using Block = FloatVector<8,29>;
using State = std::array<float,29>;
using P = std::array<V,3>;
using R = std::array<V,4>;
static_assert(FloatVectorWidth==8);

P vec(const double* p){ return {V(p[0]),V(p[1]),V(p[2])}; }
R quat(const double* p){ return {V(p[0]),V(p[1]),V(p[2]),V(p[3])}; }
P operator+(const P& a,const P& b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};}
P cross(const P& a,const P& b){
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
R mul(const R& a,const R& b){
    return {a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3],
            a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
            a[0]*b[2]+a[2]*b[0]+a[3]*b[1]-a[1]*b[3],
            a[0]*b[3]+a[3]*b[0]+a[1]*b[2]-a[2]*b[1]};
}
P rotate(const R& a,const P& b){
    P v{a[1],a[2],a[3]}, u=cross(v,b), t=cross(v,u);
    for(int j=0;j<3;++j) t[j]=b[j]+(u[j]*a[0]+t[j])*2.f;
    return t;
}
V sqdist(const P& a,const P& b){
    V x=a[0]-b[0],y=a[1]-b[1],z=a[2]-b[2];
    return x*x+y*y+z*z;
}

struct Scene {
    mjModel* m;
    mjData* d;
    int palm, obj, base, first, last, mount;
    P target;
    bool approach = true;
    double anchor = .05;
    std::vector<P> pos,centers;
    std::vector<R> rot;
    std::vector<int> moving,hand,object;
    std::vector<char> neighbor;  // clutter: other free bodies, static world obstacles
    std::vector<std::pair<int,int>> near;
    int blocks=0, states=0, queries=0;
    Scene(mjModel* m,mjData* d,int palm,int obj,int torso,const std::array<double,3>& goal)
        : m(m),d(d),palm(palm),obj(obj),mount(torso),target(vec(goal.data())),
          pos(m->nbody),centers(m->ngeom),rot(m->nbody) {
        if(mj_version()!=mjVERSION_HEADER || m->njnt<30 || m->nq!=36+7*(m->njnt-30) ||
           obj<1 || obj>=m->nbody || m->body_jntadr[obj]<29)
            throw std::invalid_argument("Expected a G3 scene with a floating target");
        neighbor.assign(m->nbody,0);
        for(int j=29;j<m->njnt;++j){
            if(m->jnt_type[j]!=mjJNT_FREE) throw std::invalid_argument("Expected only free surrounding objects");
            neighbor[m->jnt_bodyid[j]]=m->jnt_bodyid[j]!=obj;
        }
        first=m->jnt_bodyid[0]; base=m->body_parentid[first];
        last=m->jnt_bodyid[28];
        while(last+1<m->nbody && m->body_parentid[last+1]>=first) ++last;
        for(int j=0;j<29;++j){
            if(m->jnt_type[j]!=mjJNT_HINGE || m->jnt_qposadr[j]!=j ||
               m->qpos0[j]!=0 || mju_norm3(m->jnt_pos+3*j)>1e-10 ||
               m->body_jntnum[m->jnt_bodyid[j]]!=1)
                throw std::invalid_argument("Unexpected joint transform");
        }
        if(palm<first || palm>last || obj<=last) throw std::invalid_argument("body order");
        for(int b=first+1;b<=last;++b)
            if(m->body_parentid[b]<first) throw std::invalid_argument("disconnected chain");
        mj_fwdPosition(m,d);
        pos[base]=vec(d->xpos+3*base); rot[base]=quat(d->xquat+4*base);
        for(int g=0;g<m->ngeom;++g){
            int b=m->geom_bodyid[g];
            if(!(m->geom_contype[g]|m->geom_conaffinity[g]))continue;
            if(b>=first && b<=last){
                moving.push_back(g);
                if(b>=palm) hand.push_back(g);
            }
            if(b==obj){object.push_back(g); centers[g]=vec(d->geom_xpos+3*g);}
        }
        if(hand.empty()||object.empty())throw std::invalid_argument("empty collision geometry");
    }
    void fk(const Block& x){
        for(int b=first;b<=last;++b){
            int a=m->body_parentid[b], j=m->body_jntadr[b];
            pos[b]=pos[a]+rotate(rot[a],vec(m->body_pos+3*b));
            rot[b]=mul(rot[a],quat(m->body_quat+4*b));
            if(j>=0){
                V half=x[j]*.5f, s=half.sin();
                const auto* u=m->jnt_axis+3*j;
                rot[b]=mul(rot[b],{half.cos(),s*u[0],s*u[1],s*u[2]});
            }
            auto& q=rot[b];
            // AVX VAMP sqrt uses an approximate reciprocal square root.
            // Normalize with full precision before rotating child offsets.
            V norm=q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3];
            norm.data[0]=_mm256_sqrt_ps(norm.data[0]);
            V inv=V(1.f)/norm;
            for(auto& v:q) v=v*inv;
        }
        // Conservative 8-wide broad phase for the hand-object clearance test.
        near.clear();
        for(int h:hand){
            int b=m->geom_bodyid[h];
            P p=pos[b]+rotate(rot[b],vec(m->geom_pos+3*h));
            for(int o:object){
                if(!((m->geom_contype[h]&m->geom_conaffinity[o])|
                     (m->geom_contype[o]&m->geom_conaffinity[h])))continue;
                float radius=m->geom_rbound[h]+m->geom_rbound[o]+.00302;
                if((sqdist(p,centers[o])<=radius*radius).any()) near.emplace_back(h,o);
            }
        }
    }
    // Use the same mesh contacts as the Python verifier. mj_collision reads
    // body, inertia and geom frames. All other bodies remain at the fixed scene.
    void load(int lane){
        for(int b=first;b<=last;++b){
            auto* p=d->xpos+3*b; auto* q=d->xquat+4*b;
            for(int j=0;j<3;++j)p[j]=pos[b][j].element(lane);
            for(int j=0;j<4;++j)q[j]=rot[b][j].element(lane);
            mju_normalize4(q); mju_quat2Mat(d->xmat+9*b,q);
            mj_local2Global(d,d->xipos+3*b,d->ximat+9*b,m->body_ipos+3*b,m->body_iquat+4*b,b,m->body_sameframe[b]);
        }
        for(int g:moving)
            mj_local2Global(d,d->geom_xpos+3*g,d->geom_xmat+9*g,m->geom_pos+3*g,m->geom_quat+4*g,m->geom_bodyid[g],m->geom_sameframe[g]);
    }
    int test(int lane){
        ++states;
        load(lane);
        const double distance=std::sqrt(sqdist(pos[palm],target).element(lane));
        const bool touch=!approach && distance<=.012;
        // The first-arrival radius is fixed before either tree on leg 2 grows.
        // Evaluate clearance as a function of pose, never of RRT traversal order.
        const double u=std::clamp((distance-.012)/std::max(anchor-.012,1e-6),0.,1.);
        const double margin=approach ? .003 : .003*u*(2.-u);
        mj_collision(m,d);
        for(int j=0;j<d->ncon;++j){
            const auto& c=d->contact[j];
            int a=m->geom_bodyid[c.geom[0]], b=m->geom_bodyid[c.geom[1]];
            if(a<first||a>last)std::swap(a,b);
            if(a<first||a>last)continue;
            if(b==0||b==obj||neighbor[b]){
                if(touch && a>=palm && b==obj)continue;
                return b==obj?3:2;
            }
            if(c.dist< -1e-5 && !(a==first && b==mount))return 1;
        }
        if(touch)return 0;
        for(auto [h,o]:near){
            ++queries;
            if(mj_geomDistance(m,d,h,o,.0031,nullptr)<margin)return 4;
        }
        return 0;
    }
    bool valid(const Block& x){
        ++blocks; fk(x);
        for(int k=7;k>=0;--k)if(test(k))return false;
        return true;
    }
};
static thread_local Scene* active=nullptr;
struct G3 {
    // Sampler::next already returns physical radians. Needed by the unused perturb routine.
    static void scale_configuration(Q&) noexcept {}
    static constexpr std::size_t dimension=29;
    using Configuration=Q;
    struct alignas(FloatVectorAlignment) ConfigurationBuffer:std::array<float,Q::num_scalars_rounded>{};
    template<std::size_t N> using ConfigurationBlock=FloatVector<N,29>;
    template<std::size_t N> static bool fkcc(const collision::Environment<FloatVector<N>>&,const ConfigurationBlock<N>& x){
        static_assert(N==8);return active->valid(x);
    }
    template<std::size_t N> static bool fkcc_attach(const collision::Environment<FloatVector<N>>&,const ConfigurationBlock<N>&){return false;}
};
struct Sampler: rng::RNG<G3>{
    State a,b;
    int seed;
    std::mt19937 gen;
    Sampler(State a,State b,int seed):a(a),b(b),seed(seed),gen(seed){}
    void reset()noexcept override{gen.seed(seed);}
    Q next()noexcept override{
        State x;
        std::uniform_real_distribution<float> u(0,1);
        std::normal_distribution<float> z(0,1);
        float t=u(gen);bool global=u(gen)<.1;
        for(int j=0;j<29;++j){
            auto* r=active->m->jnt_range+2*j;
            float lo=r[0]+1e-5,hi=r[1]-1e-5;
            float sigma=j<7?(active->approach?.11f:.022f):.14f;
            x[j]=global?lo+(hi-lo)*u(gen):std::clamp(a[j]+t*(b[j]-a[j])+sigma*z(gen),lo,hi);
        }
        return Q(x);
    }
};
py::dict search(Scene& sc,State a,State b,int seed,bool approach,int iters){
    sc.approach=approach; sc.blocks=sc.states=sc.queries=0;
    active=&sc;
    planning::RRTCSettings opt;
    opt.range=approach?.35f:.16f;opt.max_iterations=iters;opt.max_samples=4096;
    collision::Environment<V> env;
    auto result=planning::RRTC<G3,8,48>::solve(Q(a),Q(b),env,opt,std::make_shared<Sampler>(a,b,seed));
    active=nullptr;
    std::vector<State> out;
    for(auto& q:result.path){
        G3::ConfigurationBuffer buf{};q.to_array(buf.data());
        State x;std::copy_n(buf.begin(),29,x.begin());out.push_back(x);
    }
    py::dict info;
    info["path"]=out; info["iterations"]=result.iterations;info["blocks"]=sc.blocks;
    info["states"]=sc.states;info["pairs"]=sc.queries;info["ns"]=result.nanoseconds;
    return info;
}
// Apply VAMP's default SHORTCUT + BSPLINE to one leg only, preserving the via state.
py::dict simplify_leg(Scene& sc, const std::vector<State>& rows, bool approach, int seed){
    if(rows.size()<2) throw std::invalid_argument("Leg needs two endpoints");
    sc.approach=approach;
    sc.blocks=sc.states=sc.queries=0;
    planning::Path<G3> input;
    for(const auto& row:rows) input.emplace_back(row);
    collision::Environment<V> env;
    planning::SimplifySettings settings;
    active=&sc;
    auto result=planning::simplify<G3,8,48>(input,env,settings,
        std::make_shared<Sampler>(rows.front(),rows.back(),seed));
    active=nullptr;
    std::vector<State> out;
    for(auto& q:result.path){
        G3::ConfigurationBuffer buf{};
        q.to_array(buf.data());
        State x;
        std::copy_n(buf.begin(),29,x.begin());
        out.push_back(x);
    }
    py::dict info;
    info["path"]=out; info["iterations"]=result.iterations; info["states"]=sc.states;
    info["ns"]=result.nanoseconds;
    return info;
}
PYBIND11_MODULE(vamp_g3,mod){
    py::class_<Scene>(mod,"Scene")
    .def(py::init([](py::object model,py::object data,int palm,int obj,int torso,std::array<double,3> goal){
        if(!py::isinstance(model,py::module_::import("mujoco").attr("MjModel"))||
           !py::isinstance(data,py::module_::import("mujoco").attr("MjData"))||
           data.attr("model").ptr()!=model.ptr())throw std::invalid_argument("Expected matching MuJoCo model/data");
        return std::make_unique<Scene>(reinterpret_cast<mjModel*>(model.attr("_address").cast<uintptr_t>()),
          reinterpret_cast<mjData*>(data.attr("_address").cast<uintptr_t>()),palm,obj,torso,goal);
    }),py::keep_alive<1,2>(),py::keep_alive<1,3>())
    .def_readwrite("anchor",&Scene::anchor)
    .def("search",&search)
    .def("simplify",&simplify_leg)
    .def("probe",[](Scene& s,const std::array<State,8>& rows,bool approach){
        Block x;
        for(int j=0;j<29;++j){
            std::array<float,8> vals;
            for(int k=0;k<8;++k)vals[k]=rows[k][j];
            x[j]=V(vals);
        }
        s.approach=approach; s.fk(x);
        py::list out;
        for(int k=0;k<8;++k){
            int error=s.test(k);
            std::vector<double> p;
            for(int g:s.moving)p.insert(p.end(),s.d->geom_xpos+3*g,s.d->geom_xpos+3*g+3);
            out.append(py::make_tuple(error,p));
        }
        return out;
    });
}
