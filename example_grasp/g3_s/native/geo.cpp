#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <mujoco/mujoco.h>
#include <vector>
#include <cstring>
namespace py=pybind11;
template<class T> using Vec=py::array_t<T,py::array::c_style|py::array::forcecast>;
py::tuple query(uintptr_t model,uintptr_t data,Vec<double> q,int palm,Vec<int> tag) {
 auto m=(mjModel*)model; auto d=(mjData*)data;
 const int n=q.shape(0),nv=m->nv;
 if(q.ndim()!=2||q.shape(1)!=29||nv<29||tag.size()!=m->nbody*m->nbody) throw std::invalid_argument("dimensions");
 Vec<double> pos({n,7}),jac({n,6,7}),ds({n,4}),grad({n,4,29});
 std::fill_n(grad.mutable_data(),n*4*29,0.);
 std::vector<double>a(3*nv),b(3*nv);
 for(int i=0;i<n;i++) {
  memcpy(d->qpos,q.data(i,0),29*sizeof(double));
  mj_fwdPosition(m,d);
  memcpy(pos.mutable_data(i,0),d->xpos+3*palm,3*sizeof(double));
  memcpy(pos.mutable_data(i,3),d->xquat+4*palm,4*sizeof(double));
  mj_jacBody(m,d,a.data(),b.data(),palm);
  for(int k=0;k<3;k++) {
   memcpy(jac.mutable_data(i,k,0),a.data()+k*nv,7*sizeof(double));
   memcpy(jac.mutable_data(i,k+3,0),b.data()+k*nv,7*sizeof(double));
  }
  int id[4]={-1,-1,-1,-1};double* s=ds.mutable_data(i,0);std::fill_n(s,4,.008);
  for(int j=0;j<d->ncon;j++) {
   auto& c=d->contact[j];
   if(c.geom[0]<0||c.geom[1]<0) continue;
   int L=m->geom_bodyid[c.geom[0]],R=m->geom_bodyid[c.geom[1]],k=tag.data()[L*m->nbody+R];
   if(k>=0&&s[k]>c.dist){id[k]=j;s[k]=c.dist;}
  }
  for(int k=0;k<4;k++) if(id[k]>=0) {
   auto& c=d->contact[id[k]];
   mj_jac(m,d,a.data(),nullptr,c.pos,m->geom_bodyid[c.geom[0]]);
   mj_jac(m,d,b.data(),nullptr,c.pos,m->geom_bodyid[c.geom[1]]);
   auto g=grad.mutable_data(i,k,0);
   for(int j=0;j<29;j++)for(int z=0;z<3;z++) g[j]+=c.frame[z]*(b[z*nv+j]-a[z*nv+j]);
  }
 }
 return py::make_tuple(pos,jac,ds,grad);
}
PYBIND11_MODULE(native_geo,m){m.def("query",&query);}
