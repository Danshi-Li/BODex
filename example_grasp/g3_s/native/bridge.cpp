// Thin TrajOpt cost adapter. The callback provides residuals and their sparse Jacobian.
// Squared terms are linearized by Gauss-Newton. Positive-part terms use SCO's exact hinge.
#include <trajopt_sco/optimizers.hpp>
#include <trajopt_sco/osqp_interface.hpp>
#include <trajopt_sco/expr_ops.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
namespace py=pybind11;
using namespace sco;
using Array=py::array_t<double,py::array::c_style | py::array::forcecast>;
using IArray=py::array_t<int,py::array::c_style | py::array::forcecast>;
class NativeCost final: public Cost {
 public:
  VarVector vars;
  py::function evaluate;
  NativeCost(VarVector v,py::function f):Cost("joint motion"),vars(std::move(v)),evaluate(std::move(f)){}
  VarVector getVars() override {return vars;}
  double value(const DblVec& x) override{
    return evaluate(Array(vars.size(),x.data()),false).cast<double>();
  }
  ConvexObjective::Ptr convex(const DblVec& x,Model* model) override{
    auto obj=std::make_shared<ConvexObjective>(model);
    py::tuple terms=evaluate(Array(vars.size(),x.data()),true).cast<py::tuple>();
    Array r=terms[0].cast<Array>(),data=terms[3].cast<Array>();
    IArray rows=terms[1].cast<IArray>(),cols=terms[2].cast<IArray>();
    int ns=terms[4].cast<int>();
    for(int j=0;j<r.size();j++){
      AffExpr e(r.at(j));
      for(int p=rows.at(j);p<rows.at(j+1);p++){
        int k=cols.at(p);
        double v=data.at(p);
        if(v==0.)continue;
        e.constant-=v*x.at(k);
        e.coeffs.push_back(v);
        e.vars.push_back(vars.at(k));
      }
      if(j<ns)obj->addQuadExpr(exprSquare(e));
      else obj->addHinge(e,1.);
    }
    return obj;
  }
};
PYBIND11_MODULE(sco_cpu,m){
 m.def("solve",[](DblVec x,DblVec lo,DblVec hi,py::function f,int max_iter,DblVec rates){
    if(x.size()!=hi.size()||x.size()!=lo.size())throw std::runtime_error("sizes");
    auto cfg=std::make_shared<OSQPModelConfig>();
    cfg->settings.verbose=0;
    cfg->settings.eps_abs=1.e-6;
    cfg->settings.eps_rel=1.e-6;
    cfg->settings.max_iter=3500;
    cfg->settings.polishing=1;
    auto prob=std::make_shared<OptProb>(ModelType::OSQP,cfg);
    std::vector<std::string> names;
    for(size_t i=0;i<x.size();i++)names.push_back("q"+std::to_string(i));
    auto v=prob->createVariables(names,lo,hi);
    prob->addCost(std::make_shared<NativeCost>(v,f));
    // Clamped cubic control polygon, first and last handles fixed. T = 4*x.back().
    size_t K=rates.size();
    if (v.size()!=K*29+1||K<3)throw std::runtime_error("control shape");
    for(size_t i=1;i<K;i++)for(size_t j=0;j<29;j++)for(double sign:{1.,-1.}){
      AffExpr a(0.);
      a.vars={v[i*29+j],v[(i-1)*29+j],v.back()};
      a.coeffs={sign,-sign,-rates[i]};
      prob->addLinearConstraint(a,INEQ);
    }
    BasicTrustRegionSQP sqp(prob);
    auto &p=sqp.getParameters();
    p.max_iter=max_iter;p.min_trust_box_size=0.0001;
    p.min_approx_improve=1e-6;p.min_approx_improve_frac=0.0001;
    p.trust_box_size=.10;
    sqp.initialize(x);
    auto status=sqp.optimize();
    auto &r=sqp.results();
    return py::make_tuple(r.x,static_cast<int>(status),toString(status),r.n_qp_solves,r.total_cost);
 });
}
