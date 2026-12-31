import setuptools
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
extra = {"nvcc": ["--threads=8","-O3","--ftz=true","--fmad=true","--prec-div=false","--prec-sqrt=false"]}
setuptools.setup(name="kin_only", ext_modules=[CUDAExtension("curobo.curobolib.kinematics_fused_cu",
    ["src/curobo/curobolib/cpp/kinematics_fused_cuda.cpp","src/curobo/curobolib/cpp/kinematics_fused_kernel.cu"], extra_compile_args=extra)],
    cmdclass={"build_ext": BuildExtension})
