# Environment for training somtum on the Arc B580 (Intel XPU) without a
# system-wide driver install. Source it before `python train.py`:
#
#   source xpu_env.sh
#   python train.py ...
#
# Three pieces, all from Intel's own releases, extracted under
# ~/.local/opt/intel-xpu (override with XPU_ROOT):
#
# - neo/libze_intel_gpu.so.1: compute-runtime 26.44.40734.8. The distro's 26.27
#   aborts in zeInit on this card (`requiredPreemptionSurfaceSize == 0`).
# - igc/libigc.so.2: intel-graphics-compiler 2.43.9, the JIT the driver loads;
#   without it every kernel compile fails ("compilerInterface == nullptr").
# - ocl/libigdrcl.so + vendors/intel.icd: intel-opencl-icd 26.44, needed by
#   oneDNN's gemm path; without an OpenCL device conv backward raises
#   "could not create a primitive".
#
# OverridePreemptionSurfaceSizeInMb: on this kernel (xe 7.3) the driver reads
# CsrSizeInMb as 0, which trips the same assertion; 8 MB is the value every
# other platform table uses. NEOReadDebugKeys=1 is what makes NEO read it.

export XPU_ROOT="${XPU_ROOT:-$HOME/.local/opt/intel-xpu}"

export LD_LIBRARY_PATH="$XPU_ROOT/igc${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZE_ENABLE_ALT_DRIVERS="$XPU_ROOT/neo/libze_intel_gpu.so.1"
export OCL_ICD_VENDORS="$XPU_ROOT/ocl/vendors"
export NEOReadDebugKeys=1
export OverridePreemptionSurfaceSizeInMb=8
