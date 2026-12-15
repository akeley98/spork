"""Code listing source for akeley98-proposal; must pass exocc.

Listings copied from ../amspork3/amspork3.py (keep in sync by hand if those change).
Listing directive format: spork_tex/README.md ("Source format") in https://github.com/akeley98/spork_tex.git
(installed copy: `python3 -m spork_tex.docs` lists it as "listing directives").
"""
from __future__ import annotations

from exo import *
from exo.stdlib.scheduling import *
from exo.scalars import f16, bf16, f32
from exo.platforms.cuda import *
from exo.platforms.Sm80 import *
from exo.platforms.Sm90 import *


# TeX: listing intro_cp_async 1
# TeX: listing intro_mma 1
M = 64
N = 256
K = 32
@proc
def instr_usage_example(src: f32[4] @ CudaGmemLinear):
  with CudaDeviceFunction(blockDim=128):
    for task in cuda_tasks(0, 1):
      dst: f32[4] @ CudaSmemLinear
      for tid in cuda_threads(0, 1):
        # Manual loop for cp.async vs cp.async instr
        # TeX: begin intro_cp_async
        # TeX: mark intro_cp_async loop start
        for i in seq(0, 4):
          dst[i] = src[i]
        # Replace with 4-at-once $\textbf{async}$ copy
        # TeX: mark intro_cp_async instr start
        Sm80_cp_async_1d(
        # TeX: color intro_cp_async elide "dst=f32, src=f32, size0=4"
          dst[0:4], src[0:4], dst=f32, src=f32, size0=4)
        # TeX: end intro_cp_async
        C: f32[M, N] @ CudaRmemLinear
        A: f32[M, K] @ CudaRmemLinear
        B: f32[N, K] @ CudaRmemLinear
        # Manual loops for wgmma
        # TeX: begin intro_mma
        # TeX: mark intro_mma left start
        # TeX: mark intro_mma loop end
        for m in seq(0, M):
          for n in seq(0, N):
            for k in seq(0, K):
              C[m, n] += (
                A[m, k] * B[n, k])
        # TeX: end intro_mma
      C: f32[4, 16, N] @ Sm90_TkRmemTileD(N)
      A: f32[M, K] @ Sm90_SmemSwizzled(128)
      B: f32[N, K] @ Sm90_SmemSwizzled(128)
      for wg in cuda_threads(0, 1, unit=cuda_warpgroup):
        # TeX: begin intro_mma
        # Replace with tensor core
        # TeX: mark intro_mma instr end
        Sm90_tk_mma_row_col(
          # TeX: color intro_mma elide ":, :, :" ":, :" 3:1 ":, :" 3:2 "D=f32, A=f32, B=f32, N=N, K=K"
          C[:, :, :], A[:, :], B[:, :], D=f32, A=f32, B=f32, N=N, K=K)
        # TeX: end intro_mma
      Fence(Sm80_generic, cuda_in_order)

del M
del N
del K


@instr
class do_something(InstrInfo):
    def behavior():
        pass

    def instance(self):
        self.instr_tl = cuda_in_order_instr
        self.coll_unit = cuda_thread

    def codegen(self, args):
        return ["// do_something"]


# TeX: listing overview_scope 1
@proc
def overview_scope_example():
  with CudaDeviceFunction(blockDim=128):
    # TeX: begin overview_scope
    for blk in cuda_tasks(0, 37):
      # scope-1 (CTA-scope)
      for w in cuda_threads(0, 4, unit=cuda_warp):
        # scope-2 (warp-scope)
        for t in cuda_threads(0, 32, unit=cuda_thread):
          # scope-3 (thread-scope)
          # TeX: end overview_scope
          do_something()
