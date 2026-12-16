; Kernels that run one RDNA4 (gfx12) matrix instruction on what the host puts in each lane's
; registers, for compat/matrix_probe/build.py. One wave of 32 threads: thread t reads its A and B
; (16 bytes each), its C (32 bytes), writes its D (32 bytes) and the lane it ran in.
target triple = "amdgcn-amd-amdhsa"

declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.mbcnt.lo(i32, i32)
declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v2i32(i1 immarg, <2 x i32>, i1 immarg, <2 x i32>, <8 x i32>, i1 immarg)
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(<8 x half>, <8 x half>, <8 x float>)
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16(<8 x i16>, <8 x i16>, <8 x float>)

define protected amdgpu_kernel void @iu8_uu(i64 %ia, i64 %ib, i64 %ic, i64 %id, i64 %il) #0 {
  %pa = inttoptr i64 %ia to ptr addrspace(1)
  %pb = inttoptr i64 %ib to ptr addrspace(1)
  %pc = inttoptr i64 %ic to ptr addrspace(1)
  %pd = inttoptr i64 %id to ptr addrspace(1)
  %pl = inttoptr i64 %il to ptr addrspace(1)
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)
  %ql = getelementptr inbounds i32, ptr addrspace(1) %pl, i32 %t
  store i32 %lane, ptr addrspace(1) %ql, align 4
  %qa = getelementptr inbounds <4 x i32>, ptr addrspace(1) %pa, i32 %t
  %qb = getelementptr inbounds <4 x i32>, ptr addrspace(1) %pb, i32 %t
  %qc = getelementptr inbounds <8 x i32>, ptr addrspace(1) %pc, i32 %t
  %qd = getelementptr inbounds <8 x i32>, ptr addrspace(1) %pd, i32 %t
  %a = load <2 x i32>, ptr addrspace(1) %qa, align 4
  %b = load <2 x i32>, ptr addrspace(1) %qb, align 4
  %c = load <8 x i32>, ptr addrspace(1) %qc, align 4
  %d = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v2i32(i1 false, <2 x i32> %a, i1 false, <2 x i32> %b, <8 x i32> %c, i1 false)
  store <8 x i32> %d, ptr addrspace(1) %qd, align 4
  ret void
}

define protected amdgpu_kernel void @iu8_ss(i64 %ia, i64 %ib, i64 %ic, i64 %id, i64 %il) #0 {
  %pa = inttoptr i64 %ia to ptr addrspace(1)
  %pb = inttoptr i64 %ib to ptr addrspace(1)
  %pc = inttoptr i64 %ic to ptr addrspace(1)
  %pd = inttoptr i64 %id to ptr addrspace(1)
  %pl = inttoptr i64 %il to ptr addrspace(1)
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)
  %ql = getelementptr inbounds i32, ptr addrspace(1) %pl, i32 %t
  store i32 %lane, ptr addrspace(1) %ql, align 4
  %qa = getelementptr inbounds <4 x i32>, ptr addrspace(1) %pa, i32 %t
  %qb = getelementptr inbounds <4 x i32>, ptr addrspace(1) %pb, i32 %t
  %qc = getelementptr inbounds <8 x i32>, ptr addrspace(1) %pc, i32 %t
  %qd = getelementptr inbounds <8 x i32>, ptr addrspace(1) %pd, i32 %t
  %a = load <2 x i32>, ptr addrspace(1) %qa, align 4
  %b = load <2 x i32>, ptr addrspace(1) %qb, align 4
  %c = load <8 x i32>, ptr addrspace(1) %qc, align 4
  %d = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v2i32(i1 true, <2 x i32> %a, i1 true, <2 x i32> %b, <8 x i32> %c, i1 false)
  store <8 x i32> %d, ptr addrspace(1) %qd, align 4
  ret void
}

define protected amdgpu_kernel void @f32_f16(i64 %ia, i64 %ib, i64 %ic, i64 %id, i64 %il) #0 {
  %pa = inttoptr i64 %ia to ptr addrspace(1)
  %pb = inttoptr i64 %ib to ptr addrspace(1)
  %pc = inttoptr i64 %ic to ptr addrspace(1)
  %pd = inttoptr i64 %id to ptr addrspace(1)
  %pl = inttoptr i64 %il to ptr addrspace(1)
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)
  %ql = getelementptr inbounds i32, ptr addrspace(1) %pl, i32 %t
  store i32 %lane, ptr addrspace(1) %ql, align 4
  %qa = getelementptr inbounds <4 x i32>, ptr addrspace(1) %pa, i32 %t
  %qb = getelementptr inbounds <4 x i32>, ptr addrspace(1) %pb, i32 %t
  %qc = getelementptr inbounds <8 x i32>, ptr addrspace(1) %pc, i32 %t
  %qd = getelementptr inbounds <8 x i32>, ptr addrspace(1) %pd, i32 %t
  %a = load <8 x half>, ptr addrspace(1) %qa, align 4
  %b = load <8 x half>, ptr addrspace(1) %qb, align 4
  %c = load <8 x float>, ptr addrspace(1) %qc, align 4
  %d = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(<8 x half> %a, <8 x half> %b, <8 x float> %c)
  store <8 x float> %d, ptr addrspace(1) %qd, align 4
  ret void
}

define protected amdgpu_kernel void @f32_bf16(i64 %ia, i64 %ib, i64 %ic, i64 %id, i64 %il) #0 {
  %pa = inttoptr i64 %ia to ptr addrspace(1)
  %pb = inttoptr i64 %ib to ptr addrspace(1)
  %pc = inttoptr i64 %ic to ptr addrspace(1)
  %pd = inttoptr i64 %id to ptr addrspace(1)
  %pl = inttoptr i64 %il to ptr addrspace(1)
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %lane = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)
  %ql = getelementptr inbounds i32, ptr addrspace(1) %pl, i32 %t
  store i32 %lane, ptr addrspace(1) %ql, align 4
  %qa = getelementptr inbounds <4 x i32>, ptr addrspace(1) %pa, i32 %t
  %qb = getelementptr inbounds <4 x i32>, ptr addrspace(1) %pb, i32 %t
  %qc = getelementptr inbounds <8 x i32>, ptr addrspace(1) %pc, i32 %t
  %qd = getelementptr inbounds <8 x i32>, ptr addrspace(1) %pd, i32 %t
  %a = load <8 x i16>, ptr addrspace(1) %qa, align 4
  %b = load <8 x i16>, ptr addrspace(1) %qb, align 4
  %c = load <8 x float>, ptr addrspace(1) %qc, align 4
  %d = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16(<8 x i16> %a, <8 x i16> %b, <8 x float> %c)
  store <8 x float> %d, ptr addrspace(1) %qd, align 4
  ret void
}

attributes #0 = { nounwind "uniform-work-group-size"="true" "amdgpu-no-agpr" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" }

!opencl.ocl.version = !{!0}
!0 = !{i32 2, i32 0}
