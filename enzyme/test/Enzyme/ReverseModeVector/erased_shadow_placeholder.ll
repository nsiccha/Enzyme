; RUN: if [ %llvmver -ge 16 ]; then env MALLOC_PERTURB_=165 %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; Two directions. The reverse of the read in %rest makes a placeholder for the
; shadow of %data. The copy into %first looks that shadow up for the first
; direction, which replaces and erases the placeholder, since %data is not
; cached. The second direction then read the erased placeholder: with luck its
; memory still held the old contents, else the process ended. MALLOC_PERTURB_
; overwrites freed memory with glibc.

declare void @llvm.memcpy.p0.p13.i64(ptr noalias nocapture writeonly, ptr addrspace(13) noalias nocapture readonly, i64, i1 immarg)

declare ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) nocapture readnone, ptr readnone) #0

define double @program(ptr addrspace(10) %v) {
top:
  %first = alloca [2 x double], align 8
  %array = addrspacecast ptr addrspace(10) %v to ptr addrspace(11)
  %lenp = getelementptr inbounds i8, ptr addrspace(11) %array, i64 16
  %len = load i64, ptr addrspace(11) %lenp, align 8, !enzyme_type !5, !enzyme_inactive !6
  %few = icmp ult i64 %len, 2
  br i1 %few, label %none, label %copy

none:
  ret double 0.000000e+00

copy:
  %datap = load ptr, ptr addrspace(11) %array, align 8, !enzyme_type !1
  %memp = getelementptr inbounds i8, ptr addrspace(11) %array, i64 8
  %mem = load ptr addrspace(10), ptr addrspace(11) %memp, align 8, !enzyme_type !1
  %data = call "enzyme_type"="{[-1]:Pointer, [-1,-1]:Float@double}" ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %mem, ptr %datap)
  call void @llvm.memcpy.p0.p13.i64(ptr align 8 %first, ptr addrspace(13) align 8 %data, i64 16, i1 false), !enzyme_truetype !0
  br label %rest

rest:
  %at = getelementptr inbounds i8, ptr addrspace(13) %data, i64 16
  %y = load double, ptr addrspace(13) %at, align 8, !enzyme_type !4
  %x = load double, ptr %first, align 8
  %r = fmul double %x, %y
  ret double %r
}

declare double @__enzyme_autodiff(...)

define void @grad(ptr addrspace(10) %v, ptr addrspace(10) %d, ptr addrspace(10) %e) {
  %r = call double (...) @__enzyme_autodiff(ptr @program, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr addrspace(10) %v, ptr addrspace(10) %d, ptr addrspace(10) %e)
  ret void
}

attributes #0 = { nofree norecurse nosync nounwind speculatable willreturn memory(argmem: read) "enzyme_nocache" "enzyme_shouldrecompute" }

!0 = !{!"Float@double", i64 0, !"Float@double", i64 8}
!1 = !{!"Unknown", i32 -1, !2}
!2 = !{!"Pointer", i32 -1, !3}
!3 = !{!"Float@double"}
!4 = !{!"Unknown", i32 -1, !3}
!5 = !{!"Unknown", i32 -1, !7}
!6 = !{}
!7 = !{!"Integer"}

; CHECK: define internal void @diffe2program(
; CHECK: %"array'ipc" = addrspacecast ptr addrspace(10) %0 to ptr addrspace(11)
; CHECK: %"array'ipc2" = addrspacecast ptr addrspace(10) %1 to ptr addrspace(11)
; CHECK: invertcopy:
; CHECK-DAG: %[[D0:.+]] = load ptr, ptr addrspace(11) %"array'ipc", align 8
; CHECK-DAG: %[[D1:.+]] = load ptr, ptr addrspace(11) %"array'ipc2", align 8
; CHECK-DAG: %[[P0:.+]] = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %{{.+}}, ptr %[[D0]])
; CHECK-DAG: %[[P1:.+]] = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %{{.+}}, ptr %[[D1]])
; CHECK: getelementptr inbounds double, ptr %"first'ipa", i64
; CHECK: getelementptr inbounds double, ptr addrspace(13) %[[P0]], i64
; CHECK: getelementptr inbounds double, ptr %"first'ipa1", i64
; CHECK: getelementptr inbounds double, ptr addrspace(13) %[[P1]], i64
; CHECK: invertrest:
