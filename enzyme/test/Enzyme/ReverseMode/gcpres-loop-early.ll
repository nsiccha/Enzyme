; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -enzyme-runtime-error -passes="enzyme,verify" -S | FileCheck %s

; The last iteration can return without passing the only end. The root
; changes on every iteration, so a region around the entire loop cannot
; keep it alive. Report the unsupported path without producing invalid IR.

declare token @llvm.julia.gc_preserve_begin(...)

declare void @llvm.julia.gc_preserve_end(token)

define void @loop({} addrspace(10)* addrspace(10)* %arr, i64 %n) {
entry:
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %a ]
  %p = getelementptr inbounds {} addrspace(10)*, {} addrspace(10)* addrspace(10)* %arr, i64 %i
  %z = load {} addrspace(10)*, {} addrspace(10)* addrspace(10)* %p, align 8
  %tok = call token (...) @llvm.julia.gc_preserve_begin({} addrspace(10)* %z)
  %z_flt = bitcast {} addrspace(10)* %z to double addrspace(10)*
  %v = load double, double addrspace(10)* %z_flt, align 8
  %m = fmul double %v, %v
  store double %m, double addrspace(10)* %z_flt, align 8
  %inc = add i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %b, label %a

a:
  call void @llvm.julia.gc_preserve_end(token %tok)
  br label %header

b:
  br label %exit

exit:
  ret void
}

; Function Attrs: nounwind
declare i8* @__enzyme_virtualreverse(...)

define i8* @test() {
entry:
  %0 = call i8* (...) @__enzyme_virtualreverse(void ({} addrspace(10)* addrspace(10)*, i64)* @loop)
  ret i8* %0
}

; CHECK: cannot reverse gc preserve region without a single matching end
; CHECK-LABEL: define internal void @diffeloop(
; CHECK: header:
; CHECK: call void @exit(i32 1)
; CHECK: invertentry:
; CHECK-NOT: @llvm.julia.gc_preserve_end(
; CHECK: call void @exit(i32 1)
