; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s

; As in gcpres-loop-early.ll, the final iteration has no end. Here every
; iteration preserves the same root, which is loaded in the preheader.

declare token @llvm.julia.gc_preserve_begin(...)

declare void @llvm.julia.gc_preserve_end(token)

define void @loop({} addrspace(10)* addrspace(10)* %arr, i64 %n) {
entry:
  br label %setup

setup:
  %z = load {} addrspace(10)*, {} addrspace(10)* addrspace(10)* %arr, align 8
  br label %header

header:
  %i = phi i64 [ 0, %setup ], [ %inc, %a ]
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

; CHECK-LABEL: define internal {{.*}} @augmented_loop(
; CHECK: setup:
; CHECK: %[[T:[^ ]+]] = call token (...) @llvm.julia.gc_preserve_begin(
; CHECK: header:
; CHECK-NOT: @llvm.julia.gc_preserve_begin(
; CHECK: b:
; CHECK: call void @llvm.julia.gc_preserve_end(token %[[T]])
; CHECK-LABEL: define internal void @diffeloop(
; CHECK: invertsetup:
; CHECK: call void @llvm.julia.gc_preserve_end(token %[[R:[^ )]+]])
; CHECK: %[[R]] = call token (...) @llvm.julia.gc_preserve_begin(
