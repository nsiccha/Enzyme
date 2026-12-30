; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s

; The early return bypasses the only end. In reverse the new begin must
; dominate the end on both paths.
declare token @llvm.julia.gc_preserve_begin(...)
declare void @llvm.julia.gc_preserve_end(token)
declare i8* @__enzyme_virtualreverse(...)

define double @early({} addrspace(10)* %root, double %x, i1 %cond) {
entry:
  %token = call token (...) @llvm.julia.gc_preserve_begin({} addrspace(10)* %root)
  br i1 %cond, label %first, label %second
first:
  %a = fmul double %x, %x
  ret double %a
second:
  %b = fadd double %x, %x
  call void @llvm.julia.gc_preserve_end(token %token)
  ret double %b
}

define i8* @test() {
  %r = call i8* (...) @__enzyme_virtualreverse(double ({} addrspace(10)*, double, i1)* @early)
  ret i8* %r
}

; CHECK-LABEL: define internal {{.*}} @diffeearly(
; CHECK: invertentry:
; CHECK: call void @llvm.julia.gc_preserve_end(token %[[T:[^ )]+]])
; CHECK: invertUnifiedReturnBlock:
; CHECK: %[[T]] = call token (...) @llvm.julia.gc_preserve_begin(
