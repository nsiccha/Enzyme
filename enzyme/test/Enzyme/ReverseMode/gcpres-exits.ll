; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s

; The root is unavailable on the bypass. The two protected arms continue
; to different blocks, each also reachable on the bypass. Each arm uses
; a value computed before its end again after that end.
declare token @llvm.julia.gc_preserve_begin(...)
declare void @llvm.julia.gc_preserve_end(token)
declare i8* @__enzyme_virtualreverse(...)

define double @exits({} addrspace(10)** %ptr, double %x, i1 %enter, i1 %arm) {
entry:
  br i1 %enter, label %begin, label %bypass
begin:
  %root = load {} addrspace(10)*, {} addrspace(10)** %ptr
  %tok = call token (...) @llvm.julia.gc_preserve_begin({} addrspace(10)* %root)
  br i1 %arm, label %a, label %b
a:
  %a.val = fmul double %x, %x
  call void @llvm.julia.gc_preserve_end(token %tok)
  %a.more = fadd double %a.val, %x
  br label %first
b:
  %b.val = fadd double %x, %x
  call void @llvm.julia.gc_preserve_end(token %tok)
  %b.more = fmul double %b.val, %x
  br label %second
bypass:
  br i1 %arm, label %first, label %second
first:
  %p = phi double [ %a.more, %a ], [ %x, %bypass ]
  ret double %p
second:
  %q = phi double [ %b.more, %b ], [ 0.0, %bypass ]
  ret double %q
}

define i8* @test() {
  %r = call i8* (...) @__enzyme_virtualreverse(double ({} addrspace(10)**, double, i1, i1)* @exits)
  ret i8* %r
}

; CHECK-LABEL: define internal {{.*}} @augmented_exits(
; CHECK: %[[T:[^ ]+]] = call token (...) @llvm.julia.gc_preserve_begin(
; CHECK: gcpreserve
; CHECK: call void @llvm.julia.gc_preserve_end(token %[[T]])
; CHECK-LABEL: define internal {{.*}} @diffeexits(
; CHECK: invertbegin:
; CHECK: call void @llvm.julia.gc_preserve_end(token %[[R:[^ )]+]])
; CHECK: %[[R]] = call token (...) @llvm.julia.gc_preserve_begin(
