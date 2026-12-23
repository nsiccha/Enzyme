; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-caller-owned-tapes=true -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-caller-owned-tapes=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefix=OWN

; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-caller-owned-tapes=true -passes="enzyme,verify" -S | %lli -

; caller calls rows once, outside any loop, and rows calls a leaf with a cache
; of its own once per row. The leaf can borrow from the arena only if rows was
; given one, so the call made once has to offer it. Otherwise every row costs
; a malloc and a free.
; CHECK-LABEL: define internal {{.*}}@diffecaller(
; CHECK: call {{.*}}@augmented_rows({{.*}}, ptr %caller.tape)
; CHECK: call void @__enzyme_caller_tape_release(ptr %caller.tape)
; CHECK-LABEL: define internal {{.*}}@augmented_sumsq_clear(
; CHECK-NOT: call {{.*}}@malloc(
; CHECK: call {{.*}}@__enzyme_caller_tape_reserve(
; CHECK-NOT: call {{.*}}@malloc(
; CHECK: }
; CHECK-LABEL: define internal {{.*}}@augmented_rows(
; CHECK-SAME: {{.*}}, ptr %[[ARENA:[0-9a-zA-Z.]+]])
; CHECK: call {{.*}}@augmented_sumsq_clear({{.*}}, ptr %[[ARENA]])
; The reverse of rows makes no augmented call, so it has no arena of its own.
; CHECK-LABEL: define internal {{.*}}@differows(
; CHECK-NOT: caller{{.}}tape
; CHECK-NOT: call void @__enzyme_caller_tape_release(
; CHECK: ret void
; CHECK-LABEL: define internal {{.*}}@diffesumsq_clear(
; CHECK-NOT: call void @free(
; CHECK: }

; A callee that borrows nothing takes no arena, and its caller keeps none.
; CHECK-LABEL: define internal {{.*}}@diffeuncached_caller(
; CHECK-NOT: caller.tape
; CHECK: }

; OWN-LABEL: define internal {{.*}}@augmented_sumsq_clear(
; OWN: call {{.*}}@malloc(
; OWN-LABEL: define internal {{.*}}@diffesumsq_clear(
; OWN: call void @free(

target triple = "x86_64-unknown-linux-gnu"

define double @sumsq_clear(ptr %x, i64 %n) noinline nounwind {
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %empty.exit, label %loop
empty.exit:
  ret double 0.0
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %sum = phi double [ 0.0, %entry ], [ %acc, %loop ]
  %xp = getelementptr double, ptr %x, i64 %i
  %v = load double, ptr %xp
  %sq = fmul double %v, %v
  %acc = fadd double %sq, %sum
  store double 0.0, ptr %xp
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %exit
exit:
  ret double %acc
}

define void @rows(ptr %out, ptr %x, i64 %n, i64 %calls) noinline nounwind {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %offset = mul i64 %i, %n
  %slice = getelementptr double, ptr %x, i64 %offset
  %v = call double @sumsq_clear(ptr %slice, i64 %n)
  %op = getelementptr double, ptr %out, i64 %i
  store double %v, ptr %op
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %calls
  br i1 %more, label %loop, label %exit
exit:
  ret void
}

define double @caller(ptr %out, ptr %x) {
  call void @rows(ptr %out, ptr %x, i64 2, i64 2)
  %a = load double, ptr %out
  %bp = getelementptr double, ptr %out, i64 1
  %b = load double, ptr %bp
  %ab = fmul double %a, %b
  ret double %ab
}

define double @uncached(ptr %x) noinline nounwind {
  %v = load double, ptr %x
  %sq = fmul double %v, %v
  store double 0.0, ptr %x
  ret double %sq
}

define double @uncached_caller(ptr %x) {
  %v = call double @uncached(ptr %x)
  %vv = fmul double %v, %v
  ret double %vv
}

declare void @__enzyme_autodiff(...)
define void @gradient(ptr %out, ptr %dout, ptr %x, ptr %dx) {
  call void (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}
define void @uncached_gradient(ptr %x, ptr %dx) {
  call void (...) @__enzyme_autodiff(ptr @uncached_caller, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; out = [1 + 4, 9 + 16] and the result is their product, so dx = 2 x times the
; other row's sum.
define i32 @main() {
  %x = alloca [4 x double], align 16
  %dx = alloca [4 x double], align 16
  %out = alloca [2 x double], align 16
  %dout = alloca [2 x double], align 16
  store [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0], ptr %x
  store [4 x double] zeroinitializer, ptr %dx
  store [2 x double] zeroinitializer, ptr %out
  store [2 x double] zeroinitializer, ptr %dout
  call void @gradient(ptr %out, ptr %dout, ptr %x, ptr %dx)
  %a = load <4 x double>, ptr %dx
  %eq = fcmp oeq <4 x double> %a, <double 50.0, double 100.0, double 30.0, double 40.0>
  %bits = bitcast <4 x i1> %eq to i4
  %ok = icmp eq i4 %bits, -1
  store double 3.0, ptr %x
  store double 0.0, ptr %dx
  call void @uncached_gradient(ptr %x, ptr %dx)
  %b = load double, ptr %dx
  %ok2 = fcmp oeq double %b, 108.0
  %allok = and i1 %ok, %ok2
  %exit = select i1 %allok, i32 0, i32 1
  ret i32 %exit
}
