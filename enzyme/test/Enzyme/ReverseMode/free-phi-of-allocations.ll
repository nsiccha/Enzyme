; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; Jump threading put one malloc on two paths, and the function frees the phi
; of the two copies. The reverse pass reads the copy made when n > 0, so the
; free of the phi must not stay in the forward pass: it would free that copy
; before the reverse pass reads it, and the reverse pass would free it again.
; Each copy is freed once, after the reverse pass. A free that merges one
; allocation with an argument (@h) has one allocation deciding about it and
; stays in the forward pass when the reverse pass does not read it.

declare noalias ptr @malloc(i64)
declare void @free(ptr nocapture)
declare double @llvm.fmuladd.f64(double, double, double)
declare void @__enzyme_autodiff(ptr, ...)
declare i32 @printf(ptr nocapture readonly, ...)

@.fmt = private unnamed_addr constant [10 x i8] c"%s %g %g\0A\00"
@.f = private unnamed_addr constant [3 x i8] c"df\00"
@.g = private unnamed_addr constant [3 x i8] c"dg\00"
@.h = private unnamed_addr constant [3 x i8] c"dh\00"

; f(x, n) = sum_l 2 x[n-1-l] x[l], through an integer index array k.
define double @f(ptr nocapture readonly %x, i64 %n) {
entry:
  %bytes = shl i64 %n, 3
  %v = call noalias ptr @malloc(i64 %bytes)
  %nonempty = icmp sgt i64 %n, 0
  br i1 %nonempty, label %fillv, label %empty

fillv:
  %i = phi i64 [ %i.next, %fillv ], [ 0, %entry ]
  %xi.p = getelementptr inbounds double, ptr %x, i64 %i
  %xi = load double, ptr %xi.p, align 8
  %twice = fmul double %xi, 2.000000e+00
  %vi.p = getelementptr inbounds double, ptr %v, i64 %i
  store double %twice, ptr %vi.p, align 8
  %i.next = add nuw nsw i64 %i, 1
  %fillv.done = icmp eq i64 %i.next, %n
  br i1 %fillv.done, label %allock, label %fillv

allock:
  %k = call noalias ptr @malloc(i64 %bytes)
  br label %fillk

empty:
  %k.empty = call noalias ptr @malloc(i64 %bytes)
  br label %exit

fillk:
  %j = phi i64 [ %j.next, %fillk ], [ 0, %allock ]
  %notj = xor i64 %j, -1
  %rev = add nsw i64 %n, %notj
  %kj.p = getelementptr inbounds i64, ptr %k, i64 %j
  store i64 %rev, ptr %kj.p, align 8
  %j.next = add nuw nsw i64 %j, 1
  %fillk.done = icmp eq i64 %j.next, %n
  br i1 %fillk.done, label %sum, label %fillk

sum:
  %l = phi i64 [ %l.next, %sum ], [ 0, %fillk ]
  %acc = phi double [ %acc.next, %sum ], [ 0.000000e+00, %fillk ]
  %kl.p = getelementptr inbounds i64, ptr %k, i64 %l
  %kl = load i64, ptr %kl.p, align 8
  %vk.p = getelementptr inbounds double, ptr %v, i64 %kl
  %vk = load double, ptr %vk.p, align 8
  %xl.p = getelementptr inbounds double, ptr %x, i64 %l
  %xl = load double, ptr %xl.p, align 8
  %acc.next = call double @llvm.fmuladd.f64(double %vk, double %xl, double %acc)
  %l.next = add nuw nsw i64 %l, 1
  %sum.done = icmp eq i64 %l.next, %n
  br i1 %sum.done, label %exit, label %sum

exit:
  %k.merged = phi ptr [ %k.empty, %empty ], [ %k, %sum ]
  %res = phi double [ 0.000000e+00, %empty ], [ %acc.next, %sum ]
  call void @free(ptr %v)
  call void @free(ptr %k.merged)
  ret double %res
}

; g(x, n) = sum_l x[l]^3, through an active copy w of the squares.
define double @g(ptr nocapture readonly %x, i64 %n) {
entry:
  %bytes = shl i64 %n, 3
  %nonempty = icmp sgt i64 %n, 0
  br i1 %nonempty, label %allocw, label %empty

allocw:
  %w = call noalias ptr @malloc(i64 %bytes)
  br label %fillw

empty:
  %w.empty = call noalias ptr @malloc(i64 %bytes)
  br label %exit

fillw:
  %j = phi i64 [ %j.next, %fillw ], [ 0, %allocw ]
  %xj.p = getelementptr inbounds double, ptr %x, i64 %j
  %xj = load double, ptr %xj.p, align 8
  %sq = fmul double %xj, %xj
  %wj.p = getelementptr inbounds double, ptr %w, i64 %j
  store double %sq, ptr %wj.p, align 8
  %j.next = add nuw nsw i64 %j, 1
  %fillw.done = icmp eq i64 %j.next, %n
  br i1 %fillw.done, label %sum, label %fillw

sum:
  %l = phi i64 [ %l.next, %sum ], [ 0, %fillw ]
  %acc = phi double [ %acc.next, %sum ], [ 0.000000e+00, %fillw ]
  %wl.p = getelementptr inbounds double, ptr %w, i64 %l
  %wl = load double, ptr %wl.p, align 8
  %xl.p = getelementptr inbounds double, ptr %x, i64 %l
  %xl = load double, ptr %xl.p, align 8
  %prod = fmul double %wl, %xl
  %acc.next = fadd double %acc, %prod
  %l.next = add nuw nsw i64 %l, 1
  %sum.done = icmp eq i64 %l.next, %n
  br i1 %sum.done, label %exit, label %sum

exit:
  %w.merged = phi ptr [ %w.empty, %empty ], [ %w, %sum ]
  %res = phi double [ 0.000000e+00, %empty ], [ %acc.next, %sum ]
  call void @free(ptr %w.merged)
  ret double %res
}

; h(x, buf, n) = sum_l x[l]^2, through a copy w of the squares that the reverse
; pass does not read. When n <= 0 it frees the caller's buffer instead.
define double @h(ptr nocapture readonly %x, ptr %buf, i64 %n) {
entry:
  %bytes = shl i64 %n, 3
  %nonempty = icmp sgt i64 %n, 0
  br i1 %nonempty, label %allocw, label %exit

allocw:
  %w = call noalias ptr @malloc(i64 %bytes)
  br label %fillw

fillw:
  %j = phi i64 [ %j.next, %fillw ], [ 0, %allocw ]
  %xj.p = getelementptr inbounds double, ptr %x, i64 %j
  %xj = load double, ptr %xj.p, align 8
  %sq = fmul double %xj, %xj
  %wj.p = getelementptr inbounds double, ptr %w, i64 %j
  store double %sq, ptr %wj.p, align 8
  %j.next = add nuw nsw i64 %j, 1
  %fillw.done = icmp eq i64 %j.next, %n
  br i1 %fillw.done, label %sum, label %fillw

sum:
  %l = phi i64 [ %l.next, %sum ], [ 0, %fillw ]
  %acc = phi double [ %acc.next, %sum ], [ 0.000000e+00, %fillw ]
  %wl.p = getelementptr inbounds double, ptr %w, i64 %l
  %wl = load double, ptr %wl.p, align 8
  %acc.next = fadd double %acc, %wl
  %l.next = add nuw nsw i64 %l, 1
  %sum.done = icmp eq i64 %l.next, %n
  br i1 %sum.done, label %exit, label %sum

exit:
  %w.merged = phi ptr [ %buf, %entry ], [ %w, %sum ]
  %res = phi double [ 0.000000e+00, %entry ], [ %acc.next, %sum ]
  call void @free(ptr %w.merged)
  ret double %res
}

define void @print(ptr %name, ptr %d) {
entry:
  %v0 = load double, ptr %d, align 8
  %p1 = getelementptr inbounds double, ptr %d, i64 1
  %v1 = load double, ptr %p1, align 8
  %p2 = getelementptr inbounds double, ptr %d, i64 2
  %v2 = load double, ptr %p2, align 8
  %p3 = getelementptr inbounds double, ptr %d, i64 3
  %v3 = load double, ptr %p3, align 8
  %c0 = call i32 (ptr, ...) @printf(ptr @.fmt, ptr %name, double %v0, double %v1)
  %c1 = call i32 (ptr, ...) @printf(ptr @.fmt, ptr %name, double %v2, double %v3)
  ret void
}

define i32 @main() {
entry:
  %x = alloca [4 x double], align 8
  %dx = alloca [4 x double], align 8
  %dy = alloca [4 x double], align 8
  %dz = alloca [4 x double], align 8
  store [4 x double] [double 5.000000e-01, double 1.500000e+00, double -2.000000e+00, double 3.000000e+00], ptr %x, align 8
  store [4 x double] zeroinitializer, ptr %dx, align 8
  store [4 x double] zeroinitializer, ptr %dy, align 8
  store [4 x double] zeroinitializer, ptr %dz, align 8
  call void (ptr, ...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 4)
  call void @print(ptr @.f, ptr %dx)
  call void (ptr, ...) @__enzyme_autodiff(ptr @g, metadata !"enzyme_dup", ptr %x, ptr %dy, metadata !"enzyme_const", i64 4)
  call void @print(ptr @.g, ptr %dy)
  %buf = call ptr @malloc(i64 8)
  %dbuf = call ptr @malloc(i64 8)
  call void (ptr, ...) @__enzyme_autodiff(ptr @h, metadata !"enzyme_dup", ptr %x, ptr %dz, metadata !"enzyme_dup", ptr %buf, ptr %dbuf, metadata !"enzyme_const", i64 4)
  call void @print(ptr @.h, ptr %dz)
  ret i32 0
}

; df/dx[j] = 4 x[3 - j]; dg/dx[j] = 3 x[j]^2; dh/dx[j] = 2 x[j].
; EVAL: df 12 -8
; EVAL-NEXT: df 6 2
; EVAL-NEXT: dg 0.75 6.75
; EVAL-NEXT: dg 12 27
; EVAL-NEXT: dh 1 3
; EVAL-NEXT: dh -4 6

; CHECK-LABEL: define internal void @diffef(
; CHECK-NOT: @free(
; CHECK: %k = call noalias ptr @malloc(i64 %bytes){{.*}}, !enzyme_cache_alloc ![[K:[0-9]+]]
; CHECK-NOT: @free(
; CHECK: %k.empty = call noalias ptr @malloc(i64 %bytes){{.*}}, !enzyme_cache_alloc ![[KE:[0-9]+]]
; CHECK-NOT: @free(
; CHECK: invertentry:
; CHECK-NEXT: call void @free(ptr {{.*}}%"v'mi"), !enzyme_cache_free
; CHECK-NEXT: call void @free(ptr {{.*}}%v), !enzyme_cache_free
; CHECK-NEXT: ret void
; CHECK-NOT: @free(
; CHECK: invertallock:
; CHECK-NEXT: call void @free(ptr {{.*}}%k_cache.0), !enzyme_cache_free ![[K]]
; CHECK-NOT: @free(
; CHECK: invertempty:
; CHECK-NEXT: call void @free(ptr {{.*}}%k.empty_cache.0), !enzyme_cache_free ![[KE]]
; CHECK-NOT: @free(
; CHECK: }

; CHECK-LABEL: define internal void @diffeg(
; CHECK-NOT: @free(
; CHECK: %w = call noalias ptr @malloc(i64 %bytes){{.*}}, !enzyme_cache_alloc ![[W:[0-9]+]]
; CHECK-NOT: @free(
; CHECK: %w.empty = call noalias ptr @malloc(i64 %bytes){{.*}}, !enzyme_cache_alloc ![[WE:[0-9]+]]
; CHECK-NOT: @free(
; CHECK: invertallocw:
; CHECK-NEXT: call void @free(ptr {{.*}}%"w'mi_cache.0"), !enzyme_cache_free
; CHECK-NEXT: call void @free(ptr {{.*}}%w_cache.0), !enzyme_cache_free ![[W]]
; CHECK-NOT: @free(
; CHECK: invertempty:
; CHECK-NEXT: call void @free(ptr {{.*}}%w.empty_cache.0), !enzyme_cache_free ![[WE]]
; CHECK-NOT: @free(
; CHECK: }

; CHECK-LABEL: define internal void @diffeh(
; CHECK-NOT: @free(
; CHECK: %w = call noalias ptr @malloc(i64 %bytes){{( #[0-9]+)?}}{{$}}
; CHECK-NOT: @free(
; CHECK: exit:
; CHECK: %w.merged = phi ptr [ %buf, %entry ], [ %w, %sum ]
; CHECK-NEXT: call void @free(ptr %w.merged)
; CHECK-NOT: @free(
; CHECK: invertallocw:
; CHECK-NEXT: call void @free(ptr {{.*}}%"w'mi_cache.0"), !enzyme_cache_free
; CHECK-NOT: @free(
; CHECK: }
