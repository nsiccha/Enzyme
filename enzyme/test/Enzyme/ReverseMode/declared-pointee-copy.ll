; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; The copy constructor of a std::vector<double>, when it is not inlined, only
; moves bytes: it loads the begin and end pointers, allocates, and calls
; memcpy or memmove with a length known at run time. Here the caller reads
; the copy's elements in a loop, at an index type analysis does not follow
; back to the first element, so no access types the buffer the copy moves and
; the reverse pass stopped with "Cannot deduce type of copy". The TBAA of the
; begin pointer (clang 20 and later: "p1 double") declares what it points to,
; and the copy is differentiated as one of doubles.
; @copyvec copies into the allocation; @movevec, as libstdc++ does, copies
; into a pointer that is null for an empty vector.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [60 x i8] c"value %.1f %.1f gradient %.1f %.1f %.1f and %.1f %.1f %.1f\0A\00", align 1

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)
declare double @__enzyme_autodiff(ptr, ...)
declare i32 @printf(ptr, ...)

define void @copyvec(ptr %out, ptr %in) noinline {
entry:
  %endslot = getelementptr inbounds i8, ptr %in, i64 8
  %end = load ptr, ptr %endslot, align 8, !tbaa !5
  %begin = load ptr, ptr %in, align 8, !tbaa !1
  %endint = ptrtoint ptr %end to i64
  %beginint = ptrtoint ptr %begin to i64
  %bytes = sub i64 %endint, %beginint
  %fresh = call noalias ptr @malloc(i64 %bytes)
  store ptr %fresh, ptr %out, align 8, !tbaa !1
  %freshend = getelementptr inbounds i8, ptr %fresh, i64 %bytes
  %outendslot = getelementptr inbounds i8, ptr %out, i64 8
  store ptr %freshend, ptr %outendslot, align 8, !tbaa !5
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %fresh, ptr align 8 %begin, i64 %bytes, i1 false)
  ret void
}

define void @movevec(ptr %out, ptr %in) noinline {
entry:
  %endslot = getelementptr inbounds i8, ptr %in, i64 8
  %end = load ptr, ptr %endslot, align 8, !tbaa !5
  %begin = load ptr, ptr %in, align 8, !tbaa !1
  %endint = ptrtoint ptr %end to i64
  %beginint = ptrtoint ptr %begin to i64
  %bytes = sub i64 %endint, %beginint
  %empty = icmp eq i64 %bytes, 0
  br i1 %empty, label %join, label %alloc

alloc:
  %fresh = call noalias ptr @malloc(i64 %bytes)
  br label %join

join:
  %start = phi ptr [ null, %entry ], [ %fresh, %alloc ]
  store ptr %start, ptr %out, align 8, !tbaa !1
  %startend = getelementptr inbounds i8, ptr %start, i64 %bytes
  %outendslot = getelementptr inbounds i8, ptr %out, i64 8
  store ptr %startend, ptr %outendslot, align 8, !tbaa !5
  call void @llvm.memmove.p0.p0.i64(ptr align 8 %start, ptr align 8 %begin, i64 %bytes, i1 false)
  ret void
}

; The sum of the squares of a copy of x[0], ..., x[n - 1].
define double @sumsq(ptr %x, i64 %n) {
entry:
  %v = alloca { ptr, ptr }, align 8
  %w = alloca { ptr, ptr }, align 8
  store ptr %x, ptr %v, align 8, !tbaa !1
  %xend = getelementptr inbounds double, ptr %x, i64 %n
  %vendslot = getelementptr inbounds i8, ptr %v, i64 8
  store ptr %xend, ptr %vendslot, align 8, !tbaa !5
  call void @copyvec(ptr %w, ptr %v)
  %b = load ptr, ptr %w, align 8, !tbaa !1
  br label %loop

loop:
  %i = phi i64 [ %n, %entry ], [ %inext, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %accnext, %loop ]
  %inext = add nsw i64 %i, -1
  %p = getelementptr inbounds double, ptr %b, i64 %inext
  %e = load double, ptr %p, align 8
  %sq = fmul double %e, %e
  %accnext = fadd double %acc, %sq
  %more = icmp sgt i64 %inext, 0
  br i1 %more, label %loop, label %done

done:
  call void @free(ptr %b)
  ret double %accnext
}

; The sum of the cubes of a copy of x[0], ..., x[n - 1].
define double @sumcube(ptr %x, i64 %n) {
entry:
  %v = alloca { ptr, ptr }, align 8
  %w = alloca { ptr, ptr }, align 8
  store ptr %x, ptr %v, align 8, !tbaa !1
  %xend = getelementptr inbounds double, ptr %x, i64 %n
  %vendslot = getelementptr inbounds i8, ptr %v, i64 8
  store ptr %xend, ptr %vendslot, align 8, !tbaa !5
  call void @movevec(ptr %w, ptr %v)
  %b = load ptr, ptr %w, align 8, !tbaa !1
  br label %loop

loop:
  %i = phi i64 [ %n, %entry ], [ %inext, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %accnext, %loop ]
  %inext = add nsw i64 %i, -1
  %p = getelementptr inbounds double, ptr %b, i64 %inext
  %e = load double, ptr %p, align 8
  %sq = fmul double %e, %e
  %cube = fmul double %sq, %e
  %accnext = fadd double %acc, %cube
  %more = icmp sgt i64 %inext, 0
  br i1 %more, label %loop, label %done

done:
  call void @free(ptr %b)
  ret double %accnext
}

define i32 @main() {
entry:
  %x = alloca [3 x double], align 8
  %dsq = alloca [3 x double], align 8
  %dcube = alloca [3 x double], align 8
  %x1 = getelementptr inbounds double, ptr %x, i64 1
  %x2 = getelementptr inbounds double, ptr %x, i64 2
  store double 1.000000e+00, ptr %x, align 8
  store double 2.000000e+00, ptr %x1, align 8
  store double 3.000000e+00, ptr %x2, align 8
  store [3 x double] zeroinitializer, ptr %dsq, align 8
  store [3 x double] zeroinitializer, ptr %dcube, align 8
  %vsq = call double @sumsq(ptr %x, i64 3)
  %vcube = call double @sumcube(ptr %x, i64 3)
  %usq = call double (ptr, ...) @__enzyme_autodiff(ptr @sumsq, ptr %x, ptr %dsq, metadata !"enzyme_const", i64 3)
  %ucube = call double (ptr, ...) @__enzyme_autodiff(ptr @sumcube, ptr %x, ptr %dcube, metadata !"enzyme_const", i64 3)
  %dsq1slot = getelementptr inbounds double, ptr %dsq, i64 1
  %dsq2slot = getelementptr inbounds double, ptr %dsq, i64 2
  %dcube1slot = getelementptr inbounds double, ptr %dcube, i64 1
  %dcube2slot = getelementptr inbounds double, ptr %dcube, i64 2
  %dsq0 = load double, ptr %dsq, align 8
  %dsq1 = load double, ptr %dsq1slot, align 8
  %dsq2 = load double, ptr %dsq2slot, align 8
  %dcube0 = load double, ptr %dcube, align 8
  %dcube1 = load double, ptr %dcube1slot, align 8
  %dcube2 = load double, ptr %dcube2slot, align 8
  %printed = call i32 (ptr, ...) @printf(ptr @.str, double %vsq, double %vcube, double %dsq0, double %dsq1, double %dsq2, double %dcube0, double %dcube1, double %dcube2)
  ret i32 0
}

; CHECK: value 14.0 36.0 gradient 2.0 4.0 6.0 and 3.0 12.0 27.0

!0 = !{!"Simple C++ TBAA"}
!1 = !{!2, !3, i64 0}
!2 = !{!"_ZTSNSt12_Vector_baseIdSaIdEE17_Vector_impl_dataE", !3, i64 0, !3, i64 8, !3, i64 16}
!3 = !{!"p1 double", !4, i64 0}
!4 = !{!"any pointer", !6, i64 0}
!5 = !{!2, !3, i64 8}
!6 = !{!"omnipotent char", !0, i64 0}
