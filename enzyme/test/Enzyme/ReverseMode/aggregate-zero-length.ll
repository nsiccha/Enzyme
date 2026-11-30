; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; A container factory returns { data, length }, and a density passes it a
; literal 0 length for an empty array. Type analysis types an integer 0
; Anything, since it may be a null pointer or the bits of 0.0, and Anything
; absorbs every later fact, so the length came back Anything. Taken out of
; the active { data, length }, it could then be a pointer for all activity
; analysis knew, and its reads through a hoisted data - 1 (a GEP without
; inbounds) made the reverse pass refuse the active integer subtraction:
; "cannot handle unknown binary operator: %idx = sub i64 %len, %i".
; @density0 meets it through a return, @densityarg through an argument;
; @density3 reads the array with a length of 3.
;
; As C:
;
;   typedef struct { double *data; long size; } arr;
;   arr filled(long n);  /* {NULL, 0} for n < 1, else n zeros */
;   double model(const double *q, long m) {
;     arr a = filled(m);
;     for (long i = 1; i <= m; i++) a.data[i - 1] = q[0] * i;
;     double s = q[0] * q[0];
;     for (long i = 0; i < m; i++) s += q[0] * a.data[(a.size - i) - 1];
;     free(a.data);
;     return s;
;   }
;   double density0(const double *q) { return model(q, 0); }
;   double density3(const double *q, long m) { return model(q, m); }

; CHECK: d0 3.000000 d3 21.000000 darg 3.000000

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [21 x i8] c"d0 %f d3 %f darg %f\0A\00"

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare double @__enzyme_autodiff(ptr, ...)

define { ptr, i64 } @filled(i64 %n) noinline {
entry:
  %empty = icmp slt i64 %n, 1
  br i1 %empty, label %done, label %alloc

alloc:
  %bytes = shl nuw i64 %n, 3
  %p = call noalias ptr @malloc(i64 %bytes)
  br label %fill

fill:
  %i = phi i64 [ 0, %alloc ], [ %inext, %fill ]
  %slot = getelementptr inbounds double, ptr %p, i64 %i
  store double 0.000000e+00, ptr %slot
  %inext = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %inext, %n
  br i1 %more, label %fill, label %done

done:
  %data = phi ptr [ null, %entry ], [ %p, %fill ]
  %size = phi i64 [ 0, %entry ], [ %n, %fill ]
  %r0 = insertvalue { ptr, i64 } poison, ptr %data, 0
  %r1 = insertvalue { ptr, i64 } %r0, i64 %size, 1
  ret { ptr, i64 } %r1
}

define double @model(ptr %q, i64 %m) noinline {
entry:
  %a = call { ptr, i64 } @filled(i64 %m)
  %data = extractvalue { ptr, i64 } %a, 0
  %len = extractvalue { ptr, i64 } %a, 1
  %q0 = load double, ptr %q
  %none = icmp slt i64 %m, 1
  br i1 %none, label %read, label %write

write:
  %w = phi i64 [ 1, %entry ], [ %wnext, %write ]
  %wf = sitofp i64 %w to double
  %wv = fmul double %q0, %wf
  %wm1 = add nsw i64 %w, -1
  %wslot = getelementptr inbounds double, ptr %data, i64 %wm1
  store double %wv, ptr %wslot
  %wnext = add nuw nsw i64 %w, 1
  %wmore = icmp sle i64 %wnext, %m
  br i1 %wmore, label %write, label %read

read:
  %sq = fmul double %q0, %q0
  %base = getelementptr i8, ptr %data, i64 -8
  br i1 %none, label %done, label %loop

loop:
  %i = phi i64 [ 0, %read ], [ %inext, %loop ]
  %s = phi double [ %sq, %read ], [ %s2, %loop ]
  %idx = sub i64 %len, %i
  %e = getelementptr double, ptr %base, i64 %idx
  %x = load double, ptr %e
  %t = fmul double %q0, %x
  %s2 = fadd double %s, %t
  %inext = add nuw nsw i64 %i, 1
  %more = icmp slt i64 %inext, %m
  br i1 %more, label %loop, label %done

done:
  %r = phi double [ %sq, %read ], [ %s2, %loop ]
  call void @free(ptr %data)
  ret double %r
}

define double @density0(ptr %q) {
entry:
  %r = call double @model(ptr %q, i64 0)
  ret double %r
}

define double @density3(ptr %q, i64 %m) {
entry:
  %r = call double @model(ptr %q, i64 %m)
  ret double %r
}

; The same reads, from an aggregate argument whose length field is a literal 0.
define double @readback({ ptr, i64 } %a) noinline {
entry:
  %data = extractvalue { ptr, i64 } %a, 0
  %len = extractvalue { ptr, i64 } %a, 1
  %q0 = load double, ptr %data
  %sq = fmul double %q0, %q0
  %base = getelementptr i8, ptr %data, i64 -8
  %empty = icmp slt i64 %len, 1
  br i1 %empty, label %done, label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %s = phi double [ %sq, %entry ], [ %s2, %loop ]
  %idx = sub i64 %len, %i
  %e = getelementptr double, ptr %base, i64 %idx
  %x = load double, ptr %e
  %t = fmul double %q0, %x
  %s2 = fadd double %s, %t
  %inext = add nuw nsw i64 %i, 1
  %more = icmp slt i64 %inext, %len
  br i1 %more, label %loop, label %done

done:
  %r = phi double [ %sq, %entry ], [ %s2, %loop ]
  ret double %r
}

define double @densityarg(ptr %q) {
entry:
  %a0 = insertvalue { ptr, i64 } poison, ptr %q, 0
  %a1 = insertvalue { ptr, i64 } %a0, i64 0, 1
  %r = call double @readback({ ptr, i64 } %a1)
  ret double %r
}

define i32 @main() {
entry:
  %q = alloca double
  %dq = alloca double
  store double 1.500000e+00, ptr %q
  store double 0.000000e+00, ptr %dq
  %u0 = call double (ptr, ...) @__enzyme_autodiff(ptr @density0, ptr %q, ptr %dq)
  %d0 = load double, ptr %dq
  store double 0.000000e+00, ptr %dq
  %u3 = call double (ptr, ...) @__enzyme_autodiff(ptr @density3, ptr %q, ptr %dq, metadata !"enzyme_const", i64 3)
  %d3 = load double, ptr %dq
  store double 0.000000e+00, ptr %dq
  %ua = call double (ptr, ...) @__enzyme_autodiff(ptr @densityarg, ptr %q, ptr %dq)
  %da = load double, ptr %dq
  %p = call i32 (ptr, ...) @printf(ptr @.str, double %d0, double %d3, double %da)
  ret i32 0
}
