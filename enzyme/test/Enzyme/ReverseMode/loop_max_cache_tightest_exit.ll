; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -enzyme-max-cache=1 -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-max-cache=1 -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-max-cache=1 -S | %lli - | FileCheck %s --check-prefix=EXEC
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | %lli - | FileCheck %s --check-prefix=EXEC

; With -enzyme-max-cache, a loop whose exact trip count is unknown sizes its
; caches from an upper bound on that count instead of growing them by realloc.
; The bound is the smallest of the exits' counts, since the loop leaves by the
; first exit it reaches. Taking the largest made the bound as loose as the
; loosest exit, and a count of -1 from an exit that is never taken sized the
; cache from an impossible allocation.
;
; @row_products: each row multiplies m entries of data from row * m on. An
; index past len, or a nonzero status, leaves both loops through an error
; return, which is a real exit (not unreachable), so the inner loop has no
; exact count. Its counted exit bounds it by m; the index check would bound it
; by len - row * m, as large as the whole array.
;
; @scan_until_small: a running product that stops once it drops below 1e-3.
; Its only other exit, iv.next == 0, is never taken: its count is -1, which
; says nothing, so the cache still grows by realloc.

declare double @__enzyme_autodiff(ptr, ...)
declare i32 @printf(ptr, ...)

@enzyme_const = internal global i32 0, align 4
@format = private constant [16 x i8] c"%.6f %.6f %.6f\0A\00"

define double @row_products(double %x, ptr %data, i64 %len, i64 %rows, i64 %m, ptr %status) {
entry:
  br label %row

row:
  %r = phi i64 [ 0, %entry ], [ %r.next, %row.end ]
  %total = phi double [ 0.000000e+00, %entry ], [ %total.next, %row.end ]
  %base = mul nuw nsw i64 %r, %m
  br label %col

col:
  %j = phi i64 [ 0, %row ], [ %j.next, %col.next ]
  %prod = phi double [ %x, %row ], [ %prod.next, %col.next ]
  %idx = add nuw nsw i64 %base, %j
  %in_bounds = icmp ult i64 %idx, %len
  br i1 %in_bounds, label %check, label %error

check:
  %st = load i32, ptr %status, align 4
  %ok = icmp eq i32 %st, 0
  br i1 %ok, label %col.next, label %error

col.next:
  %ptr = getelementptr inbounds double, ptr %data, i64 %idx
  %v = load double, ptr %ptr, align 8
  %prod.next = fmul double %prod, %v
  %j.next = add nuw nsw i64 %j, 1
  %col.done = icmp eq i64 %j.next, %m
  br i1 %col.done, label %row.end, label %col

row.end:
  %total.next = fadd double %total, %prod.next
  %r.next = add nuw nsw i64 %r, 1
  %rows.done = icmp eq i64 %r.next, %rows
  br i1 %rows.done, label %exit, label %row

error:
  ret double 0.000000e+00

exit:
  ret double %total.next
}

define double @scan_until_small(double %x, ptr %data) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %next ]
  %value = phi double [ %x, %entry ], [ %value.next, %next ]
  %scale_ptr = getelementptr inbounds double, ptr %data, i64 %iv
  %scale = load double, ptr %scale_ptr, align 8
  %value.next = fmul double %value, %scale
  %small = fcmp olt double %value.next, 1.000000e-03
  br i1 %small, label %exit, label %next

next:
  %iv.next = add i64 %iv, 1
  %wrapped = icmp eq i64 %iv.next, 0
  br i1 %wrapped, label %exit, label %loop

exit:
  ret double %value.next
}

define i32 @main() {
entry:
  %data = alloca [12 x double], align 8
  %shadow_rows = alloca [12 x double], align 8
  %shadow_scan = alloca [12 x double], align 8
  %status = alloca i32, align 4
  store i32 0, ptr %status, align 4
  br label %fill

fill:
  %index = phi i64 [ 0, %entry ], [ %index.next, %fill ]
  %slot = getelementptr inbounds double, ptr %data, i64 %index
  %index.fp = uitofp i64 %index to double
  %entry.value = fadd double %index.fp, 1.000000e+00
  %entry.scaled = fmul double %entry.value, 2.500000e-01
  store double %entry.scaled, ptr %slot, align 8
  %rows_slot = getelementptr inbounds double, ptr %shadow_rows, i64 %index
  store double 0.000000e+00, ptr %rows_slot, align 8
  %scan_slot = getelementptr inbounds double, ptr %shadow_scan, i64 %index
  store double 0.000000e+00, ptr %scan_slot, align 8
  %index.next = add nuw nsw i64 %index, 1
  %filled = icmp eq i64 %index.next, 12
  br i1 %filled, label %run, label %fill

run:
  ; data = 0.25, 0.5, ..., 3.0 in three rows of four, at x = 2.
  %const = load i32, ptr @enzyme_const, align 4
  %rows_dx = call double (ptr, ...) @__enzyme_autodiff(ptr @row_products, double 2.000000e+00, ptr %data, ptr %shadow_rows, i64 12, i64 3, i64 4, i32 %const, ptr %status)
  %rows_d0 = load double, ptr %shadow_rows, align 8
  %rows_slot5 = getelementptr inbounds double, ptr %shadow_rows, i64 5
  %rows_d5 = load double, ptr %rows_slot5, align 8
  call i32 (ptr, ...) @printf(ptr @format, double %rows_dx, double %rows_d0, double %rows_d5)
  ; At x = 4.1e-3 the product is 1.025e-3 after one step and 5.125e-4 after two.
  %scan_dx = call double (ptr, ...) @__enzyme_autodiff(ptr @scan_until_small, double 4.100000e-03, ptr %data, ptr %shadow_scan)
  %scan_d0 = load double, ptr %shadow_scan, align 8
  %scan_slot1 = getelementptr inbounds double, ptr %shadow_scan, i64 1
  %scan_d1 = load double, ptr %scan_slot1, align 8
  call i32 (ptr, ...) @printf(ptr @format, double %scan_dx, double %scan_d0, double %scan_d1)
  ret i32 0
}

; CHECK-LABEL: define internal { double } @differow_products.stackargs(
; CHECK-NOT: @realloc
; CHECK: call i64 @llvm.umin.i64(
; CHECK-NOT: @realloc
; CHECK: ret { double }

; CHECK-LABEL: define internal { double } @diffescan_until_small(
; CHECK-NOT: @malloc(i64 0)
; CHECK: @realloc(
; CHECK: ret { double }

; Rows: d/dx = 0.09375 + 6.5625 + 46.40625; d/d(data[0]) = 2 * 0.5 * 0.75 * 1;
; d/d(data[5]) = 2 * 1.25 * 1.75 * 2. Scan: d/dx = 0.25 * 0.5,
; d/d(data[0]) = 4.1e-3 * 0.5, d/d(data[1]) = 4.1e-3 * 0.25.
; EXEC: 53.062500 0.750000 8.750000
; EXEC-NEXT: 0.125000 0.002050 0.001025
