; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S | %lli -

; The addresses below are only ever used as integers: they are stored with
; integer TBAA, checked for overflow and overlap, and compared against bounds
; loaded with integer TBAA. main returns zero if all results are correct.

declare double @__enzyme_autodiff(ptr, ...)

; struct record { double value; double *data; };
; struct span { uintptr_t start; size_t bytes; };
;
; bool publish(double theta, record *output) {
;   span ranges[2] = {{(uintptr_t)output, sizeof(record)},
;                     {(uintptr_t)output->data, sizeof(double)}};
;   if (ranges[0].bytes > UINTPTR_MAX - ranges[0].start) return false;
;   if (ranges[1].bytes > UINTPTR_MAX - ranges[1].start) return false;
;   if (ranges[0].start < ranges[1].start + ranges[1].bytes &&
;       ranges[1].start < ranges[0].start + ranges[0].bytes)
;     return false;
;   output->value = theta * theta;
;   output->data[0] = theta;
;   return true;
; }
define i1 @publish(double %theta, ptr %output) noinline {
entry:
  %ranges = alloca [4 x i64], align 8
  %record.start = ptrtoint ptr %output to i64
  store i64 %record.start, ptr %ranges, align 8, !tbaa !0
  %record.bytes.slot = getelementptr inbounds i64, ptr %ranges, i64 1
  store i64 16, ptr %record.bytes.slot, align 8, !tbaa !0
  %data.slot = getelementptr inbounds i8, ptr %output, i64 8
  %data = load ptr, ptr %data.slot, align 8, !tbaa !4
  %data.start = ptrtoint ptr %data to i64
  %data.start.slot = getelementptr inbounds i64, ptr %ranges, i64 2
  store i64 %data.start, ptr %data.start.slot, align 8, !tbaa !0
  %data.bytes.slot = getelementptr inbounds i64, ptr %ranges, i64 3
  store i64 8, ptr %data.bytes.slot, align 8, !tbaa !0
  %record.remaining = xor i64 %record.start, -1
  %record.overflow = icmp ugt i64 16, %record.remaining
  br i1 %record.overflow, label %fail, label %check.data

check.data:
  %data.remaining = xor i64 %data.start, -1
  %data.overflow = icmp ugt i64 8, %data.remaining
  br i1 %data.overflow, label %fail, label %check.overlap

check.overlap:
  %record.start.stored = load i64, ptr %ranges, align 8, !tbaa !0
  %data.start.stored = load i64, ptr %data.start.slot, align 8, !tbaa !0
  %data.end = add i64 %data.start.stored, 8
  %record.before = icmp ult i64 %record.start.stored, %data.end
  %record.end = add i64 %record.start.stored, 16
  %data.before = icmp ult i64 %data.start.stored, %record.end
  %overlap = and i1 %record.before, %data.before
  br i1 %overlap, label %fail, label %write

write:
  %square = fmul double %theta, %theta
  store double %square, ptr %output, align 8, !tbaa !6
  store double %theta, ptr %data, align 8, !tbaa !6
  ret i1 true

fail:
  ret i1 false
}

; double loss(double theta) {
;   double data = 0;
;   record output = {0, &data};
;   if (!publish(theta, &output)) return 0;
;   return output.value + data;
; }
define double @loss(double %theta) {
entry:
  %data = alloca double, align 8
  %output = alloca { double, ptr }, align 8
  store double 0.000000e+00, ptr %data, align 8, !tbaa !6
  store double 0.000000e+00, ptr %output, align 8, !tbaa !6
  %data.slot = getelementptr inbounds i8, ptr %output, i64 8
  store ptr %data, ptr %data.slot, align 8, !tbaa !4
  %published = call i1 @publish(double %theta, ptr %output)
  br i1 %published, label %sum, label %fail

sum:
  %value = load double, ptr %output, align 8, !tbaa !6
  %first = load double, ptr %data, align 8, !tbaa !6
  %result = fadd double %value, %first
  ret double %result

fail:
  ret double 0.000000e+00
}

; struct bounds { uintptr_t begin; uintptr_t end; };
;
; double inside(const double *p, const bounds *b) {
;   uintptr_t address = (uintptr_t)p;
;   if (address < b->begin || address >= b->end) return 0;
;   return *p * *p;
; }
define double @inside(ptr %p, ptr %b) noinline {
entry:
  %address = ptrtoint ptr %p to i64
  %begin = load i64, ptr %b, align 8, !tbaa !0
  %below = icmp ult i64 %address, %begin
  br i1 %below, label %outside, label %check.end

check.end:
  %end.slot = getelementptr inbounds i64, ptr %b, i64 1
  %end = load i64, ptr %end.slot, align 8, !tbaa !0
  %above = icmp uge i64 %address, %end
  br i1 %above, label %outside, label %square

square:
  %x = load double, ptr %p, align 8, !tbaa !6
  %result = fmul double %x, %x
  ret double %result

outside:
  ret double 0.000000e+00
}

; double bounded(double theta) {
;   double x = theta;
;   bounds b = {(uintptr_t)&x, (uintptr_t)(&x + 1)};
;   return inside(&x, &b);
; }
define double @bounded(double %theta) {
entry:
  %x = alloca double, align 8
  %b = alloca [2 x i64], align 8
  store double %theta, ptr %x, align 8, !tbaa !6
  %begin = ptrtoint ptr %x to i64
  store i64 %begin, ptr %b, align 8, !tbaa !0
  %end = add i64 %begin, 8
  %end.slot = getelementptr inbounds i64, ptr %b, i64 1
  store i64 %end, ptr %end.slot, align 8, !tbaa !0
  %result = call double @inside(ptr %x, ptr %b)
  ret double %result
}

; loss(theta) = theta * theta + theta and bounded(theta) = theta * theta
define i32 @main() {
entry:
  %loss = call double @loss(double 2.000000e+00)
  %loss.ok = fcmp oeq double %loss, 6.000000e+00
  %dloss = call double (ptr, ...) @__enzyme_autodiff(ptr @loss, double 2.000000e+00)
  %dloss.ok = fcmp oeq double %dloss, 5.000000e+00
  %bounded = call double @bounded(double 2.000000e+00)
  %bounded.ok = fcmp oeq double %bounded, 4.000000e+00
  %dbounded = call double (ptr, ...) @__enzyme_autodiff(ptr @bounded, double 2.000000e+00)
  %dbounded.ok = fcmp oeq double %dbounded, 4.000000e+00
  %primal.ok = and i1 %loss.ok, %bounded.ok
  %derivative.ok = and i1 %dloss.ok, %dbounded.ok
  %ok = and i1 %primal.ok, %derivative.ok
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}

!0 = !{!1, !1, i64 0}
!1 = !{!"long", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C++ TBAA"}
!4 = !{!5, !5, i64 0}
!5 = !{!"any pointer", !2, i64 0}
!6 = !{!7, !7, i64 0}
!7 = !{!"double", !2, i64 0}
