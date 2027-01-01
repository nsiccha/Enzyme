; RUN: if [ %llvmver -ge 15 ]; then \
; RUN:   (if [ "$(uname)" = Linux ]; then ulimit -v 1048576; fi && \
; RUN:    %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes=enzyme -S %s -o %t) && %lli %t; fi
;
; Each switch has four edges to the same successor. Keep the switches by
; disabling preoptimization. Searching from %check for the loop header once
; per path used to queue 4^14 copies of %latch (2 GiB of pointers alone on
; a 64-bit host). Cap the compiler on Linux so a regression fails locally.
; The loop adds x seven times, so its derivative must be seven.

declare double @__enzyme_autodiff(...)

define double @sum(double %x, i64 %n, i8 %k) {
entry:
  br label %header
header:
  %i = phi i64 [0, %entry], [%next, %latch]
  %s = phi double [0.0, %entry], [%add, %latch]
  %next = add nuw i64 %i, 1
  %add = fadd double %s, %x
  br label %check
check:
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %b0
b0:
  switch i8 %k, label %b1 [ i8 1, label %b1  i8 2, label %b1  i8 3, label %b1 ]
b1:
  switch i8 %k, label %b2 [ i8 1, label %b2  i8 2, label %b2  i8 3, label %b2 ]
b2:
  switch i8 %k, label %b3 [ i8 1, label %b3  i8 2, label %b3  i8 3, label %b3 ]
b3:
  switch i8 %k, label %b4 [ i8 1, label %b4  i8 2, label %b4  i8 3, label %b4 ]
b4:
  switch i8 %k, label %b5 [ i8 1, label %b5  i8 2, label %b5  i8 3, label %b5 ]
b5:
  switch i8 %k, label %b6 [ i8 1, label %b6  i8 2, label %b6  i8 3, label %b6 ]
b6:
  switch i8 %k, label %b7 [ i8 1, label %b7  i8 2, label %b7  i8 3, label %b7 ]
b7:
  switch i8 %k, label %b8 [ i8 1, label %b8  i8 2, label %b8  i8 3, label %b8 ]
b8:
  switch i8 %k, label %b9 [ i8 1, label %b9  i8 2, label %b9  i8 3, label %b9 ]
b9:
  switch i8 %k, label %b10 [ i8 1, label %b10  i8 2, label %b10  i8 3, label %b10 ]
b10:
  switch i8 %k, label %b11 [ i8 1, label %b11  i8 2, label %b11  i8 3, label %b11 ]
b11:
  switch i8 %k, label %b12 [ i8 1, label %b12  i8 2, label %b12  i8 3, label %b12 ]
b12:
  switch i8 %k, label %b13 [ i8 1, label %b13  i8 2, label %b13  i8 3, label %b13 ]
b13:
  switch i8 %k, label %latch [ i8 1, label %latch  i8 2, label %latch  i8 3, label %latch ]
latch:
  br label %header
exit:
  ret double %add
}

define i32 @main() {
  %dx = call double (...) @__enzyme_autodiff(ptr @sum, double 2.0, i64 7, i8 3)
  %ok = fcmp oeq double %dx, 7.0
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}
