; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-wasm-max-params=991 -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=EDGE; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-wasm-max-params=0 -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=BYVAL; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -mtriple=x86_64-unknown-linux-gnu -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=BYVAL; fi

; The JavaScript API of WebAssembly, and so every browser and Node, refuses a
; module with a function of more than 1000 parameters ("param count of 1239
; exceeds internal limit of 1000"), and the WebAssembly backend passes every
; scalar field of an aggregate argument as a parameter of its own. So on a
; WebAssembly target the tape of a subcall is kept in heap memory and passed
; to its reverse pass by pointer when taking it by value would give that
; reverse pass more than -enzyme-wasm-max-params (1000) parameters, counting
; its other arguments too, as -enzyme-max-tape-fields does for any target.
;
; @big caches 1280 doubles for its reverse pass, so its tape goes to heap
; memory. @edge caches 990 doubles: with its two pointer arguments that is 992
; parameters, within 1000, so its tape stays a value; with a limit of 991 its
; arguments put it over (EDGE). @small's tape of 4 doubles always stays a
; value. With the limit off (0), or on another target, every tape is a value.

target datalayout = "e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-i128:128-n32:64-S128-ni:1:10:20"
target triple = "wasm32-unknown-unknown"

declare <640 x double> @llvm.sin.v640f64(<640 x double>)
declare <990 x double> @llvm.sin.v990f64(<990 x double>)
declare <4 x double> @llvm.sin.v4f64(<4 x double>)

define void @big(ptr %x) {
entry:
  %p = getelementptr inbounds double, ptr %x, i32 640
  %a = load <640 x double>, ptr %x, align 8
  %b = load <640 x double>, ptr %p, align 8
  %sa = call <640 x double> @llvm.sin.v640f64(<640 x double> %a)
  %sb = call <640 x double> @llvm.sin.v640f64(<640 x double> %b)
  store <640 x double> %sa, ptr %x, align 8
  store <640 x double> %sb, ptr %p, align 8
  ret void
}

define void @edge(ptr %z) {
entry:
  %v = load <990 x double>, ptr %z, align 8
  %s = call <990 x double> @llvm.sin.v990f64(<990 x double> %v)
  store <990 x double> %s, ptr %z, align 8
  ret void
}

define void @small(ptr %y) {
entry:
  %v = load <4 x double>, ptr %y, align 8
  %s = call <4 x double> @llvm.sin.v4f64(<4 x double> %v)
  store <4 x double> %s, ptr %y, align 8
  ret void
}

define void @caller(ptr %x, ptr %z, ptr %y, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  call void @big(ptr %x)
  call void @edge(ptr %z)
  call void @small(ptr %y)
  %inc = add nuw nsw i32 %i, 1
  %cmp = icmp ult i32 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

define void @dcaller(ptr %x, ptr %dx, ptr %z, ptr %dz, ptr %y, ptr %dy, i32 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller, ptr %x, ptr %dx, ptr %z, ptr %dz, ptr %y, ptr %dy, i32 %n)
  ret void
}

declare void @__enzyme_autodiff(...)

; CHECK: define internal void @diffecaller(
; CHECK: %[[aug:.+]] = call ptr @augmented_big(ptr %x, ptr %"x'")
; CHECK: call {{.*}}<990 x double> @augmented_edge(ptr %z, ptr %"z'")
; CHECK: call {{.*}}<4 x double> @augmented_small(ptr %y, ptr %"y'")
; CHECK: store ptr %[[aug]], ptr %{{.+}}
; CHECK: invertloop:
; CHECK: call void @diffesmall(ptr %y, ptr %"y'", <4 x double> %{{.+}})
; CHECK: call void @diffeedge(ptr %z, ptr %"z'", <990 x double> %{{.+}})
; CHECK: %[[tape:.+]] = load ptr, ptr %{{.+}}
; CHECK: call void @diffebig(ptr %x, ptr %"x'", ptr %[[tape]])

; CHECK: define internal <4 x double> @augmented_small(
; CHECK: define internal void @diffesmall(ptr {{.*}}%y, ptr {{.*}}%"y'", <4 x double> %{{.+}})
; CHECK: define internal <990 x double> @augmented_edge(
; CHECK: define internal void @diffeedge(ptr {{.*}}%z, ptr {{.*}}%"z'", <990 x double> %{{.+}})

; CHECK: define internal ptr @augmented_big(ptr {{.*}}%x, ptr {{.*}}%"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[mem:.+]] = {{(tail )?}}call {{.*}}ptr @malloc(i32 16384)
; CHECK: ret ptr %[[mem]]

; CHECK: define internal void @diffebig(ptr {{.*}}%x, ptr {{.*}}%"x'", ptr noalias {{(nocapture )?}}dereferenceable(16384){{( captures\(none\))?}} %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT: %truetape = load { <640 x double>, <640 x double> }, ptr %tapeArg
; CHECK-NEXT: {{(tail )?}}call void @free(ptr nonnull %tapeArg)

; EDGE: define internal void @diffecaller(
; EDGE: call ptr @augmented_big(ptr %x, ptr %"x'")
; EDGE: call ptr @augmented_edge(ptr %z, ptr %"z'")
; EDGE: call {{.*}}<4 x double> @augmented_small(ptr %y, ptr %"y'")
; EDGE: define internal <4 x double> @augmented_small(
; EDGE: define internal void @diffesmall(ptr {{.*}}%y, ptr {{.*}}%"y'", <4 x double> %{{.+}})
; EDGE: define internal ptr @augmented_edge(ptr {{.*}}%z, ptr {{.*}}%"z'")
; EDGE: define internal void @diffeedge(ptr {{.*}}%z, ptr {{.*}}%"z'", ptr noalias {{(nocapture )?}}dereferenceable(8192){{( captures\(none\))?}} %tapeArg)
; EDGE: define internal ptr @augmented_big(
; EDGE: define internal void @diffebig(ptr {{.*}}%x, ptr {{.*}}%"x'", ptr noalias {{(nocapture )?}}dereferenceable(16384){{( captures\(none\))?}} %tapeArg)

; BYVAL: define internal void @diffecaller(
; BYVAL: call {{.*}}{ <640 x double>, <640 x double> } @augmented_big(ptr %x, ptr %"x'")
; BYVAL: define internal void @diffeedge(ptr {{.*}}%z, ptr {{.*}}%"z'", <990 x double> %{{.+}})
; BYVAL: define internal { <640 x double>, <640 x double> } @augmented_big(
; BYVAL: define internal void @diffebig(ptr {{.*}}%x, ptr {{.*}}%"x'", { <640 x double>, <640 x double> } %tapeArg)
