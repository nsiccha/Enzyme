; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-preopt=false -S | %lli -; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,default<O2>" -S | %lli -; fi
;
; A whole-lane mask is a linear projection of a packed pair of floats.
; Check primal, forward tangent and reverse accumulation for both lanes of
; float/i64 and double/i128 pairs, including the commuted mask operand.

declare float @__enzyme_fwddiff_f32(...)
declare double @__enzyme_fwddiff_f64(...)
declare void @__enzyme_autodiff(...)

define float @project_f32_0(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Float@float}" %src) {
  %values = load <2 x float>, ptr %src, align 4
  %bits = bitcast <2 x float> %values to i64
  %masked = and i64 %bits, 4294967295
  %pair = bitcast i64 %masked to <2 x float>
  %a = extractelement <2 x float> %pair, i32 0
  %b = extractelement <2 x float> %pair, i32 1
  %wa = fmul float %a, 2.0
  %wb = fmul float %b, 3.0
  %sum = fadd float %wa, %wb
  ret float %sum
}

define float @project_f32_1(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Float@float}" %src) {
  %values = load <2 x float>, ptr %src, align 4
  %bits = bitcast <2 x float> %values to i64
  %masked = and i64 18446744069414584320, %bits
  %pair = bitcast i64 %masked to <2 x float>
  %a = extractelement <2 x float> %pair, i32 0
  %b = extractelement <2 x float> %pair, i32 1
  %wa = fmul float %a, 2.0
  %wb = fmul float %b, 3.0
  %sum = fadd float %wa, %wb
  ret float %sum
}

define double @project_f64_0(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Float@double}" %src) {
  %values = load <2 x double>, ptr %src, align 8
  %bits = bitcast <2 x double> %values to i128
  %masked = and i128 %bits, 18446744073709551615
  %pair = bitcast i128 %masked to <2 x double>
  %a = extractelement <2 x double> %pair, i32 0
  %b = extractelement <2 x double> %pair, i32 1
  %wa = fmul double %a, 2.0
  %wb = fmul double %b, 3.0
  %sum = fadd double %wa, %wb
  ret double %sum
}

define double @project_f64_1(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Float@double}" %src) {
  %values = load <2 x double>, ptr %src, align 8
  %bits = bitcast <2 x double> %values to i128
  %masked = and i128 340282366920938463444927863358058659840, %bits
  %pair = bitcast i128 %masked to <2 x double>
  %a = extractelement <2 x double> %pair, i32 0
  %b = extractelement <2 x double> %pair, i32 1
  %wa = fmul double %a, 2.0
  %wb = fmul double %b, 3.0
  %sum = fadd double %wa, %wb
  ret double %sum
}

define i32 @main() {
entry:
  %x_f32 = alloca [2 x float], align 16
  %dx_f32 = alloca [2 x float], align 16
  %gx_f32 = alloca [2 x float], align 16
  %x1_f32 = getelementptr float, ptr %x_f32, i64 1
  %dx1_f32 = getelementptr float, ptr %dx_f32, i64 1
  %gx1_f32 = getelementptr float, ptr %gx_f32, i64 1
  store float 2.0, ptr %x_f32
  store float -3.0, ptr %x1_f32
  store float -7.0, ptr %dx_f32
  store float 11.0, ptr %dx1_f32
  %p_f32_0 = call float @project_f32_0(ptr %x_f32)
  %d_f32_0 = call float (...) @__enzyme_fwddiff_f32(ptr @project_f32_0, metadata !"enzyme_dup", ptr %x_f32, ptr %dx_f32)
  store float 5.0, ptr %gx_f32
  store float 7.0, ptr %gx1_f32
  call void (...) @__enzyme_autodiff(ptr @project_f32_0, metadata !"enzyme_dup", ptr %x_f32, ptr %gx_f32)
  %g0_f32_0 = load float, ptr %gx_f32
  %g1_f32_0 = load float, ptr %gx1_f32
  %ok_p_f32_0 = fcmp oeq float %p_f32_0, 4.0
  %ok_d_f32_0 = fcmp oeq float %d_f32_0, -14.0
  %ok_g0_f32_0 = fcmp oeq float %g0_f32_0, 7.0
  %ok_g1_f32_0 = fcmp oeq float %g1_f32_0, 7.0
  %p_f32_1 = call float @project_f32_1(ptr %x_f32)
  %d_f32_1 = call float (...) @__enzyme_fwddiff_f32(ptr @project_f32_1, metadata !"enzyme_dup", ptr %x_f32, ptr %dx_f32)
  store float 5.0, ptr %gx_f32
  store float 7.0, ptr %gx1_f32
  call void (...) @__enzyme_autodiff(ptr @project_f32_1, metadata !"enzyme_dup", ptr %x_f32, ptr %gx_f32)
  %g0_f32_1 = load float, ptr %gx_f32
  %g1_f32_1 = load float, ptr %gx1_f32
  %ok_p_f32_1 = fcmp oeq float %p_f32_1, -9.0
  %ok_d_f32_1 = fcmp oeq float %d_f32_1, 33.0
  %ok_g0_f32_1 = fcmp oeq float %g0_f32_1, 5.0
  %ok_g1_f32_1 = fcmp oeq float %g1_f32_1, 10.0
  %x_f64 = alloca [2 x double], align 16
  %dx_f64 = alloca [2 x double], align 16
  %gx_f64 = alloca [2 x double], align 16
  %x1_f64 = getelementptr double, ptr %x_f64, i64 1
  %dx1_f64 = getelementptr double, ptr %dx_f64, i64 1
  %gx1_f64 = getelementptr double, ptr %gx_f64, i64 1
  store double 2.0, ptr %x_f64
  store double -3.0, ptr %x1_f64
  store double -7.0, ptr %dx_f64
  store double 11.0, ptr %dx1_f64
  %p_f64_0 = call double @project_f64_0(ptr %x_f64)
  %d_f64_0 = call double (...) @__enzyme_fwddiff_f64(ptr @project_f64_0, metadata !"enzyme_dup", ptr %x_f64, ptr %dx_f64)
  store double 5.0, ptr %gx_f64
  store double 7.0, ptr %gx1_f64
  call void (...) @__enzyme_autodiff(ptr @project_f64_0, metadata !"enzyme_dup", ptr %x_f64, ptr %gx_f64)
  %g0_f64_0 = load double, ptr %gx_f64
  %g1_f64_0 = load double, ptr %gx1_f64
  %ok_p_f64_0 = fcmp oeq double %p_f64_0, 4.0
  %ok_d_f64_0 = fcmp oeq double %d_f64_0, -14.0
  %ok_g0_f64_0 = fcmp oeq double %g0_f64_0, 7.0
  %ok_g1_f64_0 = fcmp oeq double %g1_f64_0, 7.0
  %p_f64_1 = call double @project_f64_1(ptr %x_f64)
  %d_f64_1 = call double (...) @__enzyme_fwddiff_f64(ptr @project_f64_1, metadata !"enzyme_dup", ptr %x_f64, ptr %dx_f64)
  store double 5.0, ptr %gx_f64
  store double 7.0, ptr %gx1_f64
  call void (...) @__enzyme_autodiff(ptr @project_f64_1, metadata !"enzyme_dup", ptr %x_f64, ptr %gx_f64)
  %g0_f64_1 = load double, ptr %gx_f64
  %g1_f64_1 = load double, ptr %gx1_f64
  %ok_p_f64_1 = fcmp oeq double %p_f64_1, -9.0
  %ok_d_f64_1 = fcmp oeq double %d_f64_1, 33.0
  %ok_g0_f64_1 = fcmp oeq double %g0_f64_1, 5.0
  %ok_g1_f64_1 = fcmp oeq double %g1_f64_1, 10.0
  %ok0 = and i1 %ok_p_f32_0, %ok_d_f32_0
  %ok1 = and i1 %ok0, %ok_g0_f32_0
  %ok2 = and i1 %ok1, %ok_g1_f32_0
  %ok3 = and i1 %ok2, %ok_p_f32_1
  %ok4 = and i1 %ok3, %ok_d_f32_1
  %ok5 = and i1 %ok4, %ok_g0_f32_1
  %ok6 = and i1 %ok5, %ok_g1_f32_1
  %ok7 = and i1 %ok6, %ok_p_f64_0
  %ok8 = and i1 %ok7, %ok_d_f64_0
  %ok9 = and i1 %ok8, %ok_g0_f64_0
  %ok10 = and i1 %ok9, %ok_g1_f64_0
  %ok11 = and i1 %ok10, %ok_p_f64_1
  %ok12 = and i1 %ok11, %ok_d_f64_1
  %ok13 = and i1 %ok12, %ok_g0_f64_1
  %ok14 = and i1 %ok13, %ok_g1_f64_1
  %status = select i1 %ok14, i32 0, i32 1
  ret i32 %status
}
