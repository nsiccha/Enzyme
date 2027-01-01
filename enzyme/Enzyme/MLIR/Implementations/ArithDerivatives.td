include "Common.td"

def : MLIRDerivative<"arith", "AddFOp", (Op $x, $y),
                    [
                      (DiffeRet),
                      (DiffeRet),
                    ]
                  >;

def : MLIRDerivative<"arith", "SubFOp", (Op $x, $y),
                    [
                      (DiffeRet),
                      (NegF (DiffeRet)),
                    ]
                  >;
def : MLIRDerivative<"arith", "NegFOp", (Op $x),
                    [
                      (NegF (DiffeRet)),
                    ]
                  >;
def : MLIRDerivative<"arith", "MulFOp", (Op $x, $y),
                    [
                      (CheckedMulF (DiffeRet), $y),
                      (CheckedMulF (DiffeRet), $x)
                    ]
                  >;
def : MLIRDerivative<"arith", "DivFOp", (Op $x, $y),
                    [
                      (CheckedDivF (DiffeRet), $y),
                      (NegF (CheckedMulF (CheckedDivF (DiffeRet), $y), (DivF $x, $y)))
                    ],
                    (CheckedDivF (SubF (SelectIfActive $x, (Shadow $x), (ConstantFP<"0","arith", "ConstantOp"> $x)), (SelectIfActive $y, (CheckedMulF (Shadow $y), (DivF $x, $y)), (ConstantFP<"0","arith","ConstantOp"> $y))), $y)
                  >;
def : MLIRDerivative<"arith", "MaxNumFOp", (Op $x, $y),
                    [
                      (Arith_Select (CmpF (Arith_OLT), $x, $y), (ConstantFP<"0","arith","ConstantOp"> $x), (DiffeRet)),
                      (Arith_Select (CmpF (Arith_OLT), $x, $y), (DiffeRet), (ConstantFP<"0","arith","ConstantOp"> $y)),
                    ]
                  >;
def : MLIRDerivative<"arith", "MinNumFOp", (Op $x, $y),
                    [
                      (Arith_Select (CmpF (Arith_OGT), $x, $y), (ConstantFP<"0","arith","ConstantOp"> $x), (DiffeRet)),
                      (Arith_Select (CmpF (Arith_OGT), $x, $y), (DiffeRet), (ConstantFP<"0","arith","ConstantOp"> $y)),
                    ]
                  >;

def IsPosZero : SubRoutine<(Op $x), (CmpF (Arith_OEQ),
                                          (CopySignF (ConstantFP<"1","arith","ConstantOp"> $x), $x),
                                          (ConstantFP<"1","arith","ConstantOp"> $x))>;
def IsNegZero : SubRoutine<(Op $x), (CmpF (Arith_OEQ),
                                          (CopySignF (ConstantFP<"1","arith","ConstantOp"> $x), $x),
                                          (ConstantFP<"-1","arith","ConstantOp"> $x))>;

def : MLIRDerivative<"arith", "MaximumFOp", (Op $x, $y),
                    [
                      (Arith_Select (CmpF (Arith_OLT), $x, $y),
                        (ConstantFP<"0","arith","ConstantOp"> $x),
                        (Arith_Select (AndI (IsNegZero $x), (IsPosZero $y)),
                            (ConstantFP<"0","arith","ConstantOp"> $x),
                            (DiffeRet))),
                      (Arith_Select (CmpF (Arith_OLT), $x, $y),
                        (DiffeRet),
                        (Arith_Select (AndI (IsNegZero $x), (IsPosZero $y)),
                            (DiffeRet),
                            (ConstantFP<"0","arith","ConstantOp"> $x)))
                    ]>;

def : MLIRDerivative<"arith", "MinimumFOp", (Op $x, $y),
                    [
                      (Arith_Select (CmpF (Arith_OLT), $x, $y),
                        (DiffeRet),
                        (Arith_Select (AndI (IsNegZero $x), (IsPosZero $y)),
                            (DiffeRet),
                            (ConstantFP<"0","arith","ConstantOp"> $x))),
                      (Arith_Select (CmpF (Arith_OLT), $x, $y),
                        (ConstantFP<"0","arith","ConstantOp"> $y),
                        (Arith_Select (AndI (IsNegZero $x), (IsPosZero $y)),
                            (ConstantFP<"0","arith","ConstantOp"> $y),
                            (DiffeRet)))
                    ]>;

// The whole number n of r = x - n * y comes from the exact remainder r. The
// rounded quotient x / y can reach the next whole number: 1 / 0.1 is 10, but the
// remainder of 1 and 0.1 is 1 - 9 * 0.1.
def : MLIRDerivative<"arith", "RemFOp", (Op $x, $y),
                    [
                      (DiffeRet),
                      (CheckedMulF (DiffeRet),
                        (NegF (RoundF (DivF (SubF $x, (RemF $x, $y)), $y))))
                    ]
                  >;

def ExtF : ArithInst<"ExtFOp">;
def TruncF : ArithInst<"TruncFOp">;

def : ReadOnlyIdentityOp<"arith", "TruncFOp", [0], (Op $x), [(ExtF (TypeOf $x), (DiffeRet))]>;
def : ReadOnlyIdentityOp<"arith", "ExtFOp", [0], (Op $x), [(TruncF (TypeOf $x), (DiffeRet))]>;
