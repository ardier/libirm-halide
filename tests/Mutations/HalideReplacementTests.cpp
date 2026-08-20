//
//  Copyright 2019 Mull Project
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//

#include <gtest/gtest.h>
#include <irm/irm.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>

using namespace irm;

/// Real Itanium-mangled names for Halide::operator+/-/*(Expr, Expr), extracted
/// from clang++-14 output on the benchmark generator TUs. Note Expr is passed
/// BY VALUE (NS_4ExprE), not by const reference. See
/// mull-ps/docs/halide-mangled-names.md.
static const char *kHalideAdd = "_ZN6HalideplENS_4ExprES0_";
static const char *kHalideSub = "_ZN6HalidemiENS_4ExprES0_";
static const char *kHalideMul = "_ZN6HalidemlENS_4ExprES0_";
static const char *kHalideDiv = "_ZN6HalidedvENS_4ExprES0_";

/// Schedule directives: same signature across all three, but the mangled token
/// carries an Itanium length prefix (9vectorize / 6unroll / 8parallel), so the
/// rewrite changes the length of the name.
static const char *kFuncVectorize = "_ZN6Halide4Func9vectorizeERKNS_9VarOrRVarE";
static const char *kFuncUnroll = "_ZN6Halide4Func6unrollERKNS_9VarOrRVarE";
static const char *kFuncParallel = "_ZN6Halide4Func8parallelERKNS_9VarOrRVarE";
static const char *kStageVectorize = "_ZN6Halide5Stage9vectorizeERKNS_9VarOrRVarE";
static const char *kStageUnroll = "_ZN6Halide5Stage6unrollERKNS_9VarOrRVarE";

/// 3-argument forms: (VarOrRVar const &, Expr const &, TailStrategy)
static const char *kFuncVectorize3 =
    "_ZN6Halide4Func9vectorizeERKNS_9VarOrRVarERKNS_4ExprENS_12TailStrategyE";
static const char *kFuncUnroll3 =
    "_ZN6Halide4Func6unrollERKNS_9VarOrRVarERKNS_4ExprENS_12TailStrategyE";
static const char *kStageParallel3 =
    "_ZN6Halide5Stage8parallelERKNS_9VarOrRVarERKNS_4ExprENS_12TailStrategyE";
static const char *kStageVectorize3 =
    "_ZN6Halide5Stage9vectorizeERKNS_9VarOrRVarERKNS_4ExprENS_12TailStrategyE";

/// compute_at / store_at, all three parameter lists
static const char *kComputeAtLoopLevel = "_ZN6Halide4Func10compute_atENS_9LoopLevelE";
static const char *kStoreAtLoopLevel = "_ZN6Halide4Func8store_atENS_9LoopLevelE";
static const char *kComputeAtVar = "_ZN6Halide4Func10compute_atERKS0_RKNS_3VarE";
static const char *kStoreAtVar = "_ZN6Halide4Func8store_atERKS0_RKNS_3VarE";
static const char *kComputeAtRVar = "_ZN6Halide4Func10compute_atERKS0_RKNS_4RVarE";
static const char *kStoreAtRVar = "_ZN6Halide4Func8store_atERKS0_RKNS_4RVarE";

namespace {

/// Mirrors how Halide lowers `Expr operator+(const Expr &, const Expr &)`:
/// the Expr return value is returned indirectly via an sret pointer, so the
/// LLVM-level signature is void(ptr sret, ptr, ptr).
struct HalideIRFixture {
  llvm::LLVMContext context;
  llvm::Module module;
  llvm::FunctionType *halideOpType;
  llvm::Function *caller;
  llvm::BasicBlock *entry;

  HalideIRFixture() : module("halide-test", context) {
    auto *voidTy = llvm::Type::getVoidTy(context);
    auto *ptrTy = llvm::Type::getInt8PtrTy(context);
    halideOpType = llvm::FunctionType::get(voidTy, { ptrTy, ptrTy, ptrTy }, false);

    auto *callerType = llvm::FunctionType::get(voidTy, false);
    caller =
        llvm::Function::Create(callerType, llvm::Function::ExternalLinkage, "generate", module);
    entry = llvm::BasicBlock::Create(context, "entry", caller);
  }

  llvm::Function *declare(const char *name, llvm::FunctionType *type = nullptr) {
    return llvm::Function::Create(type ? type : halideOpType,
                                  llvm::Function::ExternalLinkage,
                                  name,
                                  module);
  }

  /// A template instantiation the compiler emitted into this TU: linkonce_odr
  /// with a body, as opposed to an external declaration resolved from
  /// libHalide at link time.
  llvm::Function *define(const char *name, llvm::FunctionType *type = nullptr) {
    auto *fn = llvm::Function::Create(type ? type : halideOpType,
                                      llvm::Function::LinkOnceODRLinkage,
                                      name,
                                      module);
    auto *bb = llvm::BasicBlock::Create(context, "entry", fn);
    llvm::ReturnInst::Create(context, bb);
    return fn;
  }

  /// Three undef pointer arguments: sret slot, lhs, rhs.
  std::vector<llvm::Value *> args() {
    auto *ptrTy = llvm::Type::getInt8PtrTy(context);
    return { llvm::UndefValue::get(ptrTy),
             llvm::UndefValue::get(ptrTy),
             llvm::UndefValue::get(ptrTy) };
  }

  llvm::CallInst *makeCall(llvm::Function *callee) {
    return llvm::CallInst::Create(callee->getFunctionType(), callee, args(), "", entry);
  }

  llvm::InvokeInst *makeInvoke(llvm::Function *callee) {
    auto *normal = llvm::BasicBlock::Create(context, "invoke.cont", caller);
    auto *unwind = llvm::BasicBlock::Create(context, "lpad", caller);
    return llvm::InvokeInst::Create(
        callee->getFunctionType(), callee, normal, unwind, args(), "", entry);
  }
};

llvm::StringRef calleeName(llvm::CallBase *call) {
  llvm::Function *callee = call->getCalledFunction();
  return callee ? callee->getName() : llvm::StringRef();
}

} // namespace

TEST(HalideReplacement, canMutateInvokeInst) {
  HalideIRFixture f;
  auto *invoke = f.makeInvoke(f.declare(kHalideAdd));

  Halide_AddToSub mutator;
  ASSERT_TRUE(mutator.canMutate(invoke));
}

/// Regression: the mechanism used to be InvokeInst-only. Whether a Halide API
/// call lowers to `invoke` or `call` depends on whether a destructible
/// temporary happens to be live nearby, not on try/catch, so plain calls must
/// be mutatable too.
TEST(HalideReplacement, canMutateCallInst) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare(kHalideAdd));

  Halide_AddToSub mutator;
  ASSERT_TRUE(mutator.canMutate(call));
}

TEST(HalideReplacement, canMutateRejectsUnrelatedCallee) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare("_ZN6Halide4Func7realizeEv"));

  Halide_AddToSub mutator;
  ASSERT_FALSE(mutator.canMutate(call));
}

TEST(HalideReplacement, canMutateRejectsNonCallInstruction) {
  HalideIRFixture f;
  auto *ret = llvm::ReturnInst::Create(f.context, f.entry);

  Halide_AddToSub mutator;
  ASSERT_FALSE(mutator.canMutate(ret));
}

/// The target sibling is already declared in the module: the call must be
/// redirected to it, and no new declaration should be created.
TEST(HalideReplacement, mutateCallInstWithTargetPresent) {
  HalideIRFixture f;
  auto *add = f.declare(kHalideAdd);
  auto *sub = f.declare(kHalideSub);
  auto *call = f.makeCall(add);

  Halide_AddToSub mutator;
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kHalideSub);
  ASSERT_EQ(call->getCalledFunction(), sub);
}

TEST(HalideReplacement, mutateInvokeInstWithTargetPresent) {
  HalideIRFixture f;
  auto *add = f.declare(kHalideAdd);
  auto *sub = f.declare(kHalideSub);
  auto *invoke = f.makeInvoke(add);

  Halide_AddToSub mutator;
  mutator.mutate(invoke);

  ASSERT_EQ(calleeName(invoke), kHalideSub);
  ASSERT_EQ(invoke->getCalledFunction(), sub);
}

/// Regression: previously a missing sibling silently no-op'd. A translation
/// unit that only ever uses `+` never declares Halide's `-`, so this was the
/// common case, not the corner case.
TEST(HalideReplacement, mutateCreatesTargetWhenAbsent) {
  HalideIRFixture f;
  auto *add = f.declare(kHalideAdd);
  auto *call = f.makeCall(add);

  ASSERT_EQ(f.module.getFunction(kHalideSub), nullptr);

  Halide_AddToSub mutator;
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kHalideSub);
  llvm::Function *created = f.module.getFunction(kHalideSub);
  ASSERT_NE(created, nullptr);
  ASSERT_EQ(created->getFunctionType(), add->getFunctionType());
  ASSERT_TRUE(created->isDeclaration());
}

TEST(HalideReplacement, mutateInvokeCreatesTargetWhenAbsent) {
  HalideIRFixture f;
  auto *invoke = f.makeInvoke(f.declare(kHalideAdd));

  Halide_AddToSub mutator;
  mutator.mutate(invoke);

  ASSERT_EQ(calleeName(invoke), kHalideSub);
  ASSERT_NE(f.module.getFunction(kHalideSub), nullptr);
}

/// A sibling that already exists with an incompatible signature must not be
/// substituted: setCalledFunction would assert (or miscompile) on a return
/// type mismatch.
TEST(HalideReplacement, mutateRefusesTypeMismatchedTarget) {
  HalideIRFixture f;
  auto *add = f.declare(kHalideAdd);

  auto *wrongType =
      llvm::FunctionType::get(llvm::Type::getInt32Ty(f.context), false);
  f.declare(kHalideSub, wrongType);

  auto *call = f.makeCall(add);

  Halide_AddToSub mutator;
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kHalideAdd) << "callee must be left untouched";
}

TEST(HalideReplacement, mutateLeavesUnrelatedCalleeUntouched) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare("_ZN6Halide4Func7realizeEv"));

  Halide_AddToSub mutator;
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), "_ZN6Halide4Func7realizeEv");
}

/// Only the mangled operator token may be rewritten; the surrounding mangling
/// (parameter types, the _ZN6Halide prefix) must survive verbatim. This is the
/// specific property the printed-IR-offset bug destroyed.
TEST(HalideReplacement, mutatePreservesSurroundingMangling) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare(kHalideMul));

  Halide_MulToDiv mutator;
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kHalideDiv);
}

/// The schedule-directive operators planned for this mechanism swap tokens of
/// differing length (9vectorize -> 6unroll), so the rewrite must not assume the
/// replacement preserves the name's length.
TEST(HalideReplacement, mutateHandlesLengthChangingReplacement) {
  HalideIRFixture f;
  auto *vectorize = f.declare(kFuncVectorize);
  auto *call = f.makeCall(vectorize);

  HalideReplacement mutator({ { "4Func9vectorize", "4Func6unroll" } });
  ASSERT_TRUE(mutator.canMutate(call));
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kFuncUnroll);
}

/// A long operand list makes the printed instruction text much longer than the
/// mangled name, which is exactly what made the old offset arithmetic either
/// silently miss or throw std::out_of_range.
TEST(HalideReplacement, mutateIsIndependentOfPrintedInstructionLength) {
  HalideIRFixture f;
  auto *add = f.declare(kHalideAdd);

  // Give the operands long names so the printed instruction is far longer than
  // the 27-character mangled callee name.
  auto *ptrTy = llvm::Type::getInt8PtrTy(f.context);
  auto *allocaA = new llvm::AllocaInst(
      ptrTy, 0, "a_very_long_operand_name_for_the_left_hand_side", f.entry);
  auto *allocaB = new llvm::AllocaInst(
      ptrTy, 0, "a_very_long_operand_name_for_the_right_hand_side", f.entry);
  auto *allocaR = new llvm::AllocaInst(
      ptrTy, 0, "a_very_long_operand_name_for_the_sret_result_slot", f.entry);

  std::vector<llvm::Value *> longArgs = { allocaR, allocaA, allocaB };
  auto *call =
      llvm::CallInst::Create(add->getFunctionType(), add, longArgs, "", f.entry);

  Halide_AddToSub mutator;
  ASSERT_TRUE(mutator.canMutate(call));
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kHalideSub);
}


// ---------------------------------------------------------------------------
// Schedule-directive swaps
// ---------------------------------------------------------------------------

/// One mapping must cover all four overloads of a directive: {Func, Stage} x
/// {1-arg, 3-arg}. The 3-arg mangled name continues past the matched prefix,
/// and that tail must survive the rewrite verbatim.
TEST(HalideScheduleReplacement, vectorizeToUnrollCoversAllFourOverloads) {
  struct Case {
    const char *from;
    const char *to;
  } cases[] = {
    { kFuncVectorize, kFuncUnroll },
    { kFuncVectorize3, kFuncUnroll3 },
    { kStageVectorize, kStageUnroll },
    { kStageVectorize3, "_ZN6Halide5Stage6unrollERKNS_9VarOrRVarERKNS_4ExprENS_12TailStrategyE" },
  };

  for (const auto &c : cases) {
    HalideIRFixture f;
    auto *call = f.makeCall(f.declare(c.from));

    Halide_vectorize_to_unroll mutator;
    ASSERT_TRUE(mutator.canMutate(call)) << c.from;
    mutator.mutate(call);
    ASSERT_EQ(calleeName(call), c.to) << c.from;
  }
}

/// The class token must never be rewritten: Func:: and Stage:: overloads have
/// different FunctionTypes, so crossing them would be a miscompile.
TEST(HalideScheduleReplacement, preservesFuncStageDistinction) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare(kStageVectorize));

  Halide_vectorize_to_unroll mutator;
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kStageUnroll);
  ASSERT_NE(calleeName(call), kFuncUnroll);
}

TEST(HalideScheduleReplacement, unrollToParallel) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare(kFuncUnroll));

  Halide_unroll_to_parallel mutator;
  ASSERT_TRUE(mutator.canMutate(call));
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kFuncParallel);
}

TEST(HalideScheduleReplacement, parallelToVectorizeThreeArgStage) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare(kStageParallel3));

  Halide_parallel_to_vectorize mutator;
  ASSERT_TRUE(mutator.canMutate(call));
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kStageVectorize3);
}

/// The directives are the reason the rewrite must not assume a fixed length:
/// 9vectorize -> 6unroll shortens the name, 6unroll -> 8parallel lengthens it.
TEST(HalideScheduleReplacement, roundTripsThroughDifferingTokenLengths) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare(kFuncVectorize));

  Halide_vectorize_to_unroll toUnroll;
  toUnroll.mutate(call);
  ASSERT_EQ(calleeName(call), kFuncUnroll);

  Halide_unroll_to_parallel toParallel;
  toParallel.mutate(call);
  ASSERT_EQ(calleeName(call), kFuncParallel);

  Halide_parallel_to_vectorize toVectorize;
  toVectorize.mutate(call);
  ASSERT_EQ(calleeName(call), kFuncVectorize);
}

TEST(HalideScheduleReplacement, doesNotMatchUnrelatedDirective) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare(kFuncUnroll));

  Halide_vectorize_to_parallel mutator;
  ASSERT_FALSE(mutator.canMutate(call));
  mutator.mutate(call);
  ASSERT_EQ(calleeName(call), kFuncUnroll);
}

/// Halide declares vectorize/unroll/parallel for every {class, arity}
/// combination, so a directive swap can always be resolved -- but usually only
/// after getOrInsertFunction declares it, since a generator rarely calls all
/// three on the same class.
TEST(HalideScheduleReplacement, declaresAbsentDirective) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare(kFuncVectorize));
  ASSERT_EQ(f.module.getFunction(kFuncParallel), nullptr);

  Halide_vectorize_to_parallel mutator;
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kFuncParallel);
  ASSERT_NE(f.module.getFunction(kFuncParallel), nullptr);
}

// ---------------------------------------------------------------------------
// compute_at / store_at
// ---------------------------------------------------------------------------

/// Halide defines compute_at and store_at over the same three parameter lists,
/// so matching on the class and method tokens alone never synthesises a name
/// that libHalide does not define.
TEST(HalideScheduleReplacement, computeAtToStoreAtCoversAllThreeOverloads) {
  struct Case {
    const char *from;
    const char *to;
  } cases[] = {
    { kComputeAtLoopLevel, kStoreAtLoopLevel },
    { kComputeAtVar, kStoreAtVar },
    { kComputeAtRVar, kStoreAtRVar },
  };

  for (const auto &c : cases) {
    HalideIRFixture f;
    auto *call = f.makeCall(f.declare(c.from));

    Halide_compute_at_to_store_at mutator;
    ASSERT_TRUE(mutator.canMutate(call)) << c.from;
    mutator.mutate(call);
    ASSERT_EQ(calleeName(call), c.to) << c.from;
  }
}

TEST(HalideScheduleReplacement, storeAtToComputeAt) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare(kStoreAtVar));

  Halide_store_at_to_compute_at mutator;
  ASSERT_TRUE(mutator.canMutate(call));
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kComputeAtVar);
}

/// GeneratorOutputBase has its own templated compute_at forwarder. Its mangled
/// name carries a different class token, so the Func mapping must not touch it.
TEST(HalideScheduleReplacement, ignoresGeneratorOutputBaseForwarder) {
  HalideIRFixture f;
  auto *call = f.makeCall(
      f.declare("_ZN6Halide8Internal19GeneratorOutputBase10compute_atIJRNS_14GeneratorParamINS_9Loop"
                "LevelEEEEEEvDpOT_"));

  Halide_compute_at_to_store_at mutator;
  ASSERT_FALSE(mutator.canMutate(call));
}


// ---------------------------------------------------------------------------
// Link safety of the getOrInsertFunction fallback
// ---------------------------------------------------------------------------

/// Halide's operator overloads are templated over their operand types, so
/// `x * s_sigma` with a Var and a GeneratorParam<int> instantiates
/// operator*<Var, GeneratorParam<int>> into the translation unit itself rather
/// than calling into libHalide.
static const char *kTemplatedMul =
    "_ZN6HalidemlINS_3VarEiEEDTmlfp_cvT__EERKS1_RKNS_14GeneratorParamIT0_EE";
static const char *kTemplatedSub =
    "_ZN6HalidemiINS_3VarEiEEDTmlfp_cvT__EERKS1_RKNS_14GeneratorParamIT0_EE";

/// Regression: synthesising a declaration for the sibling of a locally-defined
/// template instantiation produces an undefined reference. Nothing in the
/// program instantiates the sibling, so the link of the whole instrumented
/// binary fails -- taking every other mutant in it down too. This is not a
/// hypothetical: it broke apps/bilateral_grid outright.
TEST(HalideReplacement, doesNotDeclareSiblingOfLocallyDefinedTemplate) {
  HalideIRFixture f;
  auto *mul = f.define(kTemplatedMul);
  auto *call = f.makeCall(mul);

  ASSERT_FALSE(mul->isDeclaration());
  ASSERT_EQ(f.module.getFunction(kTemplatedSub), nullptr);

  Halide_MulToSub mutator;
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kTemplatedMul) << "callee must be left alone";
  ASSERT_EQ(f.module.getFunction(kTemplatedSub), nullptr)
      << "must not emit a declaration nothing defines";
}

/// The same hazard from the other side: the sibling is present but only as a
/// declaration, while the original is defined here. Nothing provides a body
/// for the sibling either.
TEST(HalideReplacement, doesNotRedirectToDeclarationOnlySibling) {
  HalideIRFixture f;
  auto *mul = f.define(kTemplatedMul);
  f.declare(kTemplatedSub);
  auto *call = f.makeCall(mul);

  Halide_MulToSub mutator;
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kTemplatedMul);
}

/// When both instantiations happen to be present with bodies, the swap is
/// sound and must still happen.
TEST(HalideReplacement, redirectsBetweenTwoLocallyDefinedTemplates) {
  HalideIRFixture f;
  auto *mul = f.define(kTemplatedMul);
  f.define(kTemplatedSub);
  auto *call = f.makeCall(mul);

  Halide_MulToSub mutator;
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kTemplatedSub);
}

/// The common case must keep working: a non-templated operator is an external
/// declaration resolved from libHalide, so its sibling is too.
TEST(HalideReplacement, stillDeclaresSiblingOfExternalCallee) {
  HalideIRFixture f;
  auto *add = f.declare(kHalideAdd);
  auto *call = f.makeCall(add);

  ASSERT_TRUE(add->isDeclaration());

  Halide_AddToSub mutator;
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), kHalideSub);
  ASSERT_NE(f.module.getFunction(kHalideSub), nullptr);
}

// ---------------------------------------------------------------------------
// Generated operators (HalideOperators.def)
// ---------------------------------------------------------------------------

TEST(HalideGeneratedOperators, relationalSwapOnExprExpr) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare("_ZN6HalideltENS_4ExprES0_"));

  Halide_lt_to_ge mutator;
  ASSERT_TRUE(mutator.canMutate(call));
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), "_ZN6HalidegeENS_4ExprES0_");
}

/// Halide is not uniformly overloaded across relational operators: operator<
/// takes (Expr, int) by value while operator>= takes (Expr const &, int). A
/// token-level swap would name _ZN6HalidegeENS_4ExprEi, which does not exist;
/// getOrInsertFunction would then declare it and the linker -- matching on name
/// alone -- would bind the call to the real const& overload, passing a
/// by-value Expr under the wrong ABI. The mapping table simply omits that pair.
TEST(HalideGeneratedOperators, relationalSwapSkipsAsymmetricOverload) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare("_ZN6HalideltENS_4ExprEi"));

  Halide_lt_to_ge mutator;
  ASSERT_FALSE(mutator.canMutate(call));
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), "_ZN6HalideltENS_4ExprEi");
  ASSERT_EQ(f.module.getFunction("_ZN6HalidegeENS_4ExprEi"), nullptr);
}

/// ...but where both sides do have the overload, the mixed form is swapped.
TEST(HalideGeneratedOperators, relationalSwapCoversMixedFormWhenSymmetric) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare("_ZN6HalideltENS_4ExprEi"));

  Halide_lt_to_le mutator;
  ASSERT_TRUE(mutator.canMutate(call));
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), "_ZN6HalideleENS_4ExprEi");
}

/// operator<< has eleven std::ostream overloads; operator>> has none. Swapping
/// on the bare token would rewrite a stream insertion into a symbol that does
/// not exist anywhere.
TEST(HalideGeneratedOperators, shiftSwapLeavesOstreamOverloadsAlone) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare("_ZN6HalidelsERSoRKNS_4TypeE"));

  Halide_lshift_to_rshift mutator;
  ASSERT_FALSE(mutator.canMutate(call));
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), "_ZN6HalidelsERSoRKNS_4TypeE");
  ASSERT_EQ(f.module.getFunction("_ZN6HalidersERSoRKNS_4TypeE"), nullptr);
}

TEST(HalideGeneratedOperators, shiftSwapStillCoversExprOverloads) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare("_ZN6HalidelsENS_4ExprES0_"));

  Halide_lshift_to_rshift mutator;
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), "_ZN6HalidersENS_4ExprES0_");
}

/// The previous hand-written add_assign operator was dead and malformed: its
/// mapping "_ZN6Halide7FuncRefpLE" -> "_ZN6Halide7FuncRefmI" dropped the E that
/// terminates the nested name, yielding _ZN6Halide7FuncRefmINS_4ExprE. That
/// symbol does not exist -- the real one is _ZN6Halide7FuncRefmIENS_4ExprE --
/// so it would have produced an undefined reference. Two of its other four
/// mappings named float16_t overloads libHalide does not define at all, and one
/// used the opcode "pI", which is not valid Itanium for +=.
TEST(HalideGeneratedOperators, compoundAssignProducesTheRealMangledName) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare("_ZN6Halide7FuncRefpLENS_4ExprE"));

  Halide_add_assign_to_sub_assign mutator;
  ASSERT_TRUE(mutator.canMutate(call));
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), "_ZN6Halide7FuncRefmIENS_4ExprE");
  ASSERT_EQ(f.module.getFunction("_ZN6Halide7FuncRefmINS_4ExprE"), nullptr)
      << "the E-dropping form from the old mapping must never be produced";
}

TEST(HalideGeneratedOperators, compoundAssignCoversFreeFunctionForm) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare("_ZN6HalidemLERNS_4ExprES0_"));

  Halide_mul_assign_to_div_assign mutator;
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), "_ZN6HalidedVERNS_4ExprES0_");
}

/// min/max are plain functions rather than operators, so the swapped token is
/// a length-prefixed name; both are exactly three characters here, but the
/// rewrite must not depend on that.
TEST(HalideGeneratedOperators, minMaxSwap) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare("_ZN6Halide3minENS_4ExprES0_"));

  Halide_min_to_max mutator;
  ASSERT_TRUE(mutator.canMutate(call));
  mutator.mutate(call);

  ASSERT_EQ(calleeName(call), "_ZN6Halide3maxENS_4ExprES0_");
}

/// operator!, unary operator- and operator~ all have the signature Expr(Expr),
/// so all six orderings are valid same-signature swaps.
TEST(HalideGeneratedOperators, unaryOperatorsAreMutuallyInterchangeable) {
  struct Case {
    const char *from;
    const char *to;
  } cases[] = {
    { "_ZN6HalidentENS_4ExprE", "_ZN6HalidengENS_4ExprE" },
    { "_ZN6HalidengENS_4ExprE", "_ZN6HalidecoENS_4ExprE" },
    { "_ZN6HalidecoENS_4ExprE", "_ZN6HalidentENS_4ExprE" },
  };
  int i = 0;
  for (const auto &c : cases) {
    HalideIRFixture f;
    auto *call = f.makeCall(f.declare(c.from));
    if (i == 0) {
      Halide_not_to_negate m;
      m.mutate(call);
    } else if (i == 1) {
      Halide_negate_to_bitwise_not m;
      m.mutate(call);
    } else {
      Halide_bitwise_not_to_not m;
      m.mutate(call);
    }
    ASSERT_EQ(calleeName(call), c.to) << c.from;
    i++;
  }
}

/// Cross-family independence: a relational mutator must ignore an arithmetic
/// callee even though both are two-letter tokens after _ZN6Halide.
TEST(HalideGeneratedOperators, doesNotMatchUnrelatedOperatorFamily) {
  HalideIRFixture f;
  auto *call = f.makeCall(f.declare("_ZN6HalideplENS_4ExprES0_"));

  Halide_eq_to_ne mutator;
  ASSERT_FALSE(mutator.canMutate(call));
}
