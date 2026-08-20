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

/// Real Itanium-mangled names for Halide::operator+/-(const Expr &, const Expr &).
/// Verified against clang++-14 output on a Halide generator TU, see
/// mull-ps/docs/halide-mangled-names.md.
static const char *kHalideAdd = "_ZN6HalideplERKNS_4ExprES2_";
static const char *kHalideSub = "_ZN6HalidemiERKNS_4ExprES2_";
static const char *kHalideMul = "_ZN6HalidemlERKNS_4ExprES2_";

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

  ASSERT_EQ(calleeName(call), "_ZN6HalidedvERKNS_4ExprES2_");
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
