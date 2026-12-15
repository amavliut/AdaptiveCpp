/*
 * This file is part of AdaptiveCpp, an implementation of SYCL and C++ standard
 * parallelism for CPUs and GPUs.
 *
 * Copyright The AdaptiveCpp Contributors
 *
 * AdaptiveCpp is released under the BSD 2-Clause "Simplified" License.
 * See file LICENSE in the project root for full license details.
 */
// SPDX-License-Identifier: BSD-2-Clause

#include "hipSYCL/compiler/llvm-to-backend/host/PollyCheck.hpp"
#include "hipSYCL/common/debug.hpp"
#include "hipSYCL/compiler/cbs/IRUtils.hpp"

#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/ScalarEvolution.h>
#include <llvm/IR/DiagnosticHandler.h>
#include <llvm/IR/DiagnosticInfo.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Passes/PassPlugin.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/Utils/Cloning.h>

#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// Polly's registration entry point, exported by libLLVM when LLVM is built with Polly linked in
// (e.g. Ubuntu's packages). Weak: without Polly, the check is skipped.
__attribute__((weak)) llvm::PassPluginLibraryInfo getPollyPluginInfo();

namespace hipsycl {
namespace compiler {
namespace {

// Polly's canonicalization (with SROA and LICM, as polly-canonicalize does not hoist the uniform
// values CBS computes in a work-item loop), then SCoP construction
constexpr const char *Pipeline =
    "function(sroa,early-cse<memssa>,instcombine<no-verify-fixpoint>,simplifycfg,tailcallelim,"
    "simplifycfg,reassociate,loop-mssa(loop-rotate,licm),instcombine<no-verify-fixpoint>,"
    "loop(indvars),polly-prepare,require<polly-function-scops>)";

void setOption(llvm::StringRef Name, llvm::StringRef Value) {
  if (auto *O = llvm::cl::getRegisteredOptions().lookup(Name))
    O->addOccurrence(0, Name, Value);
}

// the SCoPs Polly builds, from its remarks: entry and exit block (no exit: the whole function)
struct ScopCollector : llvm::DiagnosticHandler {
  std::vector<std::pair<const llvm::BasicBlock *, const llvm::BasicBlock *>> Scops;
  const llvm::BasicBlock *Entry = nullptr;
  bool Verbose = false;

  bool isAnalysisRemarkEnabled(llvm::StringRef PassName) const override {
    return PassName == "polly-scops";
  }
  bool isAnyRemarkEnabled() const override { return true; }
  bool handleDiagnostics(const llvm::DiagnosticInfo &DI) override {
    auto *R = llvm::dyn_cast<llvm::OptimizationRemarkAnalysis>(&DI);
    if (!R)
      return false;
    if (R->getPassName() != "polly-scops")
      return true;
    auto *BB = llvm::dyn_cast_or_null<llvm::BasicBlock>(R->getCodeRegion());
    if (Verbose && R->getRemarkName().starts_with("Scop"))
      llvm::errs() << "[polly-check] remark " << R->getRemarkName() << " "
                   << (BB ? BB->getName() : "?") << ": " << R->getMsg() << "\n";
    if (R->getRemarkName() == "ScopEntry")
      Entry = BB;
    else if (R->getRemarkName() == "ScopEnd" && Entry && R->getMsg() == "SCoP ends here.")
      Scops.emplace_back(Entry, BB == Entry ? nullptr : BB);
    return true;
  }
};

bool isWorkItemLoop(const llvm::Loop &L) {
  auto Name = L.getHeader()->getName();
  return utils::isWorkItemLoop(L) || (Name.starts_with("header.") && Name.contains(".subcfg."));
}

struct LoopReport {
  std::string Location;
  unsigned Depth;
  const char *TripCount;
  bool InScop[2];
};

// runs the pipeline on a copy of M and reports the loops around barriers of each kernel
std::map<std::string, std::vector<LoopReport>> analyze(const llvm::Module &M, bool IgnoreAliasing,
                                                      bool Verbose) {
  setOption("polly-invariant-load-hoisting", "true");
  setOption("polly-ignore-aliasing", IgnoreAliasing ? "true" : "false");
  auto Copy = llvm::CloneModule(M);

  llvm::PassBuilder PB;
  getPollyPluginInfo().RegisterPassBuilderCallbacks(PB);
  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  llvm::ModulePassManager MPM;
  if (auto Err = PB.parsePassPipeline(MPM, Pipeline)) {
    HIPSYCL_DEBUG_WARNING << "PollyCheck: invalid pipeline: " << llvm::toString(std::move(Err))
                          << "\n";
    return {};
  }

  auto &Ctx = Copy->getContext();
  auto OldHandler = Ctx.getDiagnosticHandler();
  auto Collector = std::make_unique<ScopCollector>();
  Collector->Verbose = Verbose;
  auto *Scops = &Collector->Scops;
  Ctx.setDiagnosticHandler(std::move(Collector));
  MPM.run(*Copy, MAM);
  auto Found = std::move(*Scops);
  Ctx.setDiagnosticHandler(std::move(OldHandler));

  std::map<std::string, std::vector<LoopReport>> Reports;
  for (auto &F : *Copy) {
    if (F.isDeclaration() || !F.getName().contains("__acpp_sscp_kernel") ||
        F.getName().ends_with("_original"))
      continue;
    auto &LI = FAM.getResult<llvm::LoopAnalysis>(F);
    auto &DT = FAM.getResult<llvm::DominatorTreeAnalysis>(F);
    auto &SE = FAM.getResult<llvm::ScalarEvolutionAnalysis>(F);
    // as Region::contains
    auto InRegion = [&DT](const llvm::BasicBlock *Entry, const llvm::BasicBlock *Exit,
                          const llvm::BasicBlock *BB) {
      return !Exit || (DT.dominates(Entry, BB) &&
                       !(DT.dominates(Exit, BB) && DT.dominates(Entry, Exit)));
    };
    for (auto *L : LI.getLoopsInPreorder()) {
      if (isWorkItemLoop(*L) || llvm::none_of(L->getLoopsInPreorder(), [L](llvm::Loop *Sub) {
            return Sub != L && isWorkItemLoop(*Sub);
          }))
        continue;
      LoopReport R{"?", L->getLoopDepth(), "no", {false, false}};
      // the first source line in the loop (CBS's blocks have none)
      for (auto *BB : L->blocks())
        if (auto It = llvm::find_if(*BB, [](auto &I) { return I.getDebugLoc() && I.getDebugLoc().getLine(); });
            It != BB->end()) {
          auto &Loc = It->getDebugLoc();
          R.Location = (Loc->getFilename() + ":" + llvm::Twine{Loc.getLine()}).str();
          break;
        }
      llvm::SmallVector<const llvm::SCEVPredicate *, 4> Preds;
      if (!llvm::isa<llvm::SCEVCouldNotCompute>(SE.getBackedgeTakenCount(L)))
        R.TripCount = "yes";
      else if (!llvm::isa<llvm::SCEVCouldNotCompute>(SE.getPredicatedBackedgeTakenCount(L, Preds)) &&
               Preds.empty())
        R.TripCount = "pred"; // countable, but the plain query depends on SCEV's query order
      R.InScop[IgnoreAliasing] = llvm::any_of(Found, [&](auto &S) {
        return S.first->getParent() == &F && llvm::all_of(L->blocks(), [&](auto *BB) {
                 return InRegion(S.first, S.second, BB);
               });
      });
      Reports[F.getName().str()].push_back(R);
    }
  }
  return Reports;
}

} // namespace

void reportScops(const llvm::Module &M, bool Verbose) {
  if (!getPollyPluginInfo) {
    HIPSYCL_DEBUG_WARNING << "PollyCheck: LLVM was built without Polly, skipping\n";
    return;
  }
  static std::mutex Mutex; // Polly's options are global
  std::lock_guard<std::mutex> Lock{Mutex};
  auto Reports = analyze(M, false, Verbose);
  auto NoAlias = analyze(M, true, Verbose);
  setOption("polly-ignore-aliasing", "false");

  std::string Out;
  llvm::raw_string_ostream OS{Out};
  for (auto &[Kernel, Loops] : Reports) {
    unsigned TC = 0, Scop[2] = {0, 0};
    for (size_t I = 0; I < Loops.size(); ++I) {
      auto &R = Loops[I];
      R.InScop[1] = I < NoAlias[Kernel].size() && NoAlias[Kernel][I].InScop[1];
      TC += R.TripCount[0] != 'n';
      Scop[0] += R.InScop[0];
      Scop[1] += R.InScop[1];
      OS << "[polly-check] loop " << Kernel << " " << R.Location << " depth " << R.Depth
         << " tc " << R.TripCount << " scop " << (R.InScop[0] ? "yes" : "no")
         << " scop-noalias " << (R.InScop[1] ? "yes" : "no") << "\n";
    }
    OS << "[polly-check] kernel " << Kernel << " barrier-loops " << Loops.size() << " tc " << TC
       << " scop " << Scop[0] << " scop-noalias " << Scop[1] << "\n";
  }
  llvm::errs() << Out;
}

} // namespace compiler
} // namespace hipsycl
