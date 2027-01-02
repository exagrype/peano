#include "Strategy.h"
#include "AllOnGPU.h"
#include "Hardcoded.h"
#include "tarch/multicore/Task.h"
#include "tarch/accelerator/accelerator.h"

int tarch::multicore::orchestration::Strategy::getMaxNumberOfHeldBackTasks() const {
  return UnlimitedNumberOfHeldBackTasks;
}


tarch::multicore::orchestration::Strategy* tarch::multicore::orchestration::createDefaultStrategy() {
  return createDefaultStrategy(Strategy::UnlimitedNumberOfHeldBackTasks);
}


tarch::multicore::orchestration::Strategy* tarch::multicore::orchestration::createDefaultStrategy(
  int maxNumberOfHeldBackTasks
) {
  #if defined(GPUOffloadingOff)
  return Hardcoded::createFuseAll(
    16, //  tasks to fuse
    tarch::multicore::Task::Host,
    maxNumberOfHeldBackTasks
  );
  #else
  return new AllOnGPU(0, FusionImplementation::EagerConsumerTasks, maxNumberOfHeldBackTasks);
  #endif
}


tarch::multicore::orchestration::Strategy* tarch::multicore::orchestration::createDefaultStrategy(
  FusionImplementation fusionImplementation,
  int                  maxNumberOfHeldBackTasks
) {
  #if defined(GPUOffloadingOff)
  return new Hardcoded(
    16, // min tasks to fuse
    16, // max tasks to fuse
    tarch::multicore::Task::Host,
    Hardcoded::NoNestedParallelism,
    fusionImplementation,
    maxNumberOfHeldBackTasks
  );
  #else
  return new AllOnGPU(0, fusionImplementation, maxNumberOfHeldBackTasks);
  #endif
}
