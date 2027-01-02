#include "parallel.h"

#include "tarch/Assertions.h"
#include "tarch/logging/Log.h"
#include "tarch/logging/Statistics.h"
#include "tarch/mpi/Rank.h"
#include "tarch/multicore/BooleanSemaphore.h"
#include "tarch/multicore/Lock.h"
#include <vector>

namespace {
  std::vector< std::string > classNamesForTaskType;

  /**
   * Guards classNamesForTaskType, as generated code asks for a type in front
   * of the first spawn, i.e. from any traversal thread
   */
  tarch::multicore::BooleanSemaphore  taskTypeSemaphore;
}


int peano4::parallel::getTaskType(const std::string&  className) {
  tarch::multicore::Lock lock(taskTypeSemaphore);
  const int taskTypeCounter = static_cast<int>(classNamesForTaskType.size());
  classNamesForTaskType.push_back( className );

  // The postprocessing scripts replace the type number with this name
  tarch::logging::Statistics::getInstance().log(
    "peano4::parallel::TaskTypes",
    "task type " + std::to_string(taskTypeCounter) + " is " + className
  );

  #if PeanoDebug>0
  std::cout << "assign task " << className << " id " << taskTypeCounter  << std::endl;
  #endif

  return taskTypeCounter;
}


std::string peano4::parallel::getClassNameOfType(int taskType) {
  tarch::multicore::Lock lock(taskTypeSemaphore);
  assertion( taskType>=0 );
  assertion( taskType<classNamesForTaskType.size() );
  return classNamesForTaskType.at(taskType);
}

