#include "TaskTest.h"

#include "tarch/multicore/multicore.h"
#include "tarch/multicore/Task.h"
#include "tarch/multicore/orchestration/Strategy.h"

#if defined(SharedOMP)
#include <atomic>
#include <omp.h>
#include <set>
#include <string>
#include <vector>
#endif


tarch::logging::Log tarch::multicore::tests::TaskTest::_log( "tarch::multicore::tests::TaskTest" );


namespace {
  constexpr tarch::multicore::orchestration::FusionImplementation AllFusionImplementations[] = {
    tarch::multicore::orchestration::FusionImplementation::DisableFusionAndMapOntoNativeTask,
    tarch::multicore::orchestration::FusionImplementation::DisableFusionAndProcessImmediately,
    tarch::multicore::orchestration::FusionImplementation::LazyEvaluation,
    tarch::multicore::orchestration::FusionImplementation::TimedExecution,
    tarch::multicore::orchestration::FusionImplementation::ProducerConsumerTaskSequence,
    tarch::multicore::orchestration::FusionImplementation::EagerConsumerTasks
  };
}


tarch::multicore::tests::TaskTest::TaskTest():
  TestCase( "tarch::multicore::tests::TaskTest" ) {
}


void tarch::multicore::tests::TaskTest::run() {
  testMethod( testChainsOfDependentTasks );
  testMethod( testTaskNumberReusedAsInoutDependency );
  testMethod( testNativeSuccessorsOfFusedTasks );
  testMethod( testFusionOfTasksWithNativeSuccessors );
  testMethod( testChainsOfFusedAndNativeTasks );
  testMethod( testLimitOfHeldBackTasks );
  testMethod( testFuseFunctor );
}


void tarch::multicore::tests::TaskTest::testFuseFunctor() {
  constexpr int TaskType = 1;

  int  runs        = 0;
  int  sum         = 0;
  int  invocations = 0;
  auto run         = [&runs]() { runs++; };
  auto fuse        = [&sum, &invocations](const std::vector<void*>& arguments, int targetDevice) {
    invocations++;
    for (void* argument : arguments) {
      sum += *static_cast<int*>(argument);
    }
  };

  tarch::multicore::TaskWithCopyOfFunctor first(TaskType, Task::DefaultPriority, run, std::make_shared<int>(1), fuse);
  tarch::multicore::TaskWithCopyOfFunctor second(TaskType, Task::DefaultPriority, run, std::make_shared<int>(2), fuse);
  tarch::multicore::TaskWithCopyOfFunctor third(TaskType, Task::DefaultPriority, run, std::make_shared<int>(4), fuse);

  first.fuse({&second, &third});
  validateEquals(invocations, 1);
  validateEquals(sum, 7);
  validateEquals(runs, 0);

  second.run();
  validateEquals(runs, 1);

  tarch::multicore::TaskWithCopyOfFunctor fourth(TaskType, Task::DefaultPriority, run);
  tarch::multicore::TaskWithCopyOfFunctor fifth(TaskType, Task::DefaultPriority, run);
  fourth.fuse({&fifth});
  validateEquals(runs, 3);
  validateEquals(invocations, 1);
}


void tarch::multicore::tests::TaskTest::testChainsOfDependentTasks() {
  #if defined(SharedOMP)
  constexpr int NumberOfProducers = 8;
  constexpr int CellsPerProducer  = 250;
  constexpr int ChainLength       = 7;
  constexpr int NumberOfTasks     = NumberOfProducers * CellsPerProducer * ChainLength;

  std::atomic<int>               clock(0);
  std::vector< std::atomic<int> > started(NumberOfTasks);
  std::vector< std::atomic<int> > finished(NumberOfTasks);
  std::vector< std::atomic<int> > runs(NumberOfTasks);
  for (int i=0; i<NumberOfTasks; i++) {
    started[i]  = -1;
    finished[i] = -1;
    runs[i]     = 0;
  }

  #pragma omp parallel
  #pragma omp single
  {
    #pragma omp taskloop grainsize(1) nogroup untied
    for (int producer=0; producer<NumberOfProducers; producer++) {
      for (int cell=0; cell<CellsPerProducer; cell++) {
        for (int link=0; link<ChainLength; link++) {
          const int number = (producer*CellsPerProducer+cell)*ChainLength + link;
          std::set<tarch::multicore::TaskNumber> inDependencies;
          if (link>0) inDependencies.insert( number-1 );
          tarch::multicore::native::spawnTask(
            new tarch::multicore::TaskWithCopyOfFunctor(
              tarch::multicore::Task::DontFuse,
              tarch::multicore::Task::DefaultPriority,
              [&started,&finished,&runs,&clock,number]() {
                started[number] = clock++;
                runs[number]++;
                volatile double x = 1.0;
                for (int i=0; i<1000; i++) x = x*1.0000001;
                finished[number] = clock++;
              }
            ),
            inDependencies,
            number
          );
        }
      }
    }
    #pragma omp taskwait

    // Consumers: wait for the last task of each chain
    #pragma omp taskloop grainsize(1) nogroup untied
    for (int producer=0; producer<NumberOfProducers; producer++) {
      for (int cell=0; cell<CellsPerProducer; cell++) {
        const int last = (producer*CellsPerProducer+cell)*ChainLength + ChainLength-1;
        tarch::multicore::native::waitForTasks( {last} );
      }
    }
    #pragma omp taskwait
  }

  for (int number=0; number<NumberOfTasks; number++) {
    validateWithParams2( runs[number]==1, number, runs[number] );
    validateWithParams1( finished[number]>started[number], number );
    if (number%ChainLength!=0) {
      validateWithParams3( started[number]>finished[number-1], number, started[number], finished[number-1] );
    }
  }
  #endif
}


void tarch::multicore::tests::TaskTest::testTaskNumberReusedAsInoutDependency() {
  #if defined(SharedOMP)
  std::atomic<int> clock(0);
  std::atomic<int> firstFinished(-1);
  std::atomic<int> secondStarted(-1);
  std::atomic<int> secondFinished(-1);
  bool             waitedSuccessfully = false;

  constexpr int Number = 17;

  #pragma omp parallel
  #pragma omp single
  {
    tarch::multicore::native::spawnTask(
      new tarch::multicore::TaskWithCopyOfFunctor(
        tarch::multicore::Task::DontFuse,
        tarch::multicore::Task::DefaultPriority,
        [&firstFinished,&clock]() {
          volatile double x = 1.0;
          for (int i=0; i<100000; i++) x = x*1.0000001;
          firstFinished = clock++;
        }
      ),
      {},
      Number
    );

    tarch::multicore::native::spawnTask(
      new tarch::multicore::TaskWithCopyOfFunctor(
        tarch::multicore::Task::DontFuse,
        tarch::multicore::Task::DefaultPriority,
        [&secondStarted,&secondFinished,&clock]() {
          secondStarted = clock++;
          volatile double x = 1.0;
          for (int i=0; i<100000; i++) x = x*1.0000001;
          secondFinished = clock++;
        }
      ),
      {Number},
      Number
    );

    tarch::multicore::native::waitForTasks( {Number} );
    // The wait has to wait for the second task. We check the outcome below.
    waitedSuccessfully = secondFinished>=0;
    #pragma omp taskwait
  }

  validate( waitedSuccessfully );
  validateWithParams2( firstFinished>=0, firstFinished, secondStarted );
  validateWithParams2( secondStarted>firstFinished, secondStarted, firstFinished );
  validateWithParams2( secondFinished>secondStarted, secondStarted, secondFinished );
  #endif
}


void tarch::multicore::tests::TaskTest::testNativeSuccessorsOfFusedTasks() {
  #if defined(SharedOMP)
  for (auto fusionImplementation: AllFusionImplementations) {
  auto* previousOrchestration = tarch::multicore::swapOrchestration(
    tarch::multicore::orchestration::createDefaultStrategy(fusionImplementation)
  );

  constexpr int Chains        = 64;
  constexpr int FusedTaskType = 100000;

  // Each chain is a native task, a fused one and another native one. In the
  // first half of the chains, the fused task is held back by its predecessor.
  // The last block of fused tasks has no successor at all.
  std::atomic<int>                clock(0);
  std::vector< std::atomic<int> > middleFinished(2*Chains);
  std::vector< std::atomic<int> > successorStarted(Chains);
  for (int i=0; i<2*Chains; i++)   middleFinished[i]   = -1;
  for (int i=0; i<Chains; i++)     successorStarted[i] = -1;

  std::vector<int> finishedByWaitForAllTasks(2*Chains, 0);

  auto busyWork = []() {
    volatile double x = 1.0;
    for (int i=0; i<10000; i++) x = x*1.0000001;
  };

  #pragma omp parallel
  #pragma omp single
  {
    for (int chain=0; chain<Chains; chain++) {
      const int first  = 3*chain;
      const int middle = 3*chain+1;
      const int last   = 3*chain+2;
      std::set<tarch::multicore::TaskNumber> inDependencies;
      if (chain<Chains/2) {
        tarch::multicore::spawnTask(
          new tarch::multicore::TaskWithCopyOfFunctor(tarch::multicore::Task::DontFuse, tarch::multicore::Task::DefaultPriority, busyWork),
          {},
          first
        );
        inDependencies.insert(first);
      }
      tarch::multicore::spawnTask(
        new tarch::multicore::TaskWithCopyOfFunctor(
          FusedTaskType, tarch::multicore::Task::DefaultPriority,
          [&middleFinished,&clock,busyWork,chain]() { busyWork(); middleFinished[chain] = clock++; }
        ),
        inDependencies,
        middle
      );
      tarch::multicore::spawnTask(
        new tarch::multicore::TaskWithCopyOfFunctor(
          tarch::multicore::Task::DontFuse, tarch::multicore::Task::DefaultPriority,
          [&successorStarted,&clock,chain]() { successorStarted[chain] = clock++; }
        ),
        {middle},
        last
      );
    }

    for (int i=Chains; i<2*Chains; i++) {
      tarch::multicore::spawnTask(
        new tarch::multicore::TaskWithCopyOfFunctor(
          FusedTaskType, tarch::multicore::Task::DefaultPriority,
          [&middleFinished,&clock,i]() { middleFinished[i] = clock++; }
        ),
        {},
        3*Chains+i
      );
    }

    tarch::multicore::waitForAllTasks();

    // Still within the parallel region, i.e. before its implicit barrier
    for (int i=0; i<2*Chains; i++) {
      finishedByWaitForAllTasks[i] = middleFinished[i]>=0;
    }
    for (int chain=0; chain<Chains; chain++) {
      tarch::multicore::waitForTask(3*chain+2);
    }
  }

  for (int i=0; i<2*Chains; i++) {
    validateWithParams1( finishedByWaitForAllTasks[i], i );
  }
  for (int chain=0; chain<Chains; chain++) {
    validateWithParams3( successorStarted[chain]>middleFinished[chain], chain, successorStarted[chain], middleFinished[chain] );
  }

  delete tarch::multicore::swapOrchestration(previousOrchestration);
  }
  #endif
}


void tarch::multicore::tests::TaskTest::testFusionOfTasksWithNativeSuccessors() {
  #if defined(SharedOMP)
  constexpr int NumberOfTasks = 256;
  constexpr int FusedTaskType = 100001;

  class FusedTask: public tarch::multicore::TaskWithCopyOfFunctor {
    private:
      std::atomic<int>& _largestBatch;
    public:
      FusedTask(const std::function<void()>& functor, std::atomic<int>& largestBatch):
        TaskWithCopyOfFunctor(FusedTaskType, tarch::multicore::Task::DefaultPriority, functor),
        _largestBatch(largestBatch) {}

      void fuse(const std::vector<tarch::multicore::Task*>& otherTasks, int targetDevice) override {
        const int batch = 1+static_cast<int>(otherTasks.size());
        int largest = _largestBatch.load();
        while (batch>largest and not _largestBatch.compare_exchange_weak(largest, batch)) {}
        TaskWithCopyOfFunctor::fuse(otherTasks, targetDevice);
      }
  };

  for (auto fusionImplementation: AllFusionImplementations) {
    auto* previousOrchestration = tarch::multicore::swapOrchestration(
      tarch::multicore::orchestration::createDefaultStrategy(fusionImplementation)
    );

    std::atomic<int>                clock(0);
    std::atomic<int>                largestBatch(1);
    std::vector< std::atomic<int> > runs(NumberOfTasks);
    std::vector< std::atomic<int> > finished(NumberOfTasks);
    std::vector< std::atomic<int> > successorStarted(NumberOfTasks);
    int                             finishedSuccessors = 0;
    for (int i=0; i<NumberOfTasks; i++) {
      runs[i]             = 0;
      finished[i]         = -1;
      successorStarted[i] = -1;
    }

    #pragma omp parallel
    #pragma omp single
    {
      // All fused tasks first, so there is a backlog once successors arrive
      for (int i=0; i<NumberOfTasks; i++) {
        tarch::multicore::spawnTask(
          new FusedTask([&runs,&finished,&clock,i]() { runs[i]++; finished[i] = clock++; }, largestBatch),
          {},
          i
        );
      }
      for (int i=0; i<NumberOfTasks; i++) {
        tarch::multicore::spawnTask(
          new tarch::multicore::TaskWithCopyOfFunctor(
            tarch::multicore::Task::DontFuse, tarch::multicore::Task::DefaultPriority,
            [&successorStarted,&clock,i]() { successorStarted[i] = clock++; }
          ),
          {i},
          NumberOfTasks+i
        );
      }
      tarch::multicore::waitForAllTasks();

      // Still within the parallel region, i.e. before its implicit barrier
      for (int i=0; i<NumberOfTasks; i++) {
        finishedSuccessors += successorStarted[i]>=0 ? 1 : 0;
      }
    }

    delete tarch::multicore::swapOrchestration(previousOrchestration);

    const int implementation = static_cast<int>(fusionImplementation);
    validateWithParams2( finishedSuccessors==NumberOfTasks, implementation, finishedSuccessors );
    for (int i=0; i<NumberOfTasks; i++) {
      validateWithParams3( runs[i]==1, implementation, i, runs[i] );
      validateWithParams4( successorStarted[i]>finished[i], implementation, i, successorStarted[i], finished[i] );
    }
    if (
      fusionImplementation==tarch::multicore::orchestration::FusionImplementation::LazyEvaluation
      or
      fusionImplementation==tarch::multicore::orchestration::FusionImplementation::TimedExecution
    ) {
      validateWithParams2( largestBatch>1, implementation, largestBatch );
    }
    logInfo( "testFusionOfTasksWithNativeSuccessors()", "implementation " << implementation << ": largest batch " << largestBatch );
  }
  #endif
}


void tarch::multicore::tests::TaskTest::testChainsOfFusedAndNativeTasks() {
  #if defined(SharedOMP)
  constexpr int Chains        = 300;
  constexpr int Length        = 4;
  constexpr int FusedTaskType = 100002;

  for (auto fusionImplementation: AllFusionImplementations) {
    auto* previousOrchestration = tarch::multicore::swapOrchestration(
      tarch::multicore::orchestration::createDefaultStrategy(fusionImplementation)
    );

    std::atomic<int>                clock(0);
    std::vector< std::atomic<int> > runs(Length*Chains);
    std::vector< std::atomic<int> > finished(Length*Chains);
    std::vector<int>                finishedByWait(Length*Chains, 0);
    int                             failedWaits = 0;
    for (int i=0; i<Length*Chains; i++) {
      runs[i]     = 0;
      finished[i] = -1;
    }

    #pragma omp parallel
    #pragma omp single
    {
      // native -> fused (type A) -> fused (type B) -> native
      for (int chain=0; chain<Chains; chain++) {
        for (int link=0; link<Length; link++) {
          const int number = Length*chain+link;
          std::set<tarch::multicore::TaskNumber> inDependencies;
          if (link>0) inDependencies.insert(number-1);
          const int taskType = (link==1 or link==2) ? FusedTaskType+link : tarch::multicore::Task::DontFuse;
          tarch::multicore::spawnTask(
            new tarch::multicore::TaskWithCopyOfFunctor(
              taskType, tarch::multicore::Task::DefaultPriority,
              [&runs,&finished,&clock,number]() { runs[number]++; finished[number] = clock++; }
            ),
            inDependencies,
            number
          );
        }
        // Wait for some chains while others are still being spawned
        if (chain%50==49) {
          tarch::multicore::waitForTask(Length*chain+Length-1);
          if (finished[Length*chain+Length-1]<0) failedWaits++;
        }
      }
      tarch::multicore::waitForAllTasks();
      for (int i=0; i<Length*Chains; i++) {
        finishedByWait[i] = finished[i]>=0;
      }
    }

    delete tarch::multicore::swapOrchestration(previousOrchestration);

    const int implementation = static_cast<int>(fusionImplementation);
    validateWithParams2( failedWaits==0, implementation, failedWaits );
    for (int i=0; i<Length*Chains; i++) {
      validateWithParams3( runs[i]==1, implementation, i, runs[i] );
      validateWithParams2( finishedByWait[i], implementation, i );
      if (i%Length!=0) {
        validateWithParams2( finished[i]>finished[i-1], implementation, i );
      }
    }
    logInfo( "testChainsOfFusedAndNativeTasks()", "implementation " << implementation << " done" );
  }
  #endif
}


void tarch::multicore::tests::TaskTest::testLimitOfHeldBackTasks() {
  #if defined(SharedOMP)
  constexpr int NumberOfTasks = 2000;
  constexpr int Limit         = 64;
  constexpr int FusedTaskType = 100003;

  auto* previousOrchestration = tarch::multicore::swapOrchestration(
    tarch::multicore::orchestration::createDefaultStrategy(
      tarch::multicore::orchestration::FusionImplementation::LazyEvaluation, Limit
    )
  );

  std::atomic<int> finished(0);
  int              maxUnfinished = 0;

  #pragma omp parallel
  #pragma omp single
  {
    // Nobody wants these tasks, i.e. only the limit makes them run early
    for (int i=0; i<NumberOfTasks; i++) {
      tarch::multicore::spawnTask(
        new tarch::multicore::TaskWithCopyOfFunctor(
          FusedTaskType, tarch::multicore::Task::DefaultPriority, [&finished]() { finished++; }
        ),
        {},
        i
      );
      maxUnfinished = std::max(maxUnfinished, i+1-finished.load());
    }
    tarch::multicore::waitForAllTasks();
  }

  delete tarch::multicore::swapOrchestration(previousOrchestration);

  validateWithParams1( finished==NumberOfTasks, finished.load() );
  validateWithParams1( maxUnfinished<=Limit, maxUnfinished );
  #endif
}
