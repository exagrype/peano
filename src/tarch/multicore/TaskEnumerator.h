// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once


#include "tarch/Enumerator.h"
#include "tarch/multicore/MultiReadSingleWriteSemaphore.h"
#include <set>
#include <string>


namespace tarch {
  namespace multicore {
    class TaskEnumerator;
  }
}

/**
 * Enumerator for task numbers
 *
 * A task which other tasks depend on needs a number, and the dependencies refer
 * to this number only (see tarch::multicore::spawnTask()). Two tasks which are
 * alive at the same time hence must not share a number.
 *
 * The class is a wrapper around a tarch::Enumerator. Each instance holds one of
 * its own, i.e. it keeps track of the numbers which it has handed out, and it
 * is reset on its own.
 *
 * ## Numbers of different instances are not disjoint
 *
 * Every instance starts to count at zero. The constructor lowers the maximum
 * of all instances to roughly the maximum integer divided by the number of
 * instances, but it does not shift the range of any of them. Two instances
 * hence hand out the same numbers.
 *
 * Code whose tasks can depend on each other, or which can be alive at the same
 * time and are waited for by number, therefore has to draw all numbers from
 * one instance. The generated code of the producer-consumer task graph
 * compilers does so through a static instance in the task labels (see
 * peano4.api.taskgraph.compiler.SpawnWithinTraversalAndThenWaitActionSet).
 *
 * The number administration is thread-safe. The creation of the underlying
 * tarch::Enumerator objects is protected by a semaphore which allows multiple
 * readers but only one writer.
 */
class tarch::multicore::TaskEnumerator {
  public:
    static constexpr int NoNumber = -1;

    TaskEnumerator();
    void reset();

    /**
     * Get a new task number
     *
     * The number is not in use within this instance. Other instances may hand
     * out the same number (see the class documentation). The function delegates
     * to tarch::Enumerator::getNumber() and is thread-safe.
     *
     * @return Non-negative number or tarch::Enumerator::NoNumber if there's no
     *   number left.
     */
    int getNumber();

    /**
     * Release a task number
     *
     * Free a number again. number has to be the result of a previous
     * getNumber() call on this instance. Is thread-safe.
     */
    void releaseNumber( int value );

    /**
     * Number of numbers handed out so far.
     */
    int size() const;

    std::string toString() const;

  private:
    /**
     * We use a method instead of a member variable so that thhe static semaphore is is guaranteed
     * to be initialised before we use it. Without this we fall victim to the static initialisation order fiasco.
     */
    static tarch::multicore::MultiReadSingleWriteSemaphore&  _enumeratorSequenceSemaphore();
    static std::vector< tarch::Enumerator* >  _enumerator;
    static tarch::logging::Log                _log;

    /**
     * Number of enumerator that's tied to this instance
     *
     * The value serves as index to access _enumerator.
     *
     * Logically, this attribute is a const attribute. We however cannot
     * make it const, as the constructor first of all has to lock the
     * array _enumerator, then it can determine what the value of
     * _enumeratorNumber number is.
     */
    int                                 _enumeratorNumber;
};

