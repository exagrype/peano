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
 * Rank-global enumerator for tasks
 *
 * The "problem" with tasks is that we often have different solvers running in
 * parallel which all need their own task numbers. And these should, obviously,
 * not conflict. The present enumerator tackles this problem:
 *
 * The class is a wrapper layer around a set of enumerators. It is aware of the
 * maximum number of tasks that our system can handle, and it splits this range
 * into MaxNumberOfEnumerators equally sized parts. Every instance of this class
 * only hands out numbers from its own part.
 *
 * If you had, for example, only numbers from 0 up to 10000-1 and at most two
 * instances of tarch::multicore::TaskEnumerator, then the first instance would
 * only hand out numbers from 0 to 5000-1, and the second one only from 5000 to
 * 10000-1. They ensure that there is no conflict. The parts do not depend on how
 * many instances exist, as numbers handed out before the construction of another
 * instance have to remain within the range of their instance.
 *
 * The actual task number administration is thread-safe, as we rely internally
 * on tarch::Enumerator instances on the heap. However, the creation of these
 * heap objects can lead to race conditions. Therefore, we protect this access
 * explicitly with a semaphore allowing for multiple reads but only one write.
 */
class tarch::multicore::TaskEnumerator {
  public:
    static constexpr int NoNumber = -1;

    static constexpr int MaxNumberOfEnumerators = 128;

    TaskEnumerator();
    void reset();

    /**
     * Get a new task number
     *
     * Returns a unique non-zero number which is not yet used anywhere else on
     * this rank. The function delegates the call to an instance of
     * @ref tarch::Enumerator::getNumber(). Consequently, it is
     * thread-safe.
     *
     * @return Non-zero number or tarch::Enumerator::NoNumber if there's no
     *   number left.
     */
    int getNumber();

    /**
     * Release a task number
     *
     * Free a number again. number has to be the result of a previous
     * getNumber() call. Is thread-safe.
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

