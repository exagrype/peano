#include "TaskEnumerator.h"

#include "tarch/Assertions.h"
#include "tarch/multicore/Lock.h"
#include "tarch/multicore/MultiReadSingleWriteLock.h"

#include <limits>


tarch::multicore::MultiReadSingleWriteSemaphore&  tarch::multicore::TaskEnumerator::_enumeratorSequenceSemaphore() {
  static tarch::multicore::MultiReadSingleWriteSemaphore semaphore;
  return semaphore;
}
std::vector< tarch::Enumerator* >   tarch::multicore::TaskEnumerator::_enumerator;
tarch::logging::Log                 tarch::multicore::TaskEnumerator::_log( "tarch::multicore::TaskEnumerator" );


tarch::multicore::TaskEnumerator::TaskEnumerator():
  _enumeratorNumber(-1) {
  tarch::multicore::MultiReadSingleWriteLock enumeratorSequenceLock( _enumeratorSequenceSemaphore(), tarch::multicore::MultiReadSingleWriteLock::Write );

  _enumeratorNumber = _enumerator.size();
  assertion1( _enumeratorNumber<MaxNumberOfEnumerators, _enumeratorNumber );

  constexpr int NumbersPerEnumerator = std::numeric_limits<int>::max() / MaxNumberOfEnumerators;
  _enumerator.push_back( new Enumerator( _enumeratorNumber*NumbersPerEnumerator, (_enumeratorNumber+1)*NumbersPerEnumerator ) );
}


void tarch::multicore::TaskEnumerator::reset() {
  assertion2( _enumeratorNumber>=0, _enumeratorNumber, toString() );
  assertion2( _enumeratorNumber<_enumerator.size(), _enumeratorNumber, toString() );
  tarch::multicore::MultiReadSingleWriteLock enumeratorSequenceLock( _enumeratorSequenceSemaphore(), tarch::multicore::MultiReadSingleWriteLock::Read );
  _enumerator.at(_enumeratorNumber)->reset();
}


int tarch::multicore::TaskEnumerator::size() const {
  assertion2( _enumeratorNumber>=0, _enumeratorNumber, toString() );
  assertion2( _enumeratorNumber<_enumerator.size(), _enumeratorNumber, toString() );
  tarch::multicore::MultiReadSingleWriteLock enumeratorSequenceLock( _enumeratorSequenceSemaphore(), tarch::multicore::MultiReadSingleWriteLock::Read );
  return _enumerator.at(_enumeratorNumber)->size();
}


int tarch::multicore::TaskEnumerator::getNumber() {
  assertion2( _enumeratorNumber>=0, _enumeratorNumber, toString() );
  assertion2( _enumeratorNumber<_enumerator.size(), _enumeratorNumber, toString() );
  tarch::multicore::MultiReadSingleWriteLock enumeratorSequenceLock( _enumeratorSequenceSemaphore(), tarch::multicore::MultiReadSingleWriteLock::Read );
  return _enumerator.at(_enumeratorNumber)->getNumber();
}


void tarch::multicore::TaskEnumerator::releaseNumber( int number ) {
  assertion2( _enumeratorNumber>=0, _enumeratorNumber, toString() );
  assertion2( _enumeratorNumber<_enumerator.size(), _enumeratorNumber, toString() );
  tarch::multicore::MultiReadSingleWriteLock enumeratorSequenceLock( _enumeratorSequenceSemaphore(), tarch::multicore::MultiReadSingleWriteLock::Read );
  _enumerator.at(_enumeratorNumber)->releaseNumber(number);
}


std::string tarch::multicore::TaskEnumerator::toString() const {
  tarch::multicore::MultiReadSingleWriteLock enumeratorSequenceLock( _enumeratorSequenceSemaphore(), tarch::multicore::MultiReadSingleWriteLock::Write );
  std::ostringstream msg;
  msg << "{";
  for (auto& p: _enumerator) {
    msg << p->toString();
  }
  msg << "}";
  return msg.str();
}
