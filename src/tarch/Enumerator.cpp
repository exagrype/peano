#include "Enumerator.h"

#include "tarch/Assertions.h"
#include "tarch/multicore/Lock.h"

#include <limits>


tarch::logging::Log         tarch::Enumerator::_log( "tarch::Enumerator" );


tarch::Enumerator::Enumerator(int min, int max):
  _semaphore(),
  _activeNumbers(),
  _min(min),
  _max(max),
  _lastNumberHandedOut(min-1)
{}


void tarch::Enumerator::reset() {
  tarch::multicore::Lock lock( _semaphore );
  _activeNumbers.clear();
  _lastNumberHandedOut = _min-1;
}


int tarch::Enumerator::size() const {
  return _activeNumbers.size();
}


int tarch::Enumerator::getNumber() {
  tarch::multicore::Lock lock( _semaphore );

  int result = NoNumber;

  if ( size()<_max-_min ) {
    do {
      _lastNumberHandedOut = _lastNumberHandedOut+1<_max ? _lastNumberHandedOut+1 : _min;
    } while (_activeNumbers.count(_lastNumberHandedOut) > 0);

    _activeNumbers.insert(_lastNumberHandedOut);
    result = _lastNumberHandedOut;
  }

  return result;
}


void tarch::Enumerator::releaseNumber( int number ) {
  assertion1(number >= 0, number);
  tarch::multicore::Lock lock( _semaphore );

  assertion2(number==NoNumber or _activeNumbers.count(number)==1, number, _activeNumbers.count(number));

  if (number==NoNumber) {
    assertionEquals(_activeNumbers.count(number), 0);
  }
  else {
    assertionEquals(_activeNumbers.count(number), 1);
    _activeNumbers.erase(number);
    if (number>=_lastNumberHandedOut) {
      _lastNumberHandedOut = _min + (_lastNumberHandedOut-_min)/2;
    }
  }
}


std::string tarch::Enumerator::toString() const {
  return "(size=" + std::to_string( size() ) + ")";
}
