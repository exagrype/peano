#include "SnapshotFileName.h"

#include "tarch/mpi/Rank.h"

#include <sstream>


std::string tarch::plotter::snapshotFileName(
  const std::string& base,
  int                counter
) {
  std::ostringstream result;
  result << base << "-" << counter;
  if (tarch::mpi::Rank::getInstance().getNumberOfRanks() > 1) {
    result << "-rank-" << tarch::mpi::Rank::getInstance().getRank();
  }
  return result.str();
}
