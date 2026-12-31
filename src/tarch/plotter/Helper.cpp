#include "Helper.h"

#include "tarch/logging/Log.h"

#include <algorithm>
#include <filesystem>
#include <iterator>
#include <system_error>
#include <vector>


namespace {
  tarch::logging::Log _log("tarch::plotter");


  /**
   * @return Number of leading entries of the directory which the path of the
   *   current directory ends with, i.e. which we have entered already. The
   *   longest match counts.
   */
  int enteredEntries(const std::filesystem::path& directory) {
    std::error_code             error;
    const std::filesystem::path currentDirectory = std::filesystem::current_path(error);
    if (error) {
      return 0;
    }

    const std::vector<std::filesystem::path> requested(directory.begin(), directory.end());
    const std::vector<std::filesystem::path> current(currentDirectory.begin(), currentDirectory.end());

    for (int entries = std::min(requested.size(), current.size()); entries > 0; entries--) {
      if (std::equal(requested.begin(), requested.begin() + entries, current.end() - entries)) {
        return entries;
      }
    }
    return 0;
  }
} // namespace


std::string tarch::plotter::prepareOutputFile(const std::string& fileName) {
  const std::filesystem::path file(fileName);
  std::filesystem::path       directory = file.parent_path();

  std::error_code error;
  if (directory.empty() or std::filesystem::is_directory(directory, error)) {
    return fileName;
  }

  std::string result = fileName;

  const std::filesystem::path normalised = (directory / "").lexically_normal().parent_path();
  const int                   entered    = enteredEntries(normalised);
  if (entered > 0) {
    std::filesystem::path remainder;
    auto                  entry = normalised.begin();
    std::advance(entry, entered);
    for (/**/; entry != normalised.end(); entry++) {
      remainder /= *entry;
    }

    result = (remainder / file.filename()).string();
    logWarning(
      "prepareOutputFile(...)",
      "directory "
        << directory.string() << " does not exist, but we are already within its leading part. Write " << result
        << " relative to the current directory"
    );

    directory = remainder;
    if (directory.empty() or std::filesystem::is_directory(directory, error)) {
      return result;
    }
  }

  std::filesystem::create_directories(directory, error);
  if (not std::filesystem::is_directory(directory)) {
    logError("prepareOutputFile(...)", "unable to create directory " << directory.string() << ": " << error.message());
  }
  return result;
}


std::string tarch::plotter::nameRelativeToIndexFile(const std::string& fileName, const std::string& indexFileName) {
  const std::filesystem::path directory = std::filesystem::absolute(indexFileName).parent_path();
  return std::filesystem::absolute(fileName).lexically_relative(directory).generic_string();
}
