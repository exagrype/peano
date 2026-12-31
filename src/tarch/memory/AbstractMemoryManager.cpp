#include "tarch/memory/AbstractMemoryManager.h"

bool tarch::memory::AbstractMemoryManager::isHost(
  [[maybe_unused]] DeviceType device
) {
  #if defined(GPUOffloadingSYCL)
  return false;
  #else
  return device == tarch::accelerator::Device::HostDevice;
  #endif
}
