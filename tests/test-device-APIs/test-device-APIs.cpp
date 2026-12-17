// Test: Test device APIs
// Copyright (c) 2024 University of Virginia
// This file is licensed under the MIT License.
// See the LICENSE file in the root of this repository for more details.

#include "libpimeval.h"
#include <array>
#include <iostream>
#include <cassert>
#include <cstdlib>
#include <cstdio>


void testDeviceAPIs(PimDeviceEnum deviceType)
{
  unsigned numRanks = 1;
  unsigned numBankPerRank = 2;
  unsigned numSubarrayPerBank = 16;
  unsigned numRows = 1024;
  unsigned numCols = 4096;
  unsigned bufferSize = numCols / 8;

  PimStatus status = deviceType == PIM_DEVICE_AIM ? pimCreateDevice(deviceType, numRanks, numBankPerRank, numSubarrayPerBank, numRows, numCols, bufferSize) : pimCreateDevice(deviceType, numRanks, numBankPerRank, numSubarrayPerBank, numRows, numCols);
  assert(status == PIM_OK);

  PimDeviceProperties deviceProp;
  status = pimGetDeviceProperties(&deviceProp);
  assert(status == PIM_OK);
  assert(deviceProp.deviceType == deviceType);
  assert(deviceProp.numRanks == numRanks);
  assert(deviceProp.numBankPerRank == numBankPerRank);
  assert(deviceProp.numSubarrayPerBank == numSubarrayPerBank);
  assert(deviceProp.numColPerSubarray == numCols);
  assert(deviceProp.numRowPerSubarray == numRows);

  std::cout << "Number of PIM units: " << deviceProp.numPIMCores << std::endl;

  // Special handling for functional simulation target
  if (deviceType == PIM_FUNCTIONAL) {
    assert(deviceProp.simTarget != PIM_FUNCTIONAL);
    assert(deviceProp.simTarget != PIM_DEVICE_NONE);
    deviceType = deviceProp.simTarget;
  } else {
    assert(deviceProp.simTarget == deviceType);
  }

  switch(deviceType) {
    case PIM_DEVICE_BITSIMD_V:
      assert(deviceProp.isHLayoutDevice == false);
      break;
    case PIM_DEVICE_FULCRUM:
      assert(deviceProp.isHLayoutDevice == true);
      break;
    case PIM_DEVICE_BANK_LEVEL:
      assert(deviceProp.isHLayoutDevice == true);
      break;
    default:
      break;
  }

  pimShowStats();
  pimDeleteDevice();
}

void testCopyDeviceToDeviceInvalidIds()
{
  PimStatus status = pimCreateDevice(PIM_FUNCTIONAL, 1, 2, 16, 1024, 4096);
  assert(status == PIM_OK);
  std::array<int32_t, 4> input{1, 2, 3, 4};
  std::array<int32_t, 4> result{};
  const PimObjId src = pimAlloc(PIM_ALLOC_AUTO, input.size(), PIM_INT32);
  const PimObjId dest = pimAllocAssociated(src, PIM_INT32);
  assert(src != -1 && dest != -1);
  status = pimCopyHostToDevice(input.data(), src);
  assert(status == PIM_OK);
  status = pimCopyDeviceToDevice(src, dest);
  assert(status == PIM_OK);
  const PimObjId narrowDest = pimAllocAssociated(src, PIM_INT8);
  assert(narrowDest != -1);
  status = pimCopyDeviceToDevice(src, narrowDest);
  assert(status == PIM_ERROR);
  status = pimFree(narrowDest);
  assert(status == PIM_OK);
  status = pimCopyDeviceToDevice(src, -1);
  assert(status == PIM_ERROR);
  status = pimFree(src);
  assert(status == PIM_OK);
  status = pimCopyDeviceToDevice(src, dest);
  assert(status == PIM_ERROR);
  status = pimCopyDeviceToDevice(-1, dest);
  assert(status == PIM_ERROR);
  status = pimCopyDeviceToHost(dest, result.data());
  assert(status == PIM_OK);
  assert(result == input);
  status = pimFree(dest);
  assert(status == PIM_OK);
  pimDeleteDevice();
}

int main()
{
  std::cout << "PIM Regression Test: Device Related APIs" << std::endl;

  testDeviceAPIs(PIM_DEVICE_BITSIMD_V);
  testDeviceAPIs(PIM_DEVICE_FULCRUM);
  testDeviceAPIs(PIM_DEVICE_BANK_LEVEL);
  testDeviceAPIs(PIM_FUNCTIONAL);
  testDeviceAPIs(PIM_DEVICE_AQUABOLT);
  testDeviceAPIs(PIM_DEVICE_AIM);
  testCopyDeviceToDeviceInvalidIds();

  std::cout << "PIM Regression Test: Device Related APIs Passed!" << std::endl;

  return 0;
}

