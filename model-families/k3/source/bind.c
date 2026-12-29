#include "model-families/k3/source/k3_stage_args.h"
#include "model-families/k3/source/slice.h"

int32_t
K3StageSlice(
    const K3StageArgs *a)
{
  return K3LaunchSliceC(
      a);
}

int32_t
K3StageSlicePair(
    const K3StageArgs *a)
{
  return K3RunSlicePair(
      a);
}

int32_t
K3StageSliceHalf(
    const K3StageArgs *a)
{
  return K3RunSliceHalf(
      a);
}

int32_t
K3StageFold(
    const K3StageArgs *a)
{
  return K3FoldAcceptedC(
      a);
}
