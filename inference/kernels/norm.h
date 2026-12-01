#pragma once

#include <stdint.h>
#include "inference/kernels/norm_skl2.h"
#include "inference/kernels/formats/bf16.h"

#define LM_RMS_NORM_STAGED 32u
#define LM_MOE_FINALIZE_ADD_ELEMENTS 8u
