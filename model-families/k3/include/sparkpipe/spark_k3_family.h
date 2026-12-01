#pragma once

#include <stdint.h>

#include "model-families/k3/source/config.h"

#define K3_COLLECTIVE_MLA_QUERY 4u
#define K3_COLLECTIVE_MLA_PARTIALS 5u
#define K3_COLLECTIVE_MLA_DOWN 6u
#define K3_COLLECTIVE_MLA_KEYS 7u
#define K3_COLLECTIVE_MLA_MHA_QUERY 8u
#define K3_COLLECTIVE_MLA_MHA_PARTIALS 9u
#define K3_COLLECTIVE_MLA_INDEX 10u
#define K3_COLLECTIVE_MLA_SELECTED 11u
#define K3_COLLECTIVE_FINISH 0x100u
#define K3_COLLECTIVE_BEGIN 0x200u
#define K3_COLLECTIVE_ROWS 0x400u

typedef enum K3Stream
{
	K3_STREAM_MAIN = 0u,
	K3_STREAM_A = 1u,
	K3_STREAM_B = 2u,
	K3_STREAM_NONE = 3u
} K3Stream;

typedef enum K3Lane
{
	K3_LANE_A = 0u,
	K3_LANE_B = 1u
} K3Lane;

typedef enum K3AttnResSite
{
	K3_ATTNRES_ATTENTION = 0u,
	K3_ATTNRES_MLP = 1u,
	K3_ATTNRES_OUT = 2u
} K3AttnResSite;
