#ifndef GEMMA4_PREF_HELPERS_H
#define GEMMA4_PREF_HELPERS_H

static inline uint32_t GemmaPrefQWarps(uint32_t hd, uint32_t rows, uint32_t mult, uint32_t big_qw, uint32_t mps)
{
	const uint32_t pref_sms = mps > 64u ? 64u : mps;
	const uint32_t half_qw = big_qw > 1u ? (big_qw / 2u) : 1u;
	if ( hd == 256u && rows >= 64u && ((rows + 63u) / 64u) * mult >= pref_sms ) {
		return 4u;
	}
	if ( half_qw < big_qw && ((rows + big_qw * 16u - 1u) / (big_qw * 16u)) * mult < pref_sms ) {
		return half_qw;
	}
	return big_qw;
}

#endif
