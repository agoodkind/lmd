#ifndef LMD_GGML_CODEBOOKS_H
#define LMD_GGML_CODEBOOKS_H

#include <stddef.h>
#include <stdint.h>

// Indices come from the masked code bits in each IQ block.
uint64_t lmd_iq1s(size_t index);
uint64_t lmd_iq2xxs(size_t index);
uint64_t lmd_iq2xs(size_t index);
uint64_t lmd_iq2s(size_t index);
uint32_t lmd_iq3xxs(size_t index);
uint32_t lmd_iq3s(size_t index);
float lmd_iq4(size_t index);
float lmd_fp4(size_t index);

#endif
