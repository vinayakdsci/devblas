#include "devblas/c_api/blas.h"
#include <assert.h>
#include <stdio.h>
#include <math.h>

#define SQ (2048)

int main(void) {
    devblas_gemm_config_t config = {
        .layout = DEVBLAS_LAYOUT_ROW_MAJOR,
        .M = SQ,
        .N = SQ,
        .K = SQ,
        .lda = SQ + 8,
        .ldb = SQ + 8,
        .ldc = SQ + 8,
        .tileSize = 16,
    };

    // bench_igemm(tiled_igemm, "my_exp_kernel", 2, 5, &config);
    bench_sgemm(my_sgemm, "my_sgemm", 2, 5, &config);

    return 0;
}
