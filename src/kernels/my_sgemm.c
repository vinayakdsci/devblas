#include "devblas/c_api/blas.h"

void my_sgemm(const float *A, const float *B, float *C, 
               devblas_gemm_config_t *config) {

    int M = config->M, N = config->N, K = config->K;
    int lda = config->lda, ldb = config->ldb, ldc = config->ldc;

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            C[i*ldc + j] = 0;
        }
    }
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < K; k++) {
                C[i*ldc + j] += A[i*lda + k] * B[k*ldb + j];
            }
        }
    }
}