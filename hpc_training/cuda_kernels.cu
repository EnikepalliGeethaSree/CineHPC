// OPTIONAL GPU version of the explicit-ALS row solver (CUDA).
//
// STATUS: NOT part of the training pipeline and NOT compiled or run in this
// project's test environment (no NVIDIA GPU was available). The pipeline runs
// on CPUs (MPI + threads). This file is a self-contained reference for the GPU
// part of the HPC design and contains its own correctness self-test:
//
//   nvcc -O3 -o als_cuda hpc_training/cuda_kernels.cu
//   ./als_cuda            # solves random rows on GPU and CPU and compares them
//
// It solves the same problem as openmp_operations._solve_rows_numba: for every
// row r (a user, or an item) with ratings in CSR form,
//
//   (X^T X + lam * n_r * I) w = X^T y,   x_j = [factors_j, 1],
//   y_j = rating_j - mu - bias_j,        w = [factors_r, bias_r]
//
// Kernel 1 (build_normal_equations): one thread block per row; the threads of
//   the block split the (k+1)^2 entries of A and the k+1 entries of b.
// Kernel 2 (cholesky_solve): one thread per row; in-place Cholesky
//   factorisation of A followed by forward / back substitution.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                    cudaGetErrorString(err__), __FILE__, __LINE__);           \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

__global__ void build_normal_equations(const long long *indptr, const int *indices, const double *values,
                                       const double *fixed_factors, const double *fixed_bias,
                                       double mu, double lam, int k, int n_rows,
                                       double *A, double *b) {
    int row = blockIdx.x;
    if (row >= n_rows) return;
    int k1 = k + 1;
    long long start = indptr[row], end = indptr[row + 1];
    double n = (double)(end - start);
    double *A_row = A + (size_t)row * k1 * k1;
    double *b_row = b + (size_t)row * k1;

    for (int e = threadIdx.x; e < k1 * k1; e += blockDim.x) {
        int p = e / k1, q = e % k1;
        double acc = 0.0;
        for (long long j = start; j < end; ++j) {
            int c = indices[j];
            double xp = (p < k) ? fixed_factors[(size_t)c * k + p] : 1.0;
            double xq = (q < k) ? fixed_factors[(size_t)c * k + q] : 1.0;
            acc += xp * xq;
        }
        if (p == q) acc += lam * n;
        A_row[e] = acc;
    }
    for (int p = threadIdx.x; p < k1; p += blockDim.x) {
        double acc = 0.0;
        for (long long j = start; j < end; ++j) {
            int c = indices[j];
            double xp = (p < k) ? fixed_factors[(size_t)c * k + p] : 1.0;
            acc += xp * (values[j] - mu - fixed_bias[c]);
        }
        b_row[p] = acc;
    }
}

__global__ void cholesky_solve(double *A, double *b, int k1, int n_rows, const long long *indptr) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;
    double *a = A + (size_t)row * k1 * k1;
    double *x = b + (size_t)row * k1;
    if (indptr[row + 1] == indptr[row]) {          // no ratings -> zero parameters
        for (int i = 0; i < k1; ++i) x[i] = 0.0;
        return;
    }
    // A = L L^T, L stored in the lower triangle
    for (int j = 0; j < k1; ++j) {
        double s = a[j * k1 + j];
        for (int m = 0; m < j; ++m) s -= a[j * k1 + m] * a[j * k1 + m];
        double d = sqrt(s);
        a[j * k1 + j] = d;
        for (int i = j + 1; i < k1; ++i) {
            double t = a[i * k1 + j];
            for (int m = 0; m < j; ++m) t -= a[i * k1 + m] * a[j * k1 + m];
            a[i * k1 + j] = t / d;
        }
    }
    for (int i = 0; i < k1; ++i) {                 // L z = b
        double t = x[i];
        for (int m = 0; m < i; ++m) t -= a[i * k1 + m] * x[m];
        x[i] = t / a[i * k1 + i];
    }
    for (int i = k1 - 1; i >= 0; --i) {            // L^T w = z
        double t = x[i];
        for (int m = i + 1; m < k1; ++m) t -= a[m * k1 + i] * x[m];
        x[i] = t / a[i * k1 + i];
    }
}

// Host wrapper: solves all rows, writes [factors | bias] into out (n_rows x (k+1)).
void als_solve_rows_cuda(const std::vector<long long> &indptr, const std::vector<int> &indices,
                         const std::vector<double> &values, const std::vector<double> &fixed_factors,
                         const std::vector<double> &fixed_bias, double mu, double lam, int k,
                         std::vector<double> &out) {
    int n_rows = (int)indptr.size() - 1, k1 = k + 1;
    long long *d_indptr; int *d_indices; double *d_values, *d_ff, *d_fb, *d_A, *d_b;
    CUDA_CHECK(cudaMalloc(&d_indptr, indptr.size() * sizeof(long long)));
    CUDA_CHECK(cudaMalloc(&d_indices, std::max<size_t>(indices.size(), 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_values, std::max<size_t>(values.size(), 1) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_ff, fixed_factors.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_fb, fixed_bias.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_A, (size_t)n_rows * k1 * k1 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_b, (size_t)n_rows * k1 * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_indptr, indptr.data(), indptr.size() * sizeof(long long), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_indices, indices.data(), indices.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_values, values.data(), values.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ff, fixed_factors.data(), fixed_factors.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fb, fixed_bias.data(), fixed_bias.size() * sizeof(double), cudaMemcpyHostToDevice));

    build_normal_equations<<<n_rows, 128>>>(d_indptr, d_indices, d_values, d_ff, d_fb, mu, lam, k, n_rows, d_A, d_b);
    CUDA_CHECK(cudaGetLastError());
    cholesky_solve<<<(n_rows + 63) / 64, 64>>>(d_A, d_b, k1, n_rows, d_indptr);
    CUDA_CHECK(cudaGetLastError());

    out.resize((size_t)n_rows * k1);
    CUDA_CHECK(cudaMemcpy(out.data(), d_b, out.size() * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_indptr); cudaFree(d_indices); cudaFree(d_values); cudaFree(d_ff);
    cudaFree(d_fb); cudaFree(d_A); cudaFree(d_b);
}

// CPU reference (Gaussian elimination with partial pivoting) for the self-test.
static void cpu_solve_row(const std::vector<long long> &indptr, const std::vector<int> &indices,
                          const std::vector<double> &values, const std::vector<double> &ff,
                          const std::vector<double> &fb, double mu, double lam, int k, int row, double *w) {
    int k1 = k + 1;
    std::vector<double> A(k1 * k1, 0.0), b(k1, 0.0), x(k1);
    long long s = indptr[row], e = indptr[row + 1];
    if (s == e) { for (int i = 0; i < k1; ++i) w[i] = 0.0; return; }
    for (long long j = s; j < e; ++j) {
        int c = indices[j];
        for (int d = 0; d < k; ++d) x[d] = ff[(size_t)c * k + d];
        x[k] = 1.0;
        double y = values[j] - mu - fb[c];
        for (int p = 0; p < k1; ++p) { b[p] += x[p] * y; for (int q = 0; q < k1; ++q) A[p * k1 + q] += x[p] * x[q]; }
    }
    for (int p = 0; p < k1; ++p) A[p * k1 + p] += lam * (double)(e - s);
    for (int col = 0; col < k1; ++col) {
        int piv = col;
        for (int r = col + 1; r < k1; ++r) if (fabs(A[r * k1 + col]) > fabs(A[piv * k1 + col])) piv = r;
        for (int c2 = 0; c2 < k1; ++c2) std::swap(A[col * k1 + c2], A[piv * k1 + c2]);
        std::swap(b[col], b[piv]);
        for (int r = col + 1; r < k1; ++r) {
            double f = A[r * k1 + col] / A[col * k1 + col];
            for (int c2 = col; c2 < k1; ++c2) A[r * k1 + c2] -= f * A[col * k1 + c2];
            b[r] -= f * b[col];
        }
    }
    for (int r = k1 - 1; r >= 0; --r) {
        double t = b[r];
        for (int c2 = r + 1; c2 < k1; ++c2) t -= A[r * k1 + c2] * w[c2];
        w[r] = t / A[r * k1 + r];
    }
}

int main() {
    const int n_rows = 500, n_cols = 800, k = 32;
    const double mu = 3.5, lam = 0.1;
    srand(42);
    std::vector<long long> indptr(1, 0);
    std::vector<int> indices;
    std::vector<double> values;
    for (int r = 0; r < n_rows; ++r) {
        for (int c = 0; c < n_cols; ++c)
            if (rand() % 20 == 0) { indices.push_back(c); values.push_back(0.5 * (1 + rand() % 10)); }
        indptr.push_back((long long)indices.size());
    }
    std::vector<double> ff((size_t)n_cols * k), fb(n_cols);
    for (auto &v : ff) v = 0.2 * ((double)rand() / RAND_MAX - 0.5);
    for (auto &v : fb) v = 0.4 * ((double)rand() / RAND_MAX - 0.5);

    std::vector<double> gpu;
    als_solve_rows_cuda(indptr, indices, values, ff, fb, mu, lam, k, gpu);

    double max_err = 0.0;
    std::vector<double> w(k + 1);
    for (int r = 0; r < n_rows; ++r) {
        cpu_solve_row(indptr, indices, values, ff, fb, mu, lam, k, r, w.data());
        for (int i = 0; i <= k; ++i) max_err = fmax(max_err, fabs(w[i] - gpu[(size_t)r * (k + 1) + i]));
    }
    printf("rows=%d k=%d ratings=%zu  max |GPU - CPU| = %.3e  -> %s\n",
           n_rows, k, values.size(), max_err, max_err < 1e-8 ? "PASS" : "FAIL");
    return max_err < 1e-8 ? 0 : 1;
}
