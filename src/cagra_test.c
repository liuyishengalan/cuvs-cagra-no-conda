// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <cuvs/core/c_api.h>
#include <cuvs/neighbors/cagra.h>
#include <dlpack/dlpack.h>

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEFAULT_FILE_BASE_LIMIT 1000000
#define DEFAULT_FILE_QUERY_LIMIT 100
#define DEFAULT_TOP_K 10

struct options {
  const char* base_path;
  const char* query_path;
  const char* groundtruth_path;
  uint64_t base_limit;
  uint64_t query_limit;
  uint32_t top_k;
};

struct matrix {
  float* values;
  uint64_t rows;
  uint32_t dims;
  uint64_t file_rows;
};

struct groundtruth {
  uint32_t* ids;
  uint64_t rows;
  uint32_t width;
};

static void check_cuda(cudaError_t status, const char* expression, const char* file, int line)
{
  if (status != cudaSuccess) {
    fprintf(stderr, "CUDA failure at %s:%d: %s: %s\n", file, line, expression,
            cudaGetErrorString(status));
    exit(EXIT_FAILURE);
  }
}

static void check_cuvs(cuvsError_t status, const char* expression, const char* file, int line)
{
  if (status != CUVS_SUCCESS) {
    fprintf(stderr, "cuVS failure at %s:%d: %s: %s\n", file, line, expression,
            cuvsGetLastErrorText());
    exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(call) check_cuda((call), #call, __FILE__, __LINE__)
#define CUVS_CHECK(call) check_cuvs((call), #call, __FILE__, __LINE__)

static void usage(const char* program)
{
  fprintf(stderr,
          "Usage:\n"
          "  %s [options]\n\n"
          "Options:\n"
          "  --base FILE          fbin base dataset\n"
          "  --queries FILE       fbin query dataset\n"
          "  --groundtruth FILE   ibin ground truth\n"
          "  --base-limit N       rows to read; 0 means all (default: %d)\n"
          "  --query-limit N      queries to read; 0 means all (default: %d)\n"
          "  --top-k N            neighbors per query (default: %d)\n",
          program, DEFAULT_FILE_BASE_LIMIT, DEFAULT_FILE_QUERY_LIMIT, DEFAULT_TOP_K);
}

static uint64_t parse_u64(const char* text, const char* option)
{
  char* end = NULL;
  errno = 0;
  unsigned long long value = strtoull(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0') {
    fprintf(stderr, "Invalid value for %s: %s\n", option, text);
    exit(EXIT_FAILURE);
  }
  return (uint64_t)value;
}

static struct options parse_options(int argc, char** argv)
{
  struct options result = {NULL, NULL, NULL, DEFAULT_FILE_BASE_LIMIT,
                           DEFAULT_FILE_QUERY_LIMIT, DEFAULT_TOP_K};
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--help") == 0) {
      usage(argv[0]);
      exit(EXIT_SUCCESS);
    }
    if (i + 1 >= argc) {
      usage(argv[0]);
      exit(EXIT_FAILURE);
    }
    const char* value = argv[++i];
    if (strcmp(argv[i - 1], "--base") == 0) result.base_path = value;
    else if (strcmp(argv[i - 1], "--queries") == 0) result.query_path = value;
    else if (strcmp(argv[i - 1], "--groundtruth") == 0) result.groundtruth_path = value;
    else if (strcmp(argv[i - 1], "--base-limit") == 0) result.base_limit = parse_u64(value, "--base-limit");
    else if (strcmp(argv[i - 1], "--query-limit") == 0) result.query_limit = parse_u64(value, "--query-limit");
    else if (strcmp(argv[i - 1], "--top-k") == 0) {
      uint64_t top_k = parse_u64(value, "--top-k");
      if (top_k == 0 || top_k > UINT32_MAX) {
        fprintf(stderr, "--top-k must be between 1 and %u\n", UINT32_MAX);
        exit(EXIT_FAILURE);
      }
      result.top_k = (uint32_t)top_k;
    } else {
      fprintf(stderr, "Unknown option: %s\n", argv[i - 1]);
      usage(argv[0]);
      exit(EXIT_FAILURE);
    }
  }
  if (result.base_path == NULL || result.query_path == NULL) {
    fprintf(stderr,
            "Dataset paths are required. Please provide both --base FILE and "
            "--queries FILE.\n\n");
    usage(argv[0]);
    exit(EXIT_FAILURE);
  }
  return result;
}

static void read_exact(FILE* input, void* output, size_t size, size_t count, const char* path)
{
  if (fread(output, size, count, input) != count) {
    fprintf(stderr, "Short read or invalid file: %s\n", path);
    exit(EXIT_FAILURE);
  }
}

static struct matrix read_fbin(const char* path, uint64_t limit)
{
  FILE* input = fopen(path, "rb");
  if (input == NULL) {
    fprintf(stderr, "Cannot open %s: %s\n", path, strerror(errno));
    exit(EXIT_FAILURE);
  }
  uint32_t header[2];
  read_exact(input, header, sizeof(header[0]), 2, path);
  if (header[0] == 0 || header[1] == 0) {
    fprintf(stderr, "Invalid fbin shape in %s: %u x %u\n", path, header[0], header[1]);
    exit(EXIT_FAILURE);
  }
  uint64_t rows = header[0];
  if (limit != 0 && rows > limit) rows = limit;
  if (rows > SIZE_MAX / header[1] || rows * header[1] > SIZE_MAX / sizeof(float)) {
    fprintf(stderr, "fbin allocation is too large: %s\n", path);
    exit(EXIT_FAILURE);
  }
  float* values = malloc((size_t)rows * header[1] * sizeof(*values));
  if (values == NULL) {
    fprintf(stderr, "Cannot allocate data for %s (%llu x %u)\n", path,
            (unsigned long long)rows, header[1]);
    exit(EXIT_FAILURE);
  }
  read_exact(input, values, sizeof(*values), (size_t)rows * header[1], path);
  fclose(input);
  struct matrix result = {values, rows, header[1], header[0]};
  return result;
}

static struct groundtruth read_ibin(const char* path, uint64_t row_limit)
{
  FILE* input = fopen(path, "rb");
  if (input == NULL) {
    fprintf(stderr, "Cannot open %s: %s\n", path, strerror(errno));
    exit(EXIT_FAILURE);
  }
  uint32_t header[2];
  read_exact(input, header, sizeof(header[0]), 2, path);
  uint64_t rows = header[0];
  if (row_limit != 0 && rows > row_limit) rows = row_limit;
  uint32_t* ids = malloc((size_t)rows * header[1] * sizeof(*ids));
  if (ids == NULL) {
    fprintf(stderr, "Cannot allocate ground truth from %s\n", path);
    exit(EXIT_FAILURE);
  }
  read_exact(input, ids, sizeof(*ids), (size_t)rows * header[1], path);
  fclose(input);
  struct groundtruth result = {ids, rows, header[1]};
  return result;
}

static DLManagedTensor make_tensor(void* data,
                                   DLDeviceType device_type,
                                   DLDataTypeCode dtype_code,
                                   uint8_t dtype_bits,
                                   int64_t* shape)
{
  DLManagedTensor tensor;
  memset(&tensor, 0, sizeof(tensor));
  tensor.dl_tensor.data = data;
  tensor.dl_tensor.device.device_type = device_type;
  tensor.dl_tensor.device.device_id = 0;
  tensor.dl_tensor.ndim = 2;
  tensor.dl_tensor.dtype.code = (uint8_t)dtype_code;
  tensor.dl_tensor.dtype.bits = dtype_bits;
  tensor.dl_tensor.dtype.lanes = 1;
  tensor.dl_tensor.shape = shape;
  return tensor;
}

static int validate_results(const struct options* options,
                            const struct matrix* dataset,
                            const struct matrix* queries,
                            const uint32_t* neighbors,
                            const float* distances,
                            const struct groundtruth* truth)
{
  int failures = 0;
  for (uint64_t query = 0; query < queries->rows; ++query) {
    for (uint32_t k = 0; k < options->top_k; ++k) {
      size_t offset = (size_t)query * options->top_k + k;
      if (neighbors[offset] >= dataset->rows || !isfinite(distances[offset]) ||
          distances[offset] < -1e-4f) {
        fprintf(stderr, "Invalid result at query %llu, rank %u: id=%u distance=%.8g\n",
                (unsigned long long)query, k, neighbors[offset], distances[offset]);
        ++failures;
      }
    }
  }

  if (truth != NULL) {
    uint32_t truth_k = truth->width < options->top_k ? truth->width : options->top_k;
    uint64_t hits = 0;
    uint64_t eligible = 0;
    for (uint64_t query = 0; query < queries->rows; ++query) {
      for (uint32_t expected_rank = 0; expected_rank < truth_k; ++expected_rank) {
        uint32_t expected = truth->ids[(size_t)query * truth->width + expected_rank];
        if (expected >= dataset->rows) continue;
        ++eligible;
        for (uint32_t actual_rank = 0; actual_rank < options->top_k; ++actual_rank) {
          if (neighbors[(size_t)query * options->top_k + actual_rank] == expected) {
            ++hits;
            break;
          }
        }
      }
    }
    double recall = eligible == 0 ? 0.0 : (double)hits / (double)eligible;
    printf("Ground-truth recall@%u: %.4f (%llu/%llu eligible neighbors; base-file prefix %.2f%%)\n",
           options->top_k, recall, (unsigned long long)hits, (unsigned long long)eligible,
           100.0 * (double)dataset->rows / (double)dataset->file_rows);
    if (eligible == 0) {
      printf("Note: no ground-truth IDs fall inside the limited base prefix; use a larger "
             "--base-limit for meaningful recall.\n");
    }
  }
  return failures;
}

int main(int argc, char** argv)
{
  struct options options = parse_options(argc, argv);
  struct matrix dataset = {0};
  struct matrix queries = {0};
  struct groundtruth truth = {0};
  struct groundtruth* truth_ptr = NULL;
  dataset = read_fbin(options.base_path, options.base_limit);
  queries = read_fbin(options.query_path, options.query_limit);
  if (dataset.dims != queries.dims) {
    fprintf(stderr, "Dimension mismatch: base=%u, queries=%u\n", dataset.dims, queries.dims);
    return EXIT_FAILURE;
  }
  if (options.groundtruth_path != NULL) {
    truth = read_ibin(options.groundtruth_path, queries.rows);
    if (truth.rows < queries.rows) {
      fprintf(stderr, "Ground truth has fewer rows than the selected queries\n");
      return EXIT_FAILURE;
    }
    truth_ptr = &truth;
  }
  printf("Loaded base: %llu/%llu x %u from %s\n",
         (unsigned long long)dataset.rows, (unsigned long long)dataset.file_rows,
         dataset.dims, options.base_path);
  printf("Loaded queries: %llu/%llu x %u from %s\n",
         (unsigned long long)queries.rows, (unsigned long long)queries.file_rows,
         queries.dims, options.query_path);
  if (options.top_k > dataset.rows) {
    fprintf(stderr, "top-k (%u) exceeds selected base rows (%llu)\n", options.top_k,
            (unsigned long long)dataset.rows);
    return EXIT_FAILURE;
  }

  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (device_count < 1) {
    fprintf(stderr, "No CUDA device is available\n");
    return EXIT_FAILURE;
  }
  struct cudaDeviceProp properties;
  CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
  printf("GPU: %s (compute capability %d.%d)\n", properties.name, properties.major,
         properties.minor);
  if (properties.major < 8) {
    fprintf(stderr, "CAGRA requires compute capability >= 8.0\n");
    return EXIT_FAILURE;
  }

  cuvsResources_t resources;
  cuvsCagraIndexParams_t index_params;
  cuvsCagraSearchParams_t search_params;
  cuvsCagraIndex_t index;
  CUVS_CHECK(cuvsResourcesCreate(&resources));
  CUVS_CHECK(cuvsCagraIndexParamsCreate(&index_params));
  CUVS_CHECK(cuvsCagraSearchParamsCreate(&search_params));
  CUVS_CHECK(cuvsCagraIndexCreate(&index));

  int64_t dataset_shape[2] = {(int64_t)dataset.rows, dataset.dims};
  DLManagedTensor dataset_tensor =
    make_tensor(dataset.values, kDLCPU, kDLFloat, 32, dataset_shape);
  printf("Building CAGRA index for %llu vectors of dimension %u...\n",
         (unsigned long long)dataset.rows, dataset.dims);
  CUVS_CHECK(cuvsCagraBuild(resources, index_params, &dataset_tensor, index));

  size_t query_elements = (size_t)queries.rows * queries.dims;
  size_t result_elements = (size_t)queries.rows * options.top_k;
  float* queries_device = NULL;
  uint32_t* neighbors_device = NULL;
  float* distances_device = NULL;
  uint32_t* neighbors_host = malloc(result_elements * sizeof(*neighbors_host));
  float* distances_host = malloc(result_elements * sizeof(*distances_host));
  if (neighbors_host == NULL || distances_host == NULL) {
    fprintf(stderr, "Result allocation failed\n");
    return EXIT_FAILURE;
  }
  CUVS_CHECK(cuvsRMMAlloc(resources, (void**)&queries_device,
                          query_elements * sizeof(*queries_device)));
  CUVS_CHECK(cuvsRMMAlloc(resources, (void**)&neighbors_device,
                          result_elements * sizeof(*neighbors_device)));
  CUVS_CHECK(cuvsRMMAlloc(resources, (void**)&distances_device,
                          result_elements * sizeof(*distances_device)));
  CUDA_CHECK(cudaMemcpy(queries_device, queries.values, query_elements * sizeof(*queries_device),
                        cudaMemcpyHostToDevice));

  int64_t queries_shape[2] = {(int64_t)queries.rows, queries.dims};
  int64_t results_shape[2] = {(int64_t)queries.rows, options.top_k};
  DLManagedTensor queries_tensor =
    make_tensor(queries_device, kDLCUDA, kDLFloat, 32, queries_shape);
  DLManagedTensor neighbors_tensor =
    make_tensor(neighbors_device, kDLCUDA, kDLUInt, 32, results_shape);
  DLManagedTensor distances_tensor =
    make_tensor(distances_device, kDLCUDA, kDLFloat, 32, results_shape);
  cuvsFilter filter = {.addr = (uintptr_t)NULL, .type = NO_FILTER};

  printf("Searching %llu queries (top-%u)...\n", (unsigned long long)queries.rows,
         options.top_k);
  CUVS_CHECK(cuvsCagraSearch(resources, search_params, index, &queries_tensor,
                             &neighbors_tensor, &distances_tensor, filter));
  CUDA_CHECK(cudaMemcpy(neighbors_host, neighbors_device,
                        result_elements * sizeof(*neighbors_host), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(distances_host, distances_device,
                        result_elements * sizeof(*distances_host), cudaMemcpyDeviceToHost));

  int failures = validate_results(&options, &dataset, &queries, neighbors_host, distances_host,
                                  truth_ptr);
  CUVS_CHECK(cuvsRMMFree(resources, distances_device,
                          result_elements * sizeof(*distances_device)));
  CUVS_CHECK(cuvsRMMFree(resources, neighbors_device,
                          result_elements * sizeof(*neighbors_device)));
  CUVS_CHECK(cuvsRMMFree(resources, queries_device,
                          query_elements * sizeof(*queries_device)));
  CUVS_CHECK(cuvsCagraIndexDestroy(index));
  CUVS_CHECK(cuvsCagraSearchParamsDestroy(search_params));
  CUVS_CHECK(cuvsCagraIndexParamsDestroy(index_params));
  CUVS_CHECK(cuvsResourcesDestroy(resources));

  free(distances_host);
  free(neighbors_host);
  free(truth.ids);
  free(queries.values);
  free(dataset.values);

  if (failures != 0) {
    fprintf(stderr, "FAIL: %d invalid search results\n", failures);
    return EXIT_FAILURE;
  }
  printf("PASS: CAGRA build/search succeeded without Conda\n");
  return EXIT_SUCCESS;
}
