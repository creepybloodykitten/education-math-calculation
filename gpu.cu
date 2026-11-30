#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "laplace_common.hpp"

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error (%s:%d): %s\n",                 \
                         __FILE__, __LINE__, cudaGetErrorString(err));       \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

// Атомарный максимум для неотрицательных чисел double (fabs >= 0).
// Для неотрицательных IEEE-754 double порядок битов как uint64 совпадает с числовым.
__device__ inline void atomicMaxNonNegDouble(unsigned long long* addr, double val) {

    if (val > 0.0) 
    {
        atomicMax(addr, __double_as_longlong(val)); //встроенная операция CUDA, которая позволяет последовательно потокам из разных блоков обращаться к памяти addr, и сравнивает val с текущим в addr и записывает большее значение
    }
}


// Метод 1: Ядро вызывается из CPU на каждой итерации
__global__ void jacobi_iter_kernel(const double* __restrict__ u, //__restrict__ - данные не пересекаются
                                   double* __restrict__ v,
                                   int N,
                                   unsigned long long* d_diff_ull) {

    const int j = blockIdx.x * blockDim.x + threadIdx.x; // x
    const int i = blockIdx.y * blockDim.y + threadIdx.y; // y
    const int tid = threadIdx.y * blockDim.x + threadIdx.x; // id потока в блоке(умножаем кол-во строк на кол-во элемнтов = переход к нужной строке и сдвиг по строке координатой x)

    double local_diff = 0.0;
    if (i >= 1 && i < N - 1 && j >= 1 && j < N - 1) //пропуск граничных постоянных значений по бокам комнаты для них diff = 0 значение матрицы не меняется
    {
        const int idx = i * N + j;
        const double val = 0.25 * (u[(i - 1) * N + j] + u[(i + 1) * N + j]
                                 + u[i * N + j - 1] + u[i * N + j + 1]);
        v[idx] = val;
        local_diff = fabs(val - u[idx]);
    }

    // Редукция максимума внутри блока 16x16 = 256 потоков хранит здесь local_diff
    __shared__ double sdata[256]; 

    sdata[tid] = local_diff;
    __syncthreads();

    // цикл в котором каждый раз одна половина сравнивается с другой и происходит отсечение ее
    // в конечном итоге максимум всего блока оказывается в sdata[0]
    for (int s = 128; s > 0; s >>= 1) //сдвиг на 1 бит целочисленное деление на 2 
    {
        if (tid < s) //первая половина потоков сравнивает значение и перезаписывает
        {
            sdata[tid] = fmax(sdata[tid], sdata[tid + s]);
        }
        __syncthreads(); // перед следующим раундом сравнений стоит подождать окончания всех сравнений на пред шаге
    }

    if (tid == 0) { // только этот один поток из 256 с самым большим diff вызывает сравнение с уже записанными diff для выбора максимального
        atomicMaxNonNegDouble(d_diff_ull, sdata[0]);
    }
}

double laplace_cuda_iter(std::vector<double>& u, std::vector<double>& v,
                         const lab6::Config& cfg, int& iters) {
    const int N = cfg.N;
    const std::size_t bytes = static_cast<std::size_t>(N) * N * sizeof(double);

    double* d_u = nullptr;
    double* d_v = nullptr;
    unsigned long long* d_diff_ull = nullptr;

    CUDA_CHECK(cudaMalloc(&d_u, bytes));
    CUDA_CHECK(cudaMalloc(&d_v, bytes));
    CUDA_CHECK(cudaMalloc(&d_diff_ull, sizeof(unsigned long long)));

    // копируем изначальные данные
    CUDA_CHECK(cudaMemcpy(d_u, u.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, v.data(), bytes, cudaMemcpyHostToDevice));

    const dim3 block(16, 16);
    const dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);

    double diff = 0.0;
    for (int it = 0; it < cfg.max_iters; ++it) // основной цикл где каждая итерация будет расспараллеливаться
    {
        CUDA_CHECK(cudaMemsetAsync(d_diff_ull, 0, sizeof(unsigned long long))); // cudaMemsetAsync - 

        jacobi_iter_kernel<<<grid, block>>>(d_u, d_v, N, d_diff_ull); // Запуск CUDA ядра

        unsigned long long diff_ull = 0ULL;
        CUDA_CHECK(cudaMemcpy(&diff_ull, d_diff_ull, sizeof(unsigned long long), cudaMemcpyDeviceToHost)); //передача-чтение значение diff для сравнения 
        std::memcpy(&diff, &diff_ull, sizeof(double)); // из unsignedlonglong в double

        std::swap(d_u, d_v); // массивы в VRAM остаются на своих местах но меняем адреса  для следующего запуска
        iters = it + 1;
        if (diff < cfg.eps) break;
    }

    // забирает данные с GPU именно по текущему адресу d_u — то есть всегда из буфера с последним результатом
    CUDA_CHECK(cudaMemcpy(u.data(), d_u, bytes, cudaMemcpyDeviceToHost)); // копируем результат вычислений на Host

    // освобождаем VRAM память на GPU
    CUDA_CHECK(cudaFree(d_diff_ull));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_u));

    return diff;
}



///////////////////////////////////////////////////////////////////////////



// Метод 2: Ядро вызывается один раз, проверка остановки без выхода на хост
__global__ void jacobi_single_kernel(double* u, double* v, int N,
                                     int max_iters, double eps,
                                     unsigned long long* d_diff_ull,
                                     int* d_iters, double* d_final_diff) {

    cooperative_groups::grid_group grid = cooperative_groups::this_grid();

    //в данном методе 1D размерность потому что 
    const int tid_in_block = threadIdx.x; //номер потока внутри блока
    const int global_tid = blockIdx.x * blockDim.x + threadIdx.x; // номер потока во всей сетке
    const int stride = gridDim.x * blockDim.x; // кол-во блоков * кол-во потоков в блоке = общее кол-во потоков 
    const int inner_n = N - 2; // ширина внутренней области без граничных значений
    const int total_inner = inner_n * inner_n; // ко-во клеток которые нужно обойти

    __shared__ double sdata[256];

    // локальные указатели у каждого потока
    double* cur_u = u; // откуда читать
    double* cur_v = v; // куда писать

    for (int it = 0; it < max_iters; ++it) // по итерациям
    {
        const int slot = it & 1; // четность берем по послденему биту который каждый раз меняется
        const int next_slot = (it + 1) & 1;

        
        double local_diff = 0.0;
        for (int idx = global_tid; idx < total_inner; idx += stride) // за один проход обрабатывается кол-во элементов равное кол-ву потоков, никакой поток не простаивает
        {
            const int i = 1 + idx / inner_n;
            const int j = 1 + idx % inner_n;
            const int pos = i * N + j;
            const double val = 0.25 * (cur_u[(i - 1) * N + j] + cur_u[(i + 1) * N + j]
                                     + cur_u[pos - 1] + cur_u[pos + 1]);
            cur_v[pos] = val;
            local_diff = fmax(local_diff, fabs(val - cur_u[pos]));
        }

        // Редукция
        sdata[tid_in_block] = local_diff;
        __syncthreads();

        for (int s = 128; s > 0; s >>= 1) {
            if (tid_in_block < s) {
                sdata[tid_in_block] = fmax(sdata[tid_in_block], sdata[tid_in_block + s]);
            }
            __syncthreads();
        }
        if (tid_in_block == 0) {
            atomicMaxNonNegDouble(&d_diff_ull[slot], sdata[0]);
        }

        //  все блоки закончили запись cur_v и d_diff_ull[slot]
        grid.sync();

        // 3. Все потоки читают общий diff и меняют указатели местами
        const double diff = __longlong_as_double(d_diff_ull[slot]); // перевод обратно в double 
        double* tmp = cur_u;
        cur_u = cur_v;
        cur_v = tmp;

        if (diff < eps || it + 1 == max_iters) // правило остановки
        {
            if (global_tid == 0) // только один поток записывает данные
            {
                *d_iters = it + 1;
                *d_final_diff = diff;
            }
            break;
        }

        // Обнуляем слот для следующей итерации и ставим второй барьер перед её началом
        if (global_tid == 0) {
            d_diff_ull[next_slot] = 0ULL;
        }
        //т.е чтобы просто убрать лишний вызов синхронизации grid.sync(); когда все прочтут diff чередуем слоты записи diff и типа пока читаем первый очищаем второй и всем нормально
        grid.sync();
    }
}

double laplace_cuda_single(std::vector<double>& u, std::vector<double>& v,
                           const lab6::Config& cfg, int& iters) {

    const int N = cfg.N;

    const std::size_t bytes = static_cast<std::size_t>(N) * N * sizeof(double);

    double* d_u = nullptr;
    double* d_v = nullptr;
    unsigned long long* d_diff_ull = nullptr;
    int* d_iters = nullptr;
    double* d_final_diff = nullptr;

    CUDA_CHECK(cudaMalloc(&d_u, bytes));
    CUDA_CHECK(cudaMalloc(&d_v, bytes));
    CUDA_CHECK(cudaMalloc(&d_diff_ull, 2 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_iters, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_final_diff, sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_u, u.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, v.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_diff_ull, 0, 2 * sizeof(unsigned long long))); // первоначальная инициализация

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    const int blockSize = 256; // размер блока 

    // сколько блоков по 256 влезают в SM
    int maxBlocksPerSM = 0; 
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxBlocksPerSM, jacobi_single_kernel, blockSize, 0));

    const int total_inner = (N - 2) * (N - 2);
    const int needed_blocks = (total_inner + blockSize - 1) / blockSize;
    const int gridSize = std::min(maxBlocksPerSM * prop.multiProcessorCount, needed_blocks); // maxBlocksPerSM * prop.multiProcessorCount — это максимум блоков, которые могут жить на GPU

    int max_iters = cfg.max_iters;
    double eps = cfg.eps;
    int n_arg = N;

    void* kernel_args[] = {
        &d_u, &d_v, &n_arg, &max_iters, &eps, &d_diff_ull, &d_iters, &d_final_diff
    };

    // cudaLaunchCooperativeKernel - запускает ядро с гарантией одновременного нахождения всех его блоков на мультипроцессорах GPU, что позволяет синхронизировать потоки всей сетки
    CUDA_CHECK(cudaLaunchCooperativeKernel(
        reinterpret_cast<void*>(jacobi_single_kernel),
        dim3(gridSize), dim3(blockSize), kernel_args));

    CUDA_CHECK(cudaDeviceSynchronize());

    double diff = 0.0;
    CUDA_CHECK(cudaMemcpy(&iters, d_iters, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&diff, d_final_diff, sizeof(double), cudaMemcpyDeviceToHost));

    double* d_result = (iters % 2 == 1) ? d_v : d_u; // по четности берем необходимый адрес
    CUDA_CHECK(cudaMemcpy(u.data(), d_result, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_final_diff));
    CUDA_CHECK(cudaFree(d_iters));
    CUDA_CHECK(cudaFree(d_diff_ull));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_u));
    return diff;
}

struct GpuAlgoEntry {
    std::string name;
    lab6::SolverFn fn;
};

int main() {
    lab6::Config cfg;
    cfg.eps = 0.001;
    cfg.max_iters = 10000;
    cfg.runs = 10;
    cfg.init_val = 100.0;
    cfg.p = 1;

    // Эталоны для N = 128 и 256 считаются один раз в памяти через seq
    auto make_ref = [&](int N) {
        lab6::Config rcfg = cfg;
        rcfg.N = N;
        std::vector<double> u, v;
        int it = 0;
        lab6::init_grid(u, v, N, rcfg.init_val);
        lab6::laplace_seq(u, v, rcfg, it);
        return u;
    };
    const std::vector<double> ref_128 = make_ref(128);
    const std::vector<double> ref_256 = make_ref(256);

    const std::vector<GpuAlgoEntry> algos = {
        {"gpu_iter", laplace_cuda_iter},
        {"gpu_single", laplace_cuda_single},
    };

    for (const auto& algo : algos) {
        cfg.algo = algo.name;
        for (int N : lab6::GPU_SIZES) {
            cfg.N = N;
            const std::vector<double>* ref = nullptr;
            if (N == 128) ref = &ref_128;
            if (N == 256) ref = &ref_256;

            lab6::run_experiment(cfg, algo.fn, ref);
        }
    }
    return 0;
}
