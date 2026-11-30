#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace lab6 {

inline const std::vector<int> CPU_SIZES = {128, 256, 512, 1024};
inline const std::vector<int> GPU_SIZES = {128, 256, 1024, 2048, 4096};
inline const std::vector<int> THREADS_LIST = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16};

struct Config {
    std::string algo = "seq";     // Название алгоритма (seq, omp, mpi, gpu_iter, gpu_single)
    int N = 128;                  // Размер сетки N x N
    double eps = 0.001;           // Точность для критерия остановки
    int max_iters = 10000;        // Максимальное число итераций
    int runs = 10;                // Количество прогонов
    double init_val = 100.0;      // Температура на нижней границе
    int p = 1;                    // Число потоков / процессов
    bool save_init_bmp = false;   // Сохранять ли init_<N>.bmp
    bool save_final_bmp = false;  // Сохранять ли final_<N>.bmp
};

struct RunResult {
    int iters = 0;
    double final_diff = 0.0;
    double mean_ms = 0.0;
    double max_err = -1.0;        // Макс. отклонение от эталона (-1 если проверка не делалась)
    std::vector<double> final_grid;
};

using SolverFn = double (*)(std::vector<double>& u, std::vector<double>& v,
                            const Config& cfg, int& iters);

// Начальные и граничные условия 
inline void init_grid(std::vector<double>& u, std::vector<double>& v, int N, double init_val) {
    const std::size_t total = static_cast<std::size_t>(N) * N;
    u.assign(total, 0.0); // размер вектора и заполнение нулями
    v.assign(total, 0.0);

    const std::size_t bottom = static_cast<std::size_t>(N - 1) * N;
    for (int j = 0; j < N; ++j) {
        u[bottom + j] = init_val;
        v[bottom + j] = init_val;
    }
}

// Сохранение сетки в 24-битный BMP с 20 ступенями цвета от 0 до max_val 
inline bool save_bmp(const std::vector<double>& grid, int N, double max_val,
                     const std::string& filename) {
    static const unsigned char palette[20][3] = {
        {  0,   0, 128}, //  0..5%
        {  0,   0, 190}, //  5..10%
        {  0,   0, 255}, // 10..15%
        {  0,  64, 255}, // 15..20%
        {  0, 128, 255}, // 20..25%
        {  0, 192, 255}, // 25..30%
        {  0, 240, 240}, // 30..35%
        {  0, 230, 170}, // 35..40%
        {  0, 215,  90}, // 40..45%
        {  0, 200,   0}, // 45..50%
        { 85, 225,   0}, // 50..55%
        {170, 245,   0}, // 55..60%
        {245, 255,   0}, // 60..65%
        {255, 225,   0}, // 65..70%
        {255, 190,   0}, // 70..75%
        {255, 145,   0}, // 75..80%
        {255,  95,   0}, // 80..85%
        {255,  45,   0}, // 85..90%
        {245,   0,   0}, // 90..95%
        {185,   0,   0}  // 95..100%
    };

    const uint32_t row_stride = ((static_cast<uint32_t>(N) * 3u + 3u) / 4u) * 4u;
    const uint32_t pixel_bytes = row_stride * static_cast<uint32_t>(N);
    const uint32_t file_size = 54u + pixel_bytes;

    unsigned char header[54] = {0};
    auto write_u32 = [](unsigned char* dst, uint32_t val) {
        dst[0] = static_cast<unsigned char>(val & 0xFFu);
        dst[1] = static_cast<unsigned char>((val >> 8) & 0xFFu);
        dst[2] = static_cast<unsigned char>((val >> 16) & 0xFFu);
        dst[3] = static_cast<unsigned char>((val >> 24) & 0xFFu);
    };

    header[0] = 'B';
    header[1] = 'M';
    write_u32(header + 2, file_size);
    write_u32(header + 10, 54u);
    write_u32(header + 14, 40u);
    write_u32(header + 18, static_cast<uint32_t>(N));
    write_u32(header + 22, static_cast<uint32_t>(N));
    header[26] = 1;
    header[28] = 24;
    write_u32(header + 34, pixel_bytes);

    std::ofstream out(filename, std::ios::binary);
    if (!out.is_open()) {
        std::cerr << "Cannot open BMP file: " << filename << "\n";
        return false;
    }
    out.write(reinterpret_cast<const char*>(header), 54);

    std::vector<unsigned char> row(row_stride, 0);
    // В стандартном BMP строки пишутся снизу вверх: i = N-1 .. 0.
    for (int i = N - 1; i >= 0; --i) {
        const std::size_t off = static_cast<std::size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            double norm = (max_val > 0.0) ? (grid[off + j] / max_val) : 0.0;
            norm = std::clamp(norm, 0.0, 1.0);
            int step = std::min(19, static_cast<int>(norm * 20.0));

            // В BMP порядок каналов BGR
            row[j * 3 + 0] = palette[step][2];
            row[j * 3 + 1] = palette[step][1];
            row[j * 3 + 2] = palette[step][0];
        }
        out.write(reinterpret_cast<const char*>(row.data()),
                  static_cast<std::streamsize>(row_stride));
    }
    return out.good();
}

// Поэлементное сравнение двух сеток (максимальное отклонение)
inline double compare_grids(const std::vector<double>& a, const std::vector<double>& b) 
{
    if (a.size() != b.size()) return -1.0;
    double max_err = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        max_err = std::max(max_err, std::fabs(a[i] - b[i]));
    }
    return max_err;
}

// Среднее время с отбрасыванием самого маленького и самого большого результата
inline double trimmed_mean(std::vector<double> times) 
{
    if (times.empty()) return 0.0;

    std::sort(times.begin(), times.end());
    double sum = 0.0;
    if (times.size() >= 3) {
        for (std::size_t i = 1; i + 1 < times.size(); ++i) {
            sum += times[i];
        }
        return sum / static_cast<double>(times.size() - 2);
    }
    for (double t : times) sum += t;
    return sum / static_cast<double>(times.size());
}


// добавление строки в csv файл
inline void append_csv(const Config& cfg, const RunResult& res) 
{
    const std::string csv_name = "results.csv";

    bool write_header = true;
    std::ifstream check(csv_name, std::ios::binary | std::ios::ate);
    if (check.is_open() && check.tellg() > 0) {
        write_header = false;
    }

    std::ofstream out(csv_name, std::ios::app);
    if (!out.is_open()) {
        std::cerr << "Cannot open CSV file: " << csv_name << "\n";
        return;
    }

    if (write_header) {
        out << "algo,N,p,eps,max_iters,runs,iters,final_diff,mean_ms,max_err_vs_seq\n";
    }

    out << cfg.algo << ","
        << cfg.N << ","
        << cfg.p << ","
        << cfg.eps << ","
        << cfg.max_iters << ","
        << cfg.runs << ","
        << res.iters << ","
        << std::scientific << std::setprecision(6) << res.final_diff << ","
        << std::fixed << std::setprecision(3) << res.mean_ms << ",";

    if (res.max_err >= 0.0) {
        out << std::scientific << std::setprecision(6) << res.max_err;
    }
    out << "\n";
}

// Последовательная CPU-реализация 
inline double laplace_seq(std::vector<double>& u, std::vector<double>& v,
                          const Config& cfg, int& iters) {
    double diff = 0.0;
    const int N = cfg.N;
    for (int it = 0; it < cfg.max_iters; ++it) {
        diff = 0.0;
        for (int i = 1; i < N - 1; ++i) {
            for (int j = 1; j < N - 1; ++j) {
                v[i * N + j] = 0.25 * (u[(i - 1) * N + j] + u[(i + 1) * N + j]
                                     + u[i * N + j - 1] + u[i * N + j + 1]);
                diff = std::max(diff, std::fabs(v[i * N + j] - u[i * N + j]));
            }
        }
        std::swap(u, v);
        iters = it + 1;
        if (diff < cfg.eps) break;
    }
    return diff;
}

// Единый запуск серии из cfg.runs 
// ref_grid — эталонная сетка из памяти (nullptr, если сравнение не требуется)
// Для MPI передается is_root = (rank == 0)
inline RunResult run_experiment(const Config& cfg, SolverFn solver,
                                const std::vector<double>* ref_grid = nullptr,
                                bool is_root = true) {
    std::vector<double> u;
    std::vector<double> v;
    std::vector<double> times_ms;
    times_ms.reserve(cfg.runs);

    RunResult res;

    if (is_root && cfg.save_init_bmp) 
    {
        init_grid(u, v, cfg.N, cfg.init_val);
        save_bmp(u, cfg.N, cfg.init_val, "init_" + std::to_string(cfg.N) + ".bmp");
    }

    for (int r = 0; r < cfg.runs; ++r) 
    {
        if (is_root) 
        {
            init_grid(u, v, cfg.N, cfg.init_val);
        }

        auto t0 = std::chrono::steady_clock::now();
        res.final_diff = solver(u, v, cfg, res.iters); //запуск вычислений
        auto t1 = std::chrono::steady_clock::now();

        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        times_ms.push_back(ms);
    }

    if (!is_root) return res;

    res.mean_ms = trimmed_mean(times_ms); // среднее время

    if (cfg.save_final_bmp) 
    {
        save_bmp(u, cfg.N, cfg.init_val, "final_" + std::to_string(cfg.N) + ".bmp");
    }

    //сравнение с эталонном
    if (ref_grid != nullptr && !ref_grid->empty()) 
    {
        res.max_err = compare_grids(u, *ref_grid);
    }

    const auto old_flags = std::cout.flags();
    const auto old_prec = std::cout.precision();

    std::cout << "[" << cfg.algo << "] N=" << cfg.N << ", p=" << cfg.p
              << ", iters=" << res.iters
              << ", diff=" << std::scientific << std::setprecision(6) << res.final_diff
              << std::defaultfloat << "\n";

    std::cout << std::fixed << std::setprecision(3);
    for (int r = 0; r < cfg.runs; ++r) {
        std::cout << "  Run " << (r + 1) << ": " << times_ms[r] << " ms\n";
    }

    std::cout << "  Mean (trimmed): " << res.mean_ms << " ms";
    if (res.max_err >= 0.0) {
        std::cout << ", max_err_vs_seq=" << std::scientific << std::setprecision(6) << res.max_err;
    }
    std::cout << "\n" << std::flush;

    std::cout.flags(old_flags);
    std::cout.precision(old_prec);

    append_csv(cfg, res);
    res.final_grid = std::move(u);
    return res;
}

} // namespace lab6
