#include <omp.h>
#include "laplace_common.hpp"

// OpenMP
// Выбрано расписание schedule(static), так как каждая строка имеет одинаковый объем работы:
double laplace_omp(std::vector<double>& u, std::vector<double>& v,
                   const lab6::Config& cfg, int& iters) {
    double diff = 0.0;
    const int N = cfg.N;
    for (int it = 0; it < cfg.max_iters; ++it) {
        diff = 0.0; 
        #pragma omp parallel for num_threads(cfg.p) schedule(static) reduction(max:diff) // у каждого потока свой diff_local и в самом конце вычислений выполняется оператор max то есть записывается максимальное значение из diff'ов
        for (int i = 1; i < N - 1; ++i) 
        {
            for (int j = 1; j < N - 1; ++j) 
            {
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

struct AlgoEntry {
    std::string name;
    lab6::SolverFn fn;
    bool parallel;
};

int main() {
    lab6::Config cfg;
    cfg.eps = 0.001;
    cfg.max_iters = 10000;
    cfg.runs = 10;
    cfg.init_val = 100.0;

    const std::vector<AlgoEntry> algos = {
        {"seq", lab6::laplace_seq, false},
        {"omp", laplace_omp, true},
    };

    const std::vector<int> seq_p = {1}; // вектор из одного значения = 1 потоку
    std::vector<double> ref_128;
    std::vector<double> ref_256;

    for (const auto& algo : algos) //перебираем алгоритмы
    {
        cfg.algo = algo.name;
        cfg.save_final_bmp = (algo.name == "seq");
        const std::vector<int>& p_list = algo.parallel ? lab6::THREADS_LIST : seq_p; 

        for (int N : lab6::CPU_SIZES) // перебираем размеры матриц
        {
            cfg.N = N;
            cfg.save_init_bmp = (algo.name == "seq") && (N == 256);

            const std::vector<double>* ref = nullptr; // вектор эталонный для сравнения

            if (algo.name != "seq") // если не однопоточная реализация то берем
            {
                if (N == 128) ref = &ref_128;
                if (N == 256) ref = &ref_256;
            }

            for (int p : p_list) //перебираем кол-во потоков
            {
                cfg.p = p;

                lab6::RunResult res = lab6::run_experiment(cfg, algo.fn, ref); // непосредственный запуск

                // для сравнения корректности результатов сохраняем вычисленные первые две матрицы однопоточного вычисления
                if (algo.name == "seq" && N == 128) ref_128 = std::move(res.final_grid);
                if (algo.name == "seq" && N == 256) ref_256 = std::move(res.final_grid);
            }
        }
    }
    return 0;
}
