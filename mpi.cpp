#include <mpi.h>
#include "laplace_common.hpp"

// MPI
double laplace_mpi(std::vector<double>& u, std::vector<double>& v,
                   const lab6::Config& cfg, int& iters) {

    (void)v;

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = cfg.N;
    const int internal_rows = N - 2; // самая верхняя и самая нижняя строка неизменяемы поэтому между процессами нужно делить внутренние строки
    if (size > internal_rows) // кол во строк должно быть больше процессов
    {
        if (rank == 0) {
            std::cerr << "Error: MPI processes (" << size << ") > internal rows (" << internal_rows << ")\n";
        }
        iters = 0;
        return -1.0;
    }

    // логика распределения строк если делится с остатком
    const int base = internal_rows / size; // сколько строк гарантировано получит каждый процесс
    const int rem = internal_rows % size; // остаток строк который нужно распределить
    const int local_rows = base + (rank < rem ? 1 : 0); // распределение дополнительных строк между процессами

    MPI_Barrier(MPI_COMM_WORLD);

    // выделяем полосу из local_rows рабочих строк + 2 крайние строки (границы / гало)
    std::vector<double> local_u(static_cast<std::size_t>(local_rows + 2) * N, 0.0); //кол во строк * кол во элементов и заполняем нулями
    std::vector<double> local_v(static_cast<std::size_t>(local_rows + 2) * N, 0.0);

    if (rank == size - 1) // инициализация самой нижней строки в последнем процессе(значения которой = 100)
    {
        const std::size_t bottom = static_cast<std::size_t>(local_rows + 1) * N;
        for (int j = 0; j < N; ++j) {
            local_u[bottom + j] = cfg.init_val;
            local_v[bottom + j] = cfg.init_val;
        }
    }

    double global_diff = 0.0;
    for (int it = 0; it < cfg.max_iters; ++it) 
    {
        // Обмен гало-строками с верхним и нижним соседями без взаимных блокировок
        MPI_Request reqs[4]; // дескриптор который позволяет вызывать до 4 неблокируемых функций(каждый процесс может получить до 2х гало строк и отправить 2 крайние строки)
        int nreq = 0;
        if (rank > 0)// если есть верхний сосед
        {
            /*
            Сигнатуры неблокирующий функций отправки и получения 
            int MPI_Irecv(void* buf, -- указатель на первый элемент(строки) куда класть данные
                          int count, -- кол во элементов в сообщении
                          MPI_Datatype datatype,
                          int source, 
                          int tag, -- тег сообщения(у принимающего и отправляющего он должен быть один)
                          MPI_Comm comm, 
                          MPI_Request* request); -- указатель, куда MPI запишет результат созданной операции, с последующим инкрементом счётчика nreq
            int MPI_Isend(const void* buf, 
                          int count, 
                          MPI_Datatype datatype,
                          int dest, 
                          int tag, 
                          MPI_Comm comm, 
                          MPI_Request* request);
            */
            MPI_Irecv(&local_u[0], N, MPI_DOUBLE, rank - 1, 0, MPI_COMM_WORLD, &reqs[nreq++]); // получаем от соседа сверху(который ранее) строку и кладем ее в самую первую для текущего процесса строку
            MPI_Isend(&local_u[N], N, MPI_DOUBLE, rank - 1, 1, MPI_COMM_WORLD, &reqs[nreq++]); //отправляем свою первую строку(пропуская 0 куда записываем данные скипая N элементов и таким образом переходим в одномерном массиве к след строке)
        }

        if (rank < size - 1) // если есть нижний сосед
        {
            MPI_Irecv(&local_u[static_cast<std::size_t>(local_rows + 1) * N], N, MPI_DOUBLE, rank + 1, 1, MPI_COMM_WORLD, &reqs[nreq++]); //получаем в крайнюю строку значения соседа 
            MPI_Isend(&local_u[static_cast<std::size_t>(local_rows) * N], N, MPI_DOUBLE, rank + 1, 0, MPI_COMM_WORLD, &reqs[nreq++]); // отправляем вычисленную последнюю строку
        }
        
        if (nreq > 0) // синхронизация между процессами
        {
            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
        }

        
        double local_diff = 0.0;
        for (int li = 1; li <= local_rows; ++li) // прохоидмся по внутренним строкам(т.е. без гало строк)
        {
            const std::size_t row = static_cast<std::size_t>(li) * N; // текущая строка 
            const std::size_t up = static_cast<std::size_t>(li - 1) * N; // вверхняя строка
            const std::size_t down = static_cast<std::size_t>(li + 1) * N; // нижняя строка
            for (int j = 1; j < N - 1; ++j) 
            {
                local_v[row + j] = 0.25 * (local_u[up + j] + local_u[down + j] + local_u[row + j - 1] + local_u[row + j + 1]);

                local_diff = std::max(local_diff, std::fabs(local_v[row + j] - local_u[row + j]));
            }
        }

        std::swap(local_u, local_v);

        // MPI_Allreduce - коллективная функция в MPI, 
        // которая объединяет значения из всех процессов коммуникатора с помощью заданной операции 
        // и рассылает итоговый результат каждому процессу
        MPI_Allreduce(&local_diff, &global_diff, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD); 
        iters = it + 1;
        if (global_diff < cfg.eps) break;
    }

    // Сборка полной сетки на rank 0 один раз после окончания итераций
    std::vector<int> recvcounts; // вектор кол ва элементов для получения
    std::vector<int> displs; // вектор смещений от начала буфера

    if (rank == 0) // подсчет кол-ва элементов 
    {
        recvcounts.resize(size);
        displs.resize(size);
        int offset = N; // начинаем сразу с первой строки(тк массив N * N лежит последовательно то начиная offset с N по сути ознавает переход на вторую строчку)
        for (int r = 0; r < size; ++r) 
        {
            int r_rows = base + (r < rem ? 1 : 0);
            recvcounts[r] = r_rows * N;
            displs[r] = offset;
            offset += recvcounts[r];
        }
    }

    double* recv_ptr = (rank == 0) ? u.data() : nullptr;
    MPI_Gatherv(&local_u[N], local_rows * N, MPI_DOUBLE, // отпарвляем без гало строк(нулевая и последняя)
                recv_ptr, recvcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    return global_diff;
}

int main(int argc, char** argv) 
{
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); // теперь в rank у каждого процесса свой корректный номер
    MPI_Comm_size(MPI_COMM_WORLD, &size); // теперь записываем в size настоящее кол-во потоков переданных из аргументов запуска

    lab6::Config cfg;
    cfg.algo = "mpi";
    cfg.eps = 0.001;
    cfg.max_iters = 10000;
    cfg.runs = 10;
    cfg.init_val = 100.0;
    cfg.p = size;

    // Эталоны для N = 128 и 256 считаются один раз на rank 0 для проверки корректности
    std::vector<double> ref_128;
    std::vector<double> ref_256;
    if (rank == 0) 
    {
        auto make_ref = [&](int N) {
            lab6::Config rcfg = cfg;
            rcfg.N = N;
            std::vector<double> u, v;
            int it = 0;
            lab6::init_grid(u, v, N, rcfg.init_val);
            lab6::laplace_seq(u, v, rcfg, it);
            return u;
        };
        ref_128 = make_ref(128);
        ref_256 = make_ref(256);
    }

    for (int N : lab6::CPU_SIZES) 
    {
        cfg.N = N;
        const std::vector<double>* ref = nullptr;
        if (rank == 0) 
        {
            if (N == 128) ref = &ref_128;
            if (N == 256) ref = &ref_256;
        }
        lab6::run_experiment(cfg, laplace_mpi, ref, rank == 0);
    }

    MPI_Finalize();
    return 0;
}
