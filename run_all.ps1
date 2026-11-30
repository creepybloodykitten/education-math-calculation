# удаление results.csv перед запуском
# Remove-Item results.csv -ErrorAction SilentlyContinue

# 1. Однопоточный + OpenMP
.\build\lab6.exe
# 2. MPI для всех p
foreach ($p in 1,2,3,4,5,6,7,8,10,12,14,16) {
    mpiexec -n $p .\build\lab6_mpi.exe
}
# 3. GPU 
# .\build\lab6_gpu.exe