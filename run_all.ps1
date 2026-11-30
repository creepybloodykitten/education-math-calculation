# Сборка актуальных версий перед прогоном
cmake --build build

# Удаление старого results.csv, чтобы не смешивать результаты
Remove-Item results.csv -ErrorAction SilentlyContinue

Write-Host "=== [1/3] Запуск CPU (seq + OpenMP) ===" -ForegroundColor Cyan
.\build\lab6.exe

Write-Host "=== [2/3] Запуск MPI ===" -ForegroundColor Cyan
foreach ($p in 1,2,3,4,5,6,7,8,10,12,14,16) {
    Write-Host "--- MPI p=$p ---" -ForegroundColor Yellow
    mpiexec -n $p .\build\lab6_mpi.exe
}

Write-Host "=== [3/3] Запуск GPU (CUDA) ===" -ForegroundColor Cyan
.\build\lab6_cuda.exe

Write-Host "=== ВСЁ ГОТОВО! Результаты в results.csv ===" -ForegroundColor Green