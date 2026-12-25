# inventory-optimization-core

Optional C++20 engine behind `inventory_optimization.fastsim`. It is a separate package so the main library still
installs and runs everywhere with plain NumPy.

```bash
pip install ./cpp          # needs a C++20 compiler (Xcode command-line tools on a Mac); CMake comes from PyPI
python -c "import inventory_optimization.fastsim as f; print(f.resolve_backend())"   # -> cpp
```

Developer build with the GoogleTest suite (and optional Google Benchmark):

```bash
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DIOPT_BUILD_BENCH=ON
cmake --build cpp/build && ctest --test-dir cpp/build && cpp/build/iopt_bench
```

Design and measured speed-ups: [docs/cpp-core.md](../docs/cpp-core.md).
