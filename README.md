# CUDA Learning Notes and Exercises

My notes, exercises, and CUDA experiments while studying *Programming Massively Parallel Processors* (4th edition) by Wen-mei W. Hwu, David B. Kirk, and Izzat El Hajj.

## Chapters

- [Chapter 2 — Heterogeneous data parallel computing](chapter-02-heterogeneous_data_parallel_computing/README.md)
- [Chapter 3 — Multidimensional grids and data](chapter-03-multidimensional_grids_and_data/README.md)
- [Chapter 4 — Compute architecture and scheduling](chapter-04-compute_architecture_and_scheduling/README.md)
- [Chapter 5 — Memory architecture and data locality](chapter-05-memory_architecture_and_data_locality/README.md)
- [Chapter 6 — Performance considerations](chapter-06-performance_considerations/README.md)

Each chapter has a README for explanations and exercises, with programs in its `code/` directory.

## Getting started

Install the CUDA Toolkit and an NVIDIA driver compatible with your GPU. Individual exercise READMEs should record their build commands and requirements. For a standalone CUDA source file, a typical Windows command is:

```powershell
nvcc source.cu -o program.exe
.\program.exe
```

Write exercise descriptions in your own words and include the chapter and exercise number. This project is independent of the book's authors and publisher.
