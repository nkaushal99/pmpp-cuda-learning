# CUDA Learning Notes and Exercises

My notes, exercises, and CUDA experiments while studying *Programming Massively Parallel Processors* (4th edition) by Wen-mei W. Hwu, David B. Kirk, and Izzat El Hajj.

## Chapters

- [Chapter 2 — Heterogeneous data parallel computing](chapter-02-heterogeneous_data_parallel_computing/README.md)
- [Chapter 3 — Multidimensional grids and data](chapter-03-multidimensional_grids_and_data/README.md)

Each chapter has a README for explanations and exercises, with programs in its `code/` directory.

## Existing code

The matrix multiplication example is in the [Chapter 2 code directory](chapter-02-heterogeneous_data_parallel_computing/code/), and Chapter 3 solutions are in `chapter-03-multidimensional_grids_and_data/code/`. The standalone `hello.cu` example remains at the repository root.

## Getting started

Install the CUDA Toolkit and an NVIDIA driver compatible with your GPU. Individual exercise READMEs should record their build commands and requirements. For a standalone CUDA source file, a typical Windows command is:

```powershell
nvcc source.cu -o program.exe
.\program.exe
```

Write exercise descriptions in your own words and include the chapter and exercise number. This project is independent of the book's authors and publisher.
