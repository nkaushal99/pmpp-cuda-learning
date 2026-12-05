# CUDA Learning Notes and Exercises

My notes, exercises, and CUDA experiments while studying *Programming Massively Parallel Processors* (4th edition) by Wen-mei W. Hwu, David B. Kirk, and Izzat El Hajj.

## Chapters

- [Chapter 3](chapters/ch03/README.md)

Add a directory under `chapters/` as you begin each chapter. Use [the exercise template](templates/exercise/README.md) to document a question and its solution together.

## Existing code

The original examples remain at the repository root and in `chapter_3/`. The Chapter 3 index links to the existing exercises.

## Getting started

Install the CUDA Toolkit and an NVIDIA driver compatible with your GPU. Individual exercise READMEs should record their build commands and requirements. For a standalone CUDA source file, a typical Windows command is:

```powershell
nvcc source.cu -o program.exe
.\program.exe
```

Write exercise descriptions in your own words and include the chapter and exercise number. This project is independent of the book's authors and publisher.
