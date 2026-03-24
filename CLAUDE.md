# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is a minimal PyTorch/CUDA experimentation repository. `main.py` is a standalone script that verifies CUDA availability and benchmarks GPU matrix multiplication using PyTorch.

## Running the script

```bash
python main.py
```

Requires a CUDA-capable GPU and PyTorch installed with CUDA support. The script prints CUDA availability, device count, GPU name, matrix multiply timing, and tensor values.
