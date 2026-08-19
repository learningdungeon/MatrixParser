# MatrixParser
Practice
# High-Performance Matrix Parser and Linear Algebra Solver

## Overview
This module provides a robust, modular pipeline for parsing structured text inputs representing linear systems and executing numerically stable matrix operations using Python and NumPy. 

It is designed for scientific computing and backend data processing where incoming string-formatted numerical data must be ingested, validated, and solved efficiently without relying on heavy external parsing libraries.

## Core Features
* **Custom Structured Data Ingestion:** Parses multi-line text representations of matrices and vectors using clean text-splitting and conversion logic.
* **Numerical Stability Checks:** Computes matrix condition numbers prior to solving to automatically flag ill-conditioned systems and prevent catastrophic cancellation errors.
* **Robust Solver Pipeline:** Leverages NumPy's least-squares (`np.linalg.lstsq`) implementation via orthogonal decomposition (QR/SVD) to ensure reliable solutions even for rank-deficient systems.
* **Clean Object-Oriented Architecture:** Strictly separates data parsing from numerical computation logic for high testability and code maintainability.

## Requirements
* Python 3.8+
* NumPy

## Usage Example

```python
import numpy as np
from matrix_parser_sample import MatrixParserSolver

# Raw input data string format (Matrix A --- Vector b)
raw_input = """
    2.0  1.0  -1.0
    3.0  -2.0  2.0
    1.0  3.0   3.0
    ---
    8.0
    -3.0
    9.0
"""

# 1. Parse the structured input
A, b = MatrixParserSolver.parse_matrix_data(raw_input)

# 2. Solve the linear system with stability checks
results = MatrixParserSolver.solve_linear_system(A, b)

print("Solution:", results["solution"])
print("Condition Number:", results["condition_number"])
