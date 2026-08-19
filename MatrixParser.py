"""
Title: High-Performance Matrix Parser and Linear Algebra Solver
Description: Demonstrates robust input parsing for structured matrix data 
             and optimized numerical linear algebra operations using NumPy.
"""

import numpy as np
from typing import Tuple, List, Dict

class MatrixParserSolver:
    """
    Parses structured text inputs representing linear systems and 
    executes optimized numerical matrix operations.
    """
    
    @staticmethod
    def parse_matrix_data(raw_data: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Parses a structured text block containing a coefficient matrix A 
        and vector b.
        
        Format Expected:
        Rows separated by newlines, values space-separated. 
        A section divider '---' separates matrix A and vector b.
        """
        sections = raw_data.strip().split("---")
        
        # Parse Coefficient Matrix A
        matrix_lines = [line.strip() for line in sections[0].strip().split("\n") if line.strip()]
        A = np.array([[float(val) for val in line.split()] for line in matrix_lines])
        
        # Parse Target Vector b
        vector_lines = [line.strip() for line in sections[1].strip().split("\n") if line.strip()]
        b = np.array([float(val) for line in vector_lines for val in line.split()])
        
        return A, b

    @staticmethod
    def solve_linear_system(A: np.ndarray, b: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Performs numerical validation, checks condition number, 
        and solves the linear system Ax = b using stable decompositions.
        """
        # Compute condition number to check numerical stability
        cond_num = np.linalg.cond(A)
        
        if cond_num > 1e12:
            raise ValueError(f"Matrix is ill-conditioned (Condition Number: {cond_num:.2e})")
            
        # Solve using least-squares / QR decomposition for numerical robustness
        x, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
        
        return {
            "solution": x,
            "residuals": residuals,
            "matrix_rank": rank,
            "condition_number": cond_num
        }

# --- Example Execution & Verification ---
if __name__ == "__main__":
    sample_input = """
    2.0  1.0  -1.0
    3.0  -2.0  2.0
    1.0  3.0   3.0
    ---
    8.0
    -3.0
    9.0
    """
    
    # 1. Parse input data
    A_matrix, b_vector = MatrixParserSolver.parse_matrix_data(sample_input)
    
    # 2. Execute linear algebra solver
    results = MatrixParserSolver.solve_linear_system(A_matrix, b_vector)
    
    print("Parsed Matrix A:\n", A_matrix)
    print("Parsed Vector b:\n", b_vector)
    print("Computed Solution x:", results["solution"])
    print("System Condition Number:", results["condition_number"])
