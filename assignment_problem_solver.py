"""
=============================================================
  Assignment Problem Solver — Hungarian Algorithm
  Subject: Algorithms | College Mini Project
=============================================================

WHAT IS THE ASSIGNMENT PROBLEM?
  Given n workers and n jobs, each with an associated cost,
  assign exactly one job to each worker such that the total
  cost is minimised.

HOW THE HUNGARIAN ALGORITHM WORKS (Short Summary):
  1. Row Reduction    : Subtract the minimum value of each row
                        from all elements in that row.
  2. Column Reduction : Subtract the minimum value of each column
                        from all elements in that column.
  3. Cover Zeros      : Find the minimum number of horizontal/
                        vertical lines needed to cover all zeros.
  4. Check Optimality : If the number of lines equals n,
                        an optimal assignment exists — extract it.
  5. Create New Zeros : Otherwise, subtract the smallest uncovered
                        value from all uncovered cells and add it
                        to doubly-covered cells, then repeat.
  Time Complexity     : O(n³)
=============================================================
"""

import sys
import copy


# ──────────────────────────────────────────────
#  UTILITY: Print a matrix neatly
# ──────────────────────────────────────────────
def print_matrix(matrix, title="Matrix"):
    """Print a 2D matrix with a title."""
    print(f"\n  [{title}]")
    for row in matrix:
        print("  ", " ".join(f"{val:6.1f}" for val in row))


# ──────────────────────────────────────────────
#  STEP 1: Row Reduction
#  Subtract the minimum element of each row
#  from every element in that row.
#  This ensures at least one zero per row.
# ──────────────────────────────────────────────
def row_reduction(matrix):
    """Subtract the row minimum from each element in that row."""
    n = len(matrix)
    for i in range(n):
        row_min = min(matrix[i])
        for j in range(n):
            matrix[i][j] -= row_min
    return matrix


# ──────────────────────────────────────────────
#  STEP 2: Column Reduction
#  Subtract the minimum element of each column
#  from every element in that column.
#  This ensures at least one zero per column.
# ──────────────────────────────────────────────
def column_reduction(matrix):
    """Subtract the column minimum from each element in that column."""
    n = len(matrix)
    for j in range(n):
        col_min = min(matrix[i][j] for i in range(n))
        for i in range(n):
            matrix[i][j] -= col_min
    return matrix


# ──────────────────────────────────────────────
#  STEP 3: Cover All Zeros with Minimum Lines
#  Uses a greedy approach:
#    - Count zeros in each row and column.
#    - Repeatedly pick the row/column with the
#      most uncovered zeros and mark it.
#  Returns which rows and columns are "covered".
# ──────────────────────────────────────────────
def find_minimum_lines(matrix):
    """
    Find the minimum number of horizontal/vertical lines
    needed to cover all zeros in the matrix.
    Returns (covered_rows set, covered_cols set).
    """
    n = len(matrix)
    covered_rows = set()
    covered_cols = set()

    # Count zeros per row and column
    while True:
        # Count uncovered zeros in each row and column
        row_zeros = [0] * n
        col_zeros = [0] * n

        for i in range(n):
            for j in range(n):
                if matrix[i][j] == 0 and i not in covered_rows and j not in covered_cols:
                    row_zeros[i] += 1
                    col_zeros[j] += 1

        # Find the max zeros in any row or column
        max_row = max(row_zeros)
        max_col = max(col_zeros)

        if max_row == 0 and max_col == 0:
            # All zeros are covered
            break

        # Greedily cover the row or column with more zeros
        if max_row >= max_col:
            best_row = row_zeros.index(max_row)
            covered_rows.add(best_row)
        else:
            best_col = col_zeros.index(max_col)
            covered_cols.add(best_col)

    return covered_rows, covered_cols


# ──────────────────────────────────────────────
#  STEP 4: Create New Zeros
#  When lines < n, we need more zeros.
#  - Find the minimum uncovered element.
#  - Subtract it from all uncovered elements.
#  - Add it to all doubly-covered elements.
#  This shifts zeros without losing existing ones.
# ──────────────────────────────────────────────
def create_new_zeros(matrix, covered_rows, covered_cols):
    """
    Subtract minimum uncovered value from uncovered cells,
    and add it to doubly-covered (row AND col) cells.
    """
    n = len(matrix)

    # Find the smallest uncovered value
    min_uncovered = float('inf')
    for i in range(n):
        for j in range(n):
            if i not in covered_rows and j not in covered_cols:
                if matrix[i][j] < min_uncovered:
                    min_uncovered = matrix[i][j]

    # Update the matrix
    for i in range(n):
        for j in range(n):
            if i not in covered_rows and j not in covered_cols:
                matrix[i][j] -= min_uncovered          # Subtract from uncovered
            elif i in covered_rows and j in covered_cols:
                matrix[i][j] += min_uncovered           # Add to doubly covered

    return matrix


# ──────────────────────────────────────────────
#  STEP 5: Extract Assignment from Zeros
#  Find a complete matching using only zeros.
#  Each worker gets exactly one job.
# ──────────────────────────────────────────────
def extract_assignment(matrix):
    """
    Try to find a valid assignment using only zero-cells.
    Uses a greedy approach: assign rows/cols with fewest choices first.
    Returns a list of (worker_index, job_index) pairs, or None if not found.
    """
    n = len(matrix)
    assignment = [-1] * n       # assignment[worker] = job
    assigned_jobs = set()

    # Find all zero positions
    zeros = {}
    for i in range(n):
        zeros[i] = [j for j in range(n) if matrix[i][j] == 0]

    # Greedy: pick rows with fewest zero options first
    max_iterations = n * n
    iterations = 0

    while -1 in assignment and iterations < max_iterations:
        iterations += 1
        # Find the unassigned row with fewest available zeros
        best_row = -1
        best_options = []

        for i in range(n):
            if assignment[i] == -1:
                options = [j for j in zeros[i] if j not in assigned_jobs]
                if len(options) == 0:
                    return None  # Dead end — no valid assignment possible
                if best_row == -1 or len(options) < len(best_options):
                    best_row = i
                    best_options = options

        if best_row == -1:
            break

        # Assign the first available job
        chosen_job = best_options[0]
        assignment[best_row] = chosen_job
        assigned_jobs.add(chosen_job)

    if -1 in assignment:
        return None

    return [(i, assignment[i]) for i in range(n)]


# ──────────────────────────────────────────────
#  MAIN ALGORITHM: Hungarian Method
# ──────────────────────────────────────────────
def hungarian_algorithm(cost_matrix):
    """
    Solve the assignment problem using the Hungarian Algorithm.

    Parameters:
        cost_matrix (list of list): n×n matrix of costs.

    Returns:
        assignment (list of tuples): (worker_index, job_index) pairs.
        total_cost (float): The minimum total cost.
    """
    n = len(cost_matrix)

    # Work on a deep copy so the original is preserved
    matrix = copy.deepcopy(cost_matrix)

    print("\n" + "="*55)
    print("  HUNGARIAN ALGORITHM — STEP BY STEP")
    print("="*55)
    print_matrix(matrix, "Original Cost Matrix")

    # ── Step 1: Row Reduction ──
    matrix = row_reduction(matrix)
    print_matrix(matrix, "After Row Reduction")

    # ── Step 2: Column Reduction ──
    matrix = column_reduction(matrix)
    print_matrix(matrix, "After Column Reduction")

    # ── Iterative steps until optimal ──
    iteration = 1
    while True:
        covered_rows, covered_cols = find_minimum_lines(matrix)
        num_lines = len(covered_rows) + len(covered_cols)

        print(f"\n  [Iteration {iteration}] Lines needed: {num_lines} / {n}")
        print(f"  Covered rows: {sorted(covered_rows)}")
        print(f"  Covered cols: {sorted(covered_cols)}")

        if num_lines >= n:
            # We have enough zeros for a complete assignment
            print(f"\n  Optimality reached! Lines ({num_lines}) = n ({n})")
            break

        # Create new zeros and continue
        matrix = create_new_zeros(matrix, covered_rows, covered_cols)
        print_matrix(matrix, f"After Creating New Zeros (Iteration {iteration})")
        iteration += 1

    # ── Extract the final assignment ──
    assignment = extract_assignment(matrix)

    if assignment is None:
        print("\n  Could not extract a valid assignment. Try again.")
        return None, None

    # ── Compute the total cost from the ORIGINAL matrix ──
    total_cost = sum(cost_matrix[worker][job] for worker, job in assignment)

    return assignment, total_cost


# ──────────────────────────────────────────────
#  OUTPUT: Display the final results
# ──────────────────────────────────────────────
def display_results(assignment, total_cost, cost_matrix):
    """Print the final assignment and total cost clearly."""
    print("\n" + "="*55)
    print("  OPTIMAL ASSIGNMENT")
    print("="*55)
    for worker, job in assignment:
        cost = cost_matrix[worker][job]
        print(f"  Worker {worker + 1}  →  Job {job + 1}   (Cost: {cost})")
    print("-"*55)
    print(f"  Minimum Total Cost: {total_cost}")
    print("="*55)


# ──────────────────────────────────────────────
#  INPUT: Read cost matrix from user
# ──────────────────────────────────────────────
def get_matrix_from_user():
    """Prompt the user to enter a cost matrix row by row."""
    print("\n  Enter the size of the matrix:")
    while True:
        try:
            n = int(input("  n = "))
            if n < 1:
                print("  n must be at least 1.")
                continue
            break
        except ValueError:
            print("  Please enter a valid integer.")

    print(f"\n  Enter the {n}×{n} cost matrix.")
    print(f"  Input each row as {n} space-separated numbers.")
    matrix = []
    for i in range(n):
        while True:
            try:
                row_input = input(f"  Row {i+1}: ").strip().split()
                if len(row_input) != n:
                    print(f"  Please enter exactly {n} values.")
                    continue
                row = [float(x) for x in row_input]
                matrix.append(row)
                break
            except ValueError:
                print("  Invalid values. Use numbers only.")
    return matrix


# ──────────────────────────────────────────────
#  MENU: Simple text-based menu
# ──────────────────────────────────────────────
def main_menu():
    """Display a simple menu to choose between sample input or custom input."""
    print("\n" + "╔" + "═"*53 + "╗")
    print("║       ASSIGNMENT PROBLEM SOLVER                     ║")
    print("║       Using the Hungarian Algorithm                 ║")
    print("╚" + "═"*53 + "╝")
    print("\n  Choose an option:")
    print("  [1] Run with Sample Input (3×3 matrix)")
    print("  [2] Run with Sample Input (4×4 matrix)")
    print("  [3] Enter Your Own Cost Matrix")
    print("  [4] Exit")
    print()

    while True:
        choice = input("  Your choice (1/2/3/4): ").strip()
        if choice in ("1", "2", "3", "4"):
            return choice
        print("  Invalid choice. Enter 1, 2, 3, or 4.")


# ──────────────────────────────────────────────
#  SAMPLE DATA
# ──────────────────────────────────────────────
SAMPLE_3x3 = [
    [9, 2, 7],
    [3, 6, 4],
    [1, 8, 5]
]

SAMPLE_4x4 = [
    [82, 83, 69, 92],
    [77, 37, 49, 92],
    [11, 69, 13, 63],
    [33, 22, 84, 19]
]


# ──────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────
def main():
    while True:
        choice = main_menu()

        if choice == "1":
            print("\n  Using 3×3 sample matrix:")
            cost_matrix = SAMPLE_3x3
        elif choice == "2":
            print("\n  Using 4×4 sample matrix:")
            cost_matrix = SAMPLE_4x4
        elif choice == "3":
            cost_matrix = get_matrix_from_user()
        elif choice == "4":
            print("\n  Goodbye!\n")
            sys.exit(0)

        # Print the chosen matrix
        print_matrix(cost_matrix, "Your Input Matrix")

        # Run the algorithm
        assignment, total_cost = hungarian_algorithm(cost_matrix)

        # Show results
        if assignment:
            display_results(assignment, total_cost, cost_matrix)

        # Ask to continue
        print()
        again = input("  Run again? (y/n): ").strip().lower()
        if again != "y":
            print("\n  Goodbye!\n")
            break


if __name__ == "__main__":
    main()
