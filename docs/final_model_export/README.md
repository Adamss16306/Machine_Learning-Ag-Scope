### Project-wide Regression Testing

The broader regression suite was executed in the local macOS environment.

The initial execution encountered missing Streamlit dependencies in two dashboard test modules and four application tests.

After excluding only the affected modules and tests, the regression suite completed successfully:

- 260 tests passed.
- 60 subtests passed.
- 4 tests deselected.
- 2 dashboard test modules excluded.
- 0 failures in the executed tests.
- Runtime: 37.26 seconds.

The existing Python and ML package environment was preserved to avoid introducing additional reproducibility differences.

No existing tests or dependency requirements were modified.

Full regression verification, including the excluded dashboard and application tests, remains pending in the project's reference environment.

Final production training and real-data export verification remain pending team approval of the selected configurations, training cutoff and execution environment.