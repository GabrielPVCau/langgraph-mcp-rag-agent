# Contributing

Contributions are welcome! Please follow these steps to keep the codebase clean and reliable:

1. Fork the repository and create a feature branch from `main`.
2. Install development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
3. Make your changes and add/update tests in `tests/`.
4. Run linting and tests before opening a pull request:
   ```bash
   ruff check .
   pytest -v
   ```
5. Open a Pull Request describing the motivation, architectural trade-offs, and test coverage.
