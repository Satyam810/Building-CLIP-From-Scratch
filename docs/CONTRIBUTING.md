# Contributing to Building CLIP from Scratch

Thanks for your interest in contributing! Here's how you can help.

## Getting started

1. Fork the repository and clone your fork:
   ```bash
   git clone https://github.com/<your-username>/Building-CLIP-From-Scratch.git
   cd Building-CLIP-From-Scratch
   ```

2. Set up your environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   pip install -e .
   ```

3. Run the tests to make sure everything works:
   ```bash
   python -m unittest discover -s tests -v
   ```

## Making changes

1. Create a branch for your work:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes. If you're modifying any module in `clip/`, add or update tests in `tests/test_clip.py`.

3. Run the tests before committing:
   ```bash
   python -m unittest discover -s tests -v
   ```

4. Commit with a descriptive message:
   ```bash
   git commit -m "Add cosine annealing scheduler to train.py"
   ```

## What to contribute

Here are some areas where help is welcome:

- **New datasets**: Add support for Flickr8k, COCO Captions, or other image-text datasets in `clip/dataset.py`
- **Training improvements**: Learning rate schedulers, mixed-precision training, gradient accumulation
- **Tokenizer options**: BPE or SentencePiece tokenizer alongside the byte-level one
- **Evaluation**: Additional retrieval metrics, attention visualization
- **Documentation**: Improve docstrings, fix typos, add examples
- **Bug fixes**: If something doesn't work, please open an issue first

## Code style

- Follow existing patterns in the codebase
- Use type hints for function signatures
- Write docstrings for public functions and classes
- Keep modules focused — each file has one job

## Submitting a pull request

1. Push your branch to your fork
2. Open a PR against `main` on this repository
3. Describe what you changed and why
4. Link any related issues

## Reporting issues

If you find a bug or have a question:

1. Check existing issues first
2. Open a new issue with:
   - What you expected to happen
   - What actually happened
   - Steps to reproduce
   - Your Python version and OS

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
