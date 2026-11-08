# Contributing

## Prepare a change

Create a branch from the latest `main` and keep each pull request focused on one change. Use the Python 3.12 environment and dependency setup described in [README.md](README.md).

## Validate the change

Run the automated tests from the project root:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

Run the project verification checks:

```sh
.venv/bin/python scripts/verify_project.py
```

If the original datasets are available, add `--data-dir data` to the verification command to check data hashes, answer spans, sizes, and context splits.

For experiment changes, record the command, seed, data split, model revision, and limitations. Preserve committed historical results and write new runs to a new output file, as described in the README.

## Open a pull request

Describe the change, list the checks actually performed, and state any remaining limitations. Documentation-only changes should be checked for consistency with the existing instructions.

For jointly authored work, add a trailer to the commit message after a blank line:

```text
Co-authored-by: Name <email-associated-with-github-account>
```

Use each contributor's GitHub-associated email address or GitHub-provided noreply address. Include one trailer per co-author and preserve the trailers when merging or squashing commits.
