# Contributing

Start a focused branch from `main`. Use Python 3.12 and the [reproduction guide](REPRODUCING.md).

Before opening a pull request, run:

```sh
.venv/bin/python scripts/verify_project.py
```

For experiments, record the command, seed, split, checkpoint revision and limitations. Write new runs to new paths and retain raw responses. Keep registered records intact; use the [archived source](REPRODUCING.md#replay-saved-results) for historical replay. Describe the change and checks actually performed in the pull request.

[Original version](https://github.com/khaamr/NLP-project/blob/58e5f91aab776db715e2faa29f681340a543717f/CONTRIBUTING.md)
