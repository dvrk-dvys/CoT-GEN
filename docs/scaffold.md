# Reusing the Python Dev Container

A new project needs a small Python package, a reproducible installation and one check that runs without credentials. Keep research dependencies specific to each repository.

## Copy into an empty repository

| Take from CoT-GEN | Adapt for the new project |
| --- | --- |
| [Dev Container](../.devcontainer/) | Rename the environment in the JSON file. For a project without Spark, remove the JRE and the two Spark environment variables. Keep the narrow build context and non-root user. |
| [Python configuration](../pyproject.toml), [.python-version](../.python-version) | Rename the project and package discovery pattern. Remove the research extras and CPU index. Choose one supported Python minor version for the file, `requires-python` and Docker base image. |
| [Scripts](../scripts/) and [CI](../.github/workflows/checks.yml) | Copy only the two shell scripts and update the package path in `check.sh`. Keep the uv versions in CI and Docker aligned. Run the same checks locally and in CI. |
| [.gitignore](../.gitignore), [.env.example](../.env.example) | Replace project-specific file patterns and credential names. Copy only an empty example. Adapt [the allowlist](../scripts/gen_training_data.py#L361) if needed. |
| README, docs, tests and optional `AGENTS.md` | Write the new project's purpose, commands, boundaries and one deterministic test. Leave CoT-GEN's data, model files, local environments and lockfile here. |

Create `src/<package>/__init__.py` and `tests/test_smoke.py`. Use a valid Python identifier for the package. Run these once after editing the manifest, before creating the container.

```bash
uv lock
bash scripts/bootstrap.sh
bash scripts/check.sh
git check-ignore .env
```

Version the new lockfile and example alongside the source. Check staged files before the first commit. A fresh clone should pass the checks with a blank `.env`. Add optional services, large models and credentials only when a specific command uses them.

## How this setup works

The Dockerfile contains the system runtime and uv. Python dependencies install **after** the checkout is mounted. The container uses `/opt/venv` and the host uses `.venv/`, so their native wheels stay separate. Rebuild after Dockerfile changes. Sync the desired profile after changing the lockfile. The bootstrap script leaves an existing `.env` intact.

To test a new project's base image and bootstrap from the repository root, use a disposable checkout containing only source, tests and blank configuration.

```bash
docker build -t project-dev:local .devcontainer
docker run --rm -v "$PWD:/workspace" -w /workspace project-dev:local \
  bash -ec 'bash scripts/bootstrap.sh && bash scripts/check.sh'
```

The bind mount is writable. Use a clean checkout for this test. Project data and credentials remain visible to programs launched in a mounted development workspace even though the image build excludes them.
