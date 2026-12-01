# Git workflow

## Local history cleanup

The cleanup uses the fetched GitHub `origin/main` (`5c6dba2`, `Add current brain-aging figures`) as its base. This figures-only history has a different root from the old local code history. The current source, tests and documentation are recorded in one new commit on top of that fetched history. Generated files under `outputs/` stay on disk and are removed from Git tracking.

A verified Git bundle containing the previous branches and history is stored beside the repository in `../project_brainaging_git_backups/`. Keep it outside this repository; do not add it to Git. It can be inspected with `git bundle list-heads <bundle-path>` or recovered into a separate folder with `git clone <bundle-path> <recovery-folder>`.

The previous local commits may remain in Git's recovery data, but they are no longer ancestors of `main`. A normal push of `main` will not include those discarded commits. The earlier cleanup used a stale `origin/main` reference (`ced5ed5`); reconnecting to the newly fetched reference resolves the unrelated-histories error. History already on GitHub remains part of the base; this cleanup does not purge older remote history or the figures in that history.

## Future commits

Review and stage the source, configuration, tests and documentation you intend to share:

```powershell
git status --short
git add src tests docs readme.md requirements.txt .gitignore
git diff --cached --stat
git diff --cached
git commit -m "Describe the code change"
```

The `outputs/` directory, MRI input files, local environments and caches are ignored. Avoid `git add -f` for those files, because it bypasses the ignore rules.

Selected figures used by the [illustrated documentation](README.md) live under `docs/figures/` and are included with `git add docs`. This keeps the report readable on GitHub without tracking the complete generated output directory. Figure sources and update notes are listed in [the image manifest](figures/README.md).

## Before a future push

No push was performed during cleanup. The base is the remote reference retrieved by the user's successful fetch; a subsequent agent fetch could not reach GitHub. When connected, fetch and review first:

```powershell
git fetch origin
git log --oneline origin/main..main
git diff --stat origin/main main
```

If the remote has advanced or a normal push is rejected, reconcile the changes before pushing. Do not force-push this cleanup.
