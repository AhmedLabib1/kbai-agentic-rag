# Git · team workflow

`main` is the integration branch. Keep all eight member branches after each merge so teammates can reuse the same branches. When merging a long-lived member branch, choose **Create a merge commit** to preserve shared history. The PR template is in `.github/`. Repository rules and access settings are managed by the owner on GitHub.

## Owner · publish the starter once

The delivered ZIP contains a working Git repository including its `.git` directory, one initial commit, and all eight member branches. Extract the whole folder and open CMD inside the directory containing README.md. Check `git branch` to see all nine branches.

If you use the GitHub CLI, sign into your GitHub account and run:

```bat
gh auth login
gh repo create kbai-agentic-rag --private --source=. --remote=origin --push
git push --atomic -u origin --all
```

If you use the GitHub website, create an **empty** personal repository named `kbai-agentic-rag` (leave the initial README, license and gitignore unchecked). Copy its HTTPS URL from GitHub and use it in the following commands. The example URL assumes the team owner's login is `AhmedLabib1`. Run this alternative only when the local repository has no origin.

```bat
git remote add origin https://github.com/AhmedLabib1/kbai-agentic-rag.git
git push --atomic -u origin --all
git ls-remote --heads origin
```

Set the GitHub default branch to `main` if your account chooses a different default. For a team-only repository, invite teammates by their GitHub usernames in repository settings. The PR workflow is documented here; enforcing it on the server depends on the branch rules enabled for your repository.

## Member · first checkout

Clone the repository once. For member 05, for example:

```bat
git clone https://github.com/AhmedLabib1/kbai-agentic-rag.git
cd kbai-agentic-rag
git switch member/05-reranker
py -m unittest tests.test_member_05 -v
```

## Updating your branch and merging

Run these from your member branch with a clean working tree. Merge main into your branch so you keep your own commits.

```bat
git fetch origin
git merge origin/main
```

After implementing and testing your change:

```bat
git status
git add kbai/agents/reranker.py tests/test_member_05.py
git commit -m "Implement reranking for retrieved evidence"
git push -u origin HEAD
```

Adjust the staged files to match your role. On GitHub open a pull request with **base = main** and **compare = your member branch**. Review the changed files and test results, then merge the PR. Keep the member branch for the next milestone. Each member can repeat the fetch/merge steps to pick up integrated changes.
