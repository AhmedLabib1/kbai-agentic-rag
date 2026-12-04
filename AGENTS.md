# Working on a member branch

Read README.md for the assignment and docs/CONTRACTS.md for the data flow. Resolve the current branch with git branch --show-current and look it up in docs/roles.json. Each record points to the matching role guide, starter modules and local test. In an archive without Git metadata, the branch name or member number supplied by the teammate identifies the same record.

Use the role guide for the milestone, example inputs, responsibilities and acceptance cases. Check the actual code and tests to establish progress. The initial commit includes interfaces and fixtures, and agent run methods are implementation points. Use python scripts/handoff.py with the member number for a readable snapshot.

Target main in pull requests. Coordinate shared contract changes with the consuming roles and update the shared examples. Run the member's test module during development and python -m unittest discover -s tests -t . -v before integration. Report which behavior was exercised, including any parts still using fixtures.
