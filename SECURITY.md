# Security policy

## Credentials and private research data

This repository must not contain API credentials, authentication tokens,
participant transcripts, survey responses, or other identifying research data.
Credentials are read from environment variables, and private/generated paths
are listed in `.gitignore`.

Before opening a pull request, inspect `git diff --cached` and run a secret
scanner if one is available. If a credential is committed, revoke or rotate it
immediately; removing it from the latest commit is not sufficient because it
may remain in Git history.

## Reporting a vulnerability

Please use the repository's private GitHub security-advisory feature rather
than opening a public issue when a report contains sensitive details.
