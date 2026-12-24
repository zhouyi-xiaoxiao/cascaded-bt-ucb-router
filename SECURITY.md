# Security

This project treats local data residency as a routing constraint. Requests that are flagged confidential, or that match the secret, personal-data, private-path or confidential-label rules, only ever get an arm declared `local`. If no such arm is configured and available, the request is refused. The router does not check where a `local` arm really runs.

The state file holds feature vectors, rewards and counters. It never holds prompt text.

Please report security issues privately to the repository maintainers. Do not include live credentials, personal records, or private infrastructure details in an issue.

The scanner is a useful guardrail and is not a substitute for access controls, encryption, retention policy, or human review.
