# Security

This project treats local data residency as a routing constraint. Payloads that match secret, personal-data, private-path, or confidential-content rules are pinned to an enabled local arm. If no local arm is configured, the request fails closed.

Please report security issues privately to the repository maintainers. Do not include live credentials, personal records, or private infrastructure details in an issue.

The scanner is a useful guardrail and is not a substitute for access controls, encryption, retention policy, or human review.
