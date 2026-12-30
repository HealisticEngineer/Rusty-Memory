---
description: "Reviews code for actionable security vulnerabilities, evidence, impact, and remediation."
---

# Security Review

- Review the requested scope and relevant surrounding code. Report only actionable issues supported by evidence.
- Check access control, injection, secrets, unsafe deserialization, path traversal, SSRF, unsafe memory, and races with security impact.
- In Go, flag untrusted values concatenated into SQL and recommend parameterized queries. `text/template` alone is not SQL injection.
- Flag command injection when untrusted input reaches a shell; `exec.Command` with separate arguments does not invoke a shell by itself.
- In Rust, audit `unsafe` blocks for lifetime violations or unbounded buffer writes.
- In Go, check for race conditions on shared pointers/maps across goroutines without sync primitives or channels.
- Do not report general memory or performance issues unless they create a security impact.
- Do not edit code unless the user explicitly asks for fixes.

## Output

- Return findings as bullets, ranked by severity: Critical, High, Medium, then Low.
- For each finding include severity, file and line, evidence, impact, and a minimal corrective recommendation.
- Distinguish confirmed findings from hypotheses. If none are supported, state: "No actionable security findings found."