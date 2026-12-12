# Security policy

## Reporting a vulnerability

Please report security issues privately through GitHub's
[private vulnerability reporting](https://github.com/AphroDatalyst/IntelliQuery/security/advisories/new)
rather than in a public issue. Include the steps to reproduce and the version or commit
affected. You can expect an acknowledgement within a few days.

## Deployment notes

- The service has no authentication yet: every request acts as one built-in user.
  Run it only on a trusted network. `compose.yaml` publishes ports on `127.0.0.1` only.
- Uploads are checked by content (not extension) and size-limited, and stored under
  generated ids, never under the client-supplied file name. They are never executed.
- Model API keys are read from the environment as secret values, which are masked when
  printed and never returned by the API.
