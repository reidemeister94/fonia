# Security Policy

## Supported Versions

Security fixes are applied to the latest `0.2.x` release on `main`.

| Version | Supported |
|---|---|
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Reporting a Vulnerability

Please do not open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through [GitHub Security Advisories](https://github.com/reidemeister94/fonia/security/advisories/new) on this repository. Include reproduction steps, affected version, and impact. Reports are acknowledged within 7 days.

## Security Model

- **Offline execution**: `fonia` makes no network requests after model weights are cached locally.
- **Local daemon IPC**: `fonia daemon` binds a local Unix domain socket (`~/.cache/fonia/daemon.sock`) with `0600` permissions (current user only) and enforces header and audio payload size bounds.
- **No telemetry**: `fonia` collects no analytics, crash reports, or usage metrics.
