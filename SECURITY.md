# Security and privacy

The experimental preview supports a guided tour and a constrained synthetic sandbox. Never send research data, credentials, sensitive narratives or identifying screenshots to a hosted demonstration, an issue tracker or a support channel.

Use only fictional metadata and labels. Browser sessions hold separate versions, aggregate results and review decisions in memory. The public workflow offers fixed operations on allowlisted, hash-verified inputs. A preview authorizes one exact combination of parent, operation and settings. A changed or reused confirmation is rejected. The only report formats are bounded aggregate HTML and CSV. The guided and interactive graphics use approved fictional values. The full local workspace and data downloads are outside this interface.

The reviewed export excludes private folders, local data, reports, hidden session files, author history and unlisted files. Limit incoming connections, request rates and process resources at the host before considering a deployment. Session quotas reset with a new experiment. Application checks do not provide tenant authentication, a hard resident-memory limit, distributed rate control or protection against a compromised host. See the [runtime limits](docs/deployment.md#public-security-model-and-capacity).

## Reporting a concern

Use **Security → Report a vulnerability** on the project repository when available. If private reporting is unavailable, ask the maintainer for a private channel. Keep the details out of public issues. Include the affected version, entry point and a minimal synthetic reproduction.

## Operating boundaries

- Deploy only `demo_app.py` in a fresh, reviewed repository. This entry point has no local navigation or researcher workspace. The demonstration takes bounded choices and uses reviewed synthetic assets. Never configure a public host for local research.
- The full application is intended for one trusted researcher on a controlled device. Keep it on loopback. Local session directories contain unchanged uploads, metadata, missing-value events, snapshots and private audits. Reset explicitly, protect downloaded files and check for residual files after abrupt termination.
- Use a separate repository export. Ignore rules are a convenience and cannot remove data already in Git history. Verify file contents, history, dependency provenance and owner permissions before each release.
- Keep deployment secrets out of the repository. The demonstration needs none. Preserve browser request protections and apply platform controls for rate limiting and access as appropriate.
- A local rendering limit bounds work per process. Hosting infrastructure may retain technical logs and browser/session metadata. The application cannot guarantee platform isolation, confidentiality, availability or complete prevention of abusive traffic.
- Aggregate tables, short labels and repeated releases can still disclose information. Review methods, external linkage, institutional rules and applicable obligations before sharing any research result.

The [deployment guide](docs/deployment.md) describes mode selection, launch settings and the owner verification steps.
