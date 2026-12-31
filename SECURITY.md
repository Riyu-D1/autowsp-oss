# Security policy

## Reporting a vulnerability

Please do not open a public issue for a suspected security vulnerability.

Use GitHub's private vulnerability reporting for this repository if it is available (Security tab), or contact @Riyu-D1 on GitHub with enough detail to reproduce the issue. Please include the affected version or commit, the environment, and the impact you observed.

This is a small open-source research project maintained by one person, so response times may vary. Reports will be acknowledged as soon as reasonably possible, and fixes will be described in the relevant commit or release notes once available.

## Supported versions

Only the latest code on the `main` branch is actively supported. There is no long-term support branch at this stage.

## Scope

AutoWSP loads and edits model weights. Treat model files and checkpoints from untrusted sources as untrusted input, and run experiments in an environment you are comfortable using for third-party weights.
