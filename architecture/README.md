# nim-client architecture record

Shared NVIDIA NIM client package for calpdf and pdf-eval-harness. It covers chat calls and document parsing through the NVIDIA parse endpoint. It also parses JSON replies and builds message parts. Consumers depend on it through local editable path dependencies.

## Documents

| Path | Status | Purpose |
| :--- | :--- | :--- |
| `backlog.md` | active | Deferred work with reasons and revisit conditions |
| `decisions/` | empty | Architecture decision records |
| `specs/` | empty | Implementation-level specifications |
| `references/` | empty | External material with source attribution |
| `history/` | empty | Superseded documents |

## Reading order

1. Read `README.md` at the repository root for the package purpose.
2. Read `~/Documents/architecture/decisions/0017-nim-shared-package.md` for the extraction decision.
3. Read `src/nimclient/client.py` for the client surface.

Last review: 2026-12-15
