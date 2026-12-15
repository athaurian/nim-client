# nim-client

Shared NVIDIA NIM client for the PDF ecosystem. calpdf and pdf-eval-harness both depend on this package instead of keeping separate copies.

The client covers chat calls and document parsing through the NVIDIA parse endpoint. It also parses JSON replies with repair flagging and builds message parts. Model identifiers and endpoint URLs stay in consumer configuration, except for the default NVIDIA parse URL defined once in `nimclient.client`.

Consumers install the package through a local editable path dependency. Versioned publishing is a later owner decision. See ecosystem ADR 0017 in `~/Documents/architecture/decisions/0017-nim-shared-package.md`.
