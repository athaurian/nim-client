# nim-client

`nim-client` is a shared Python package that gives my PDF ecosystem projects one NVIDIA NIM client instead of a separate copy in each. A fix or a behavior change lands once, in one place, and every consumer picks it up.

I use it in two projects:

- **[calpdf](https://github.com/athaurian/calpdf):** my PDF toolkit.
- **[pdf-eval-harness](https://github.com/athaurian/pdf-eval-harness):** my harness for evaluating PDF processing workflows.

## Purpose

The client covers the work my applications would otherwise repeat:

- Sending chat requests to NVIDIA NIM.
- Parsing documents through NVIDIA's document parsing endpoint.
- Parsing JSON responses, including flagging responses that require repair.
- Building message parts for requests.

## Configuration

Consumers keep ownership of their model identifiers and endpoint URLs. The default NVIDIA document parsing endpoint lives in one place, `nimclient.client`, so no consumer has to duplicate it.

## Installation

Both projects install `nim-client` as a local editable path dependency during development, which keeps them pointed at the shared source tree. A published package may come later. For now, the source tree is the distribution mechanism.
