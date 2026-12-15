# nim-client

`nim-client` is a shared Python package that provides a common interface for applications using NVIDIA NIM services in my PDF processing ecosystem. It is intended to prevent individual applications from maintaining separate implementations of the same client functionality.

The package is currently used by two projects:

- **[calpdf](https://github.com/athaurian/calpdf):** a PDF toolkit.
- **[pdf-eval-harness](https://github.com/athaurian/pdf-eval-harness):** a harness for evaluating PDF processing workflows.

## Purpose

The client provides reusable functionality for:

- Sending chat requests to NVIDIA NIM.
- Parsing documents through NVIDIA's document parsing endpoint.
- Parsing JSON responses, including flagging responses that require repair.
- Building message parts for requests.

## Configuration

Applications using this package remain responsible for configuring their model identifiers and endpoint URLs. The package defines the default NVIDIA document parsing endpoint URL centrally in `nimclient.client`, avoiding duplicated defaults across applications.

## Installation

The consuming projects currently install `nim-client` as a local editable path dependency. This allows them to use the shared package directly from the local source tree during development.

Publishing a versioned package is not yet part of the current setup.
