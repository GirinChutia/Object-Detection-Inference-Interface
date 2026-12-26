# Security policy

## Supported versions

| Version | Supported | Notes |
| :--- | :--- | :--- |
| `0.2.x` | Yes (once released) | Before release, security fixes land on the latest commit of `main` |
| `0.1.x` legacy | No | Published under GPL-3.0 in 2024 and no longer maintained |

ODII `0.2.0` has not been released yet. If you run from source, track the latest commit on `main`.

## Report a vulnerability

Use GitHub Private Vulnerability Reporting to report a security issue:

<https://github.com/GirinChutia/Object-Detection-Inference-Interface/security/advisories/new>

Do not open a public GitHub issue, discussion, or pull request for a security vulnerability.

Include these details in your report:

- ODII version or full commit SHA
- Python version and operating system
- Minimal steps or a script that reproduces the issue
- Affected command, API function, or input format
- Potential impact and any suggested fix

## Response timeline and bounty policy

The maintainer aims to acknowledge reports within 5 working days, inside the 14-day window expected by the self-assessed OpenSSF Best Practices criteria. After triage, fixes ship on `main` and in the next supported release when applicable, and the advisory names the affected versions and fix commit.

ODII has no bug bounty program. Reports are handled on a volunteer basis, and reporters receive credit in the advisory if they want it.

## Threat model and scope

ODII runs inference on models and images you supply. Review these boundaries before deploying it:

- `odii serve` and `odii ui` (ODII Studio) have no authentication or TLS. Both bind to `127.0.0.1` by default, and the Docker examples publish ports with `-p 127.0.0.1:...`. Exposing either server to an untrusted network without an authenticating reverse proxy or firewall is out of scope.
- Anyone who can reach ODII Studio can load models and read files that the server process can access. Restrict access when running Studio on a shared machine or container host.
- Checkpoints load in PyTorch safe mode (`weights_only=True`) by default. Passing `trust=True` or `--trust`, or supplying a YOLOX `--exp` Python file, runs arbitrary Python code because PyTorch unpickling and experiment modules execute Python directly. That behavior is documented in [docs/trained-models.md](docs/trained-models.md) and [docs/docker.md](docs/docker.md).
- Export bundles record `onnx_sha256` in `odii.json`. `odii serve` verifies that hash on startup and refuses to start if `model.onnx` does not match, whereas `odii.load()` does not verify `onnx_sha256`. Tampering with both `model.onnx` and `odii.json` is out of scope.
- Model weights are third-party artifacts fetched from Hugging Face or supplied from local disk. ODII does not scan weight files for malware or poisoned training data.
- `odii serve` enforces limits on request size (50 MB), image pixel count (40 megapixels), and concurrency (`--max-concurrency`), as documented in [docs/docker.md](docs/docker.md) and [docs/deployment.md](docs/deployment.md).

## What counts as a vulnerability

Report issues like these through Private Vulnerability Reporting:

- Bypassing PyTorch safe loading (`weights_only=True`) without `trust=True` or `--trust`
- Path traversal or unintended file disclosure in `odii serve` or `odii ui` beyond the documented local-access model
- Unintended code execution while identifying or inspecting a checkpoint file before loading it
- Vulnerabilities in ODII's own packaging, wheel contents, or release supply chain

Issues that fall under documented behavior are out of scope for security advisories:

- Arbitrary code execution after the user passes `trust=True`, `--trust`, or a custom YOLOX `--exp` file
- Unauthenticated access after binding `odii serve` or `odii ui` to a non-loopback address without a proxy or firewall
- Reading local files through ODII Studio by an authorized or reachable user
- Modifications made to both `model.onnx` and `odii.json` in a bundle
- Compromised or malicious third-party model weights
