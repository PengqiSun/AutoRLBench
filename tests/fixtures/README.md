# Runtime fixtures

`miles_image_inspect.json` retains the complete `config.Env` array from the official
Miles image config, wrapped in the Docker inspect shape consumed by
`parse_image_metadata`. The only other field is `Id`, the SHA-256 of those original
config bytes. It contains public image configuration, with no author credentials.

- Image manifest: `sha256:8d2eb1fe292a4e381915734b7854213002ca9bae6b50efab1bd8cc75cad14a8b`
- Config: `sha256:d73e5b29f3e3f72a571e731e1390d6632f6cd7dae338dcd8d20529823f35fa03`
- Original config size: 106,921 bytes.
- Registry reference: `ghcr.io/merak0514/autorlbench-justrl2`.

The official PATH has two leading `/root/.cargo/bin` entries followed by
`/opt/sglang/bin`. This fixture catches both the duplicate-prefix rejection and the
omitted fixed-image runtime without requiring Docker, GPUs or namespace privileges.
