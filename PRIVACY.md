# Redaction of the published data

Machine-identifying and personal strings were replaced by placeholders before publication. No measured value was changed.

| Rule | Files | Substitutions |
|---|---|---|
| boot_id | 1 | 1 |
| comment | 16 | 19 |
| gpu_uuid | 440 | 440 |
| home_dir | 8199 | 14900 |
| note | 68 | 68 |
| partuuid | 6 | 8 |
| user_at_host | 1 | 1 |
| username | 2193 | 3327 |

- Placeholders: `user`, `/home/user`, `<redacted>`, `<uuid-redacted>`, `<ip-redacted>`, `<mac-redacted>`, `<email-redacted>`.
- `bc250` is the product name used as host name and is kept.
- The rule `comment` touches comments in the scripts, not code.
- The `hash_script` column of the raw CSVs is the hash of the scripts as they ran. The published scripts differ from them by these substitutions, so their hashes differ too.
- Not included: the one-off session queues (`chain_*.sh`), and the ACPI tables extended to 16 CPUs, which derive from a third-party project without a stated licence. The current release of that project covers 16 CPUs: <https://github.com/bc250-collective/bc250-acpi-fix>.
