#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
firmware_dir="$repo_root/firmware/stm32f103"

if [[ -n "${ZIG:-}" ]]; then
  zig_command="$ZIG"
elif command -v zig >/dev/null 2>&1; then
  zig_command="$(command -v zig)"
elif python3 -c 'import ziglang' >/dev/null 2>&1; then
  zig_command="python3 -m ziglang"
else
  printf '%s\n' 'Zig was not found. Set ZIG or install ziglang==0.16.0.' >&2
  exit 2
fi

printf 'zig_command=%s\n' "$zig_command"
printf 'zig_version='; $zig_command version

make -B -C "$firmware_dir" host ZIG="$zig_command"
make -B -C "$firmware_dir" arm ZIG="$zig_command"

python3 "$repo_root/scripts/verify_p7.py" \
  --firmware-elf "$firmware_dir/build/firmware.elf" \
  --firmware-bin "$firmware_dir/build/firmware.bin" \
  --host-test "$firmware_dir/build/host_test.exe" \
  --run-host \
  --output "$repo_root/reports/p7_acceptance.json"
