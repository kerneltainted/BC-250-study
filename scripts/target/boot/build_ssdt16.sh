#!/usr/bin/env bash
# Phase 2.5 — build an EXPERIMENTAL UKI whose early initrd carries the community SSDT overrides extended to 16 CPUs
# (scripts/target/acpi16/*.dsl, compiled with iasl), so that CPUs 12-15 (cores 6-7 after the 8-core unlock) get
# _PSS/_PCT/_PSD (acpi-cpufreq) and _CST (acpi_idle). The default UKI, /etc/mkinitcpio.conf and
# /etc/initcpio/acpi_override are NOT touched; boot it only with `bootctl set-oneshot exp-ssdt16.conf` (warm reboot
# keeps the unlocked core mask). Rollback: any normal reboot boots the default entry; remove with
#   rm -r /etc/initcpio/acpi_override16 /etc/initcpio/install/acpi_override16 /etc/mkinitcpio-ssdt16.conf \
#         /boot/EFI/exp/exp-ssdt16.efi /boot/loader/entries/exp-ssdt16.conf
# Run as root:  build_ssdt16.sh /home/user/bc250-atlas/acpi16
set -euo pipefail
SRC=${1:?dir with SSDT-PST16.aml SSDT-CST16.aml}
install -d /etc/initcpio/acpi_override16 /boot/EFI/exp
install -m644 "$SRC/SSDT-PST16.aml" "$SRC/SSDT-CST16.aml" /etc/initcpio/acpi_override16/
sed 's|/etc/initcpio/acpi_override/|/etc/initcpio/acpi_override16/|; s|/usr/lib/initcpio/acpi_override/\*.aml|/nonexistent/*.aml|' \
  /usr/lib/initcpio/install/acpi_override > /etc/initcpio/install/acpi_override16
grep -q acpi_override16 /etc/initcpio/install/acpi_override16
sed 's/\bacpi_override\b/acpi_override16/' /etc/mkinitcpio.conf > /etc/mkinitcpio-ssdt16.conf
grep -q '^HOOKS=.*acpi_override16' /etc/mkinitcpio-ssdt16.conf
mkinitcpio -c /etc/mkinitcpio-ssdt16.conf -k /boot/vmlinuz-linux -U /boot/EFI/exp/exp-ssdt16.efi
cat > /boot/loader/entries/exp-ssdt16.conf <<ENTRY
title    Arch Linux EXP SSDT 16 CPUs (bc250-atlas F2.5)
sort-key zz-exp
efi      /EFI/exp/exp-ssdt16.efi
options  $(cat /etc/kernel/cmdline)
ENTRY
lsinitcpio -a /boot/EFI/exp/exp-ssdt16.efi 2>/dev/null | head -3 || true
lsinitcpio /boot/EFI/exp/exp-ssdt16.efi 2>/dev/null | grep -i 'acpi.*aml' || echo "check early cpio manually"
bootctl list --no-pager | grep -E 'title|id:' | head -12
