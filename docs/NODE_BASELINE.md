# Node baseline

Every fleet node (all 208 Spark GB10 hosts across `pod_1_2`..`pod_b_c` and `fleet0`, Lenovo GB10 helpers `lenovo7`..`lenovo9`, 8 M5 Ultras `m5u0`..`m5u7`, 100G Spine `quad5090-1`/`quad5090-2`/`rtx5090`, and cold-tier `omen5090`) runs one repository-defined OS and operational baseline (`F1`..`F10`, `E4`, `E31`..`E34`):

- [`tools/devcycle/ds4_spark_brickproof.py`](../tools/devcycle/ds4_spark_brickproof.py)
  installs it from a git ref (`apply`) and checks it (`audit`). Apply runs a
  canary first, then the rest. Audit is read-only apart from staging its
  payload in `/tmp`.
- [`tools/fleet_post_reboot.sh`](../tools/fleet_post_reboot.sh) checks the boot
  outcome after any reboot and ends with `READY` or `NOT READY`.
- The node files live in [`tools/devcycle/fleet/`](../tools/devcycle/fleet/)
  and [`tools/devcycle/boot-unblock/`](../tools/devcycle/boot-unblock/). Apply
  copies them byte for byte. Audit reports any installed copy that differs as
  `asset-drift:<path>`.

```bash
python3 tools/devcycle/ds4_spark_brickproof.py audit --nodes spark8 \
  --sparkpipe-repo "$PWD" --source-ref origin/main
python3 tools/devcycle/ds4_spark_brickproof.py apply --nodes spark8 --canary spark8 \
  --sparkpipe-repo "$PWD" --source-ref origin/main
tools/fleet_post_reboot.sh spark8
```

Apply changes boot behaviour (masks, GRUB, the EFI order, the initramfs). Run
it on one node, reboot that node, and audit it before the others.

Nodes from `spark10` up belong to later fleets and are staged. The same tool
gives them the network-independent part of this policy, with no Ceph, fabric,
hub or management-network items
([NODE_BRINGUP.md, step 7](https://github.com/sparkpipe/datacenter/blob/main/operations/NODE_BRINGUP.md#7-hand-off-to-the-baseline)).

## What the baseline holds

| Item | Installed by | Why |
|---|---|---|
| `multi-user.target` default, `plymouth-quit-wait.service` masked | apply (`set-default`, mask list) | The factory DGX OS image boots `graphical.target`. Its splash wait never ends, so `multi-user.target` is never reached and every unit ordered after it, including the DMA guard, never starts (spark7/8/9, 2026-10-20). |
| Factory boot units masked: rbdmap, nvmf-autoconnect, open-iscsi, iscsid, srp_daemon, srptools, cloud-init (4), pollinate, nvidia-spark-run-apt-upgrade-once, nvidia-spark-mlnx-firmware-manager, systemd-networkd-wait-online | apply (`OPTIONAL_BOOT_UNITS`) | Boot work the fleet does not use. srp_daemon is an RDMA consumer on every port. Apply refuses while remote storage is configured. The firmware manager flashes the ConnectX-7 at any boot with a cable attached: version 6.0.1-1 wrote 28.50.1002 over the fleet's 28.45.4028 on spark17 (2026-11-19). |
| `dgx-dashboard-admin.service` disabled and stopped, kept off by `dgx-dashboard-admin.service.d/sparkpipe-off.conf` | apply (assets, `stop_vendor_update_service`) | The DGX Dashboard admin runs NVIDIA's update check every hour: `apt-get update`, a self-upgrade of `nvidia-spark-ota-check`, and `mstflint -d <ConnectX-7> q`. `mstflint_access` keeps the device nodes it made at boot after the ConnectX-7 hotplug driver powers an uncabled card off. After a hot cable insert, the next check used a stale node and the kernel oopsed on spark16, spark18 and spark1b (2026-11-19). The watchdog reset left each one at its lowest CPU and GPU clocks until an AC power cycle. The unit file lives in `/etc/systemd/system`, so it cannot be masked, and the package's postinst enables and starts it on every upgrade. The drop-in's `ConditionPathExists` names a file that does not exist, so no start runs. The dashboard UI (`dgx-dashboard.service`) keeps serving. |
| Fabric ports unmanaged by NetworkManager | `ds4-switched-fabric-apply --network-manager` (`90-ds4-switched-fabric-unmanaged.conf`) | NetworkManager reads `conf.d` in name order and the last `unmanaged-devices` wins. A leftover `ds4-200g-unmanaged.conf` sorted last and left `enp1s0f0np0`/`enp1s0f1np1` managed, which flushes their manual addresses on carrier changes. The step moves the legacy override files to `/var/backups/ds4-fleet`. |
| `95-ds4-uplink-no-assume.conf` (`keep-configuration=no` on `enP7s7`) | same step | The initramfs turns the kernel `ip=` argument into `/run/netplan/enP7s7.yaml`. When carrier is already up as NetworkManager starts, it adopts that profile (gateway 10.20.0.1, no internet) instead of `ds4-uplink-wired`. The fleet-agent then cannot reach the hub. The FE nodes lose this race on every boot. Older nodes win it only on carrier timing. On sparkf the rule activates `ds4-speculation-link` (priority 300), as today. |
| `ds4-switched-fabric` and `ds4-rail2-fabric` scripts and timers | apply (assets) | The boot runs bring each rail's port up with 1024-entry rings, MTU 9000 and its fabric address. Rail 2 also takes its lossless QoS and turns the idle PCIe function of port 0 down ([FLEET_FABRIC.md](https://github.com/sparkpipe/datacenter/blob/main/network/FLEET_FABRIC.md)). The direct-pair units are retired since 2026-11-06. |
| `sparkpipe-hub-route.service` | apply (`LINKED_RANK_ASSET_SOURCES`, ranks 0-14) | Route to the hub through sparkf. Rank 15 is the hub gateway and has no unit. |
| DMA guard installed and armed | apply (`spark-dma-guard install --notify 192.168.50.4:5514`) | sysrq-b on the first CX-7 uncorrectable error or SMMU failure line. Audit requires `event=start mode=armed` in the current boot. The 7.0 kernel prints the same formats; a dry-run injection on spark7 on 2026-10-20 matched both the AER and the CMD_SYNC lines. |
| Hardware watchdog, recovery sysctls | apply (`/etc/systemd/system.conf.d/90-ds4-recovery.conf`, sysctl files), audited | `RuntimeWatchdogSec=10min`, `RebootWatchdogSec=5min`; `kernel.panic=60`, soft-lockup and hung-task panics, `vm.swappiness=10`. Without the watchdog the SBSA watchdog stays off and a hard hang never reboots. |
| SSH password and keyboard-interactive login off (`/etc/ssh/sshd_config.d/90-spark-hardening.conf`) | apply, audited (`sshd -T`) | Key login only, on the main sshd as on the emergency one. Apply refuses unless the node account holds at least two login keys besides the fleet recovery key, which root holds. With that key, the fleet has three independent ways in, such as the workstation, the owner's laptop and the recovery key. It then checks the whole configuration with `sshd -t` and reloads sshd. The audit fails on `sshd-passwordauthentication`, `sshd-kbdinteractiveauthentication` or `sshd-user-keys`. The file sorts after any `50-cloud-init.conf`, and sshd keeps the first value it reads, so the audit's `sshd -T` check is what proves the setting. |
| Emergency SSH on 2222, recovery key in root and Dropbear, GRUB recovery `ip=`, IPv4 PXE first | apply | The out-of-band and PXE rescue paths ([INCIDENT_RECOVERY_PLAYBOOK.md](https://github.com/sparkpipe/datacenter/blob/main/operations/INCIDENT_RECOVERY_PLAYBOOK.md)). The emergency sshd admits `root` and the `sparkemerg` account. The owner creates that account. The controller probes the port on the node name, then on `sparkN.local`. |
| Host firewall unit, RoCE QoS unit and script | apply (assets) | The firewall ruleset is private; apply refuses without it and the audit requires the unit enabled and active. fleet-agent refuses to start weightd unless `sparkpipe-roce-qos` is active (DSCP trust, PFC priority 3). PFC and the port buffers are set with iproute2's `dcb`. DSCP trust is the full 64-entry DSCP-to-priority map (DSCP >> 3), which `sparkpipe-dscp-trust` programs and checks with `dcb app`: mlx5 trusts DSCP exactly while that map is set and returns to PCP trust when it is flushed. |
| earlyoom `-m 2 -s 100 -r 5 --avoid sshd\|systemd\|init`, `user-1000.slice` limits, sysctls, `sch_fq_codel` | apply | Owner setting since 2026-11-02 (`-m 3` from 2026-10-07 killed K3 cold starts that end with 1.3-1.8 GB available; `-m 7` killed K3 twice). |
| Ceph: cephadm daemons run; host package units masked; `/var/log/ceph/<fsid>` owned 167:167; mon/mgr/osd units enabled; enabled units (enablement links) without a daemon directory disabled; start-after-ssh drop-ins | apply (`install_ceph_policy`, assets) | cephadm will not start a daemon without its log directory. A copied state tree once enabled a `crash` unit with no daemon. Stopped MDS or crash daemons may stay disabled. A directory without a cluster target or daemons (a leftover cluster) is ignored. The drop-ins order the cluster after ssh with 180-second timeouts, so Ceph can never block ssh. |
| `spark-osd-guard` (udev event and 2-minute scan), `95-ceph-osd-lvm.rules`, `ds4-ceph-warm` and its mount unit | apply (assets) | Repairs stale device-mapper tables after a USB enclosure re-enumerates. Gives the OSD logical volumes the container's ceph UID 167. Mounts the CephFS warm store. `ceph-osd-retry.service` is retired: its `ExecStart` named a file that did not exist on any node, and the OSD guard covers its job. |
| timesyncd to the hub, `restart-resolved`, fsck health timer, fstrim, persistent serial getty, `ssh.service` | apply | Fleet services every node already runs. timesyncd lists only the hub (192.168.50.4, then 10.10.250.2). With a public server in the list it fails over during a hub outage and never comes back: 15 nodes ran 26 ms off the hub on 2026-10-23. Apply restarts timesyncd when it is not on a hub server. |
| Dirty-page cap `/etc/sysctl.d/99-dirty-cap.conf` (`vm.dirty_bytes` 4 GiB, `vm.dirty_background_bytes` 512 MiB) | apply | The kernel's 20%/10% ratios are shares of dirtyable memory: about 3.8 GiB with a model's weights pinned, but about 24 GiB while memory is free (boot, model swaps, stagepack builds). That backlog must be written back to NVMe or CephFS before a large pinned allocation can proceed, which can stall it or end in an OOM kill or a hung-task reboot. The earlier node copy held a literal `\n` and a `kernel` prefix and never applied. The audit checks both live values. |
| Node layout roots `/home/sparkN/{sparkdata,srcdata,extnvme,kvcache}` | apply (`tools/spark_node_layout.json`) | Deployment and release tooling resolve paths against these roots. Apply creates any missing root owned by the node user (mode 0775) and leaves existing ones alone. The audit requires every root to be a directory on a writable filesystem. |
| Tool and build packages (`iperf3`, `fio`, `ninja-build`, `gh`, `exfatprogs`, `python3.12-dev`, `libnng-dev`, `libmbedtls-dev`, `libexpat1-dev`) | apply (`FLEET_TOOL_PACKAGES`) | Present on the older nodes; missing on the factory image. |
| Stale snap mount units removed | apply (`retire_stale_snap_units`) | Units whose snap file is gone fail at every boot and hide real failures. They arrived on the FE nodes with a copy of `/etc/systemd/system` from the old nodes. |
| SoC firmware with the full memory carve-out (MemTotal at least 127,000,000 kB) | operator, per vendor (below) | Old SoC firmware keeps about 2 GB. |
| GPU clock cap 2000 MHz (`F5`, `E4`) | `ops_hardware_policy.json` + hub `fleet-clockcap` timer | Canonical `2,000 MHz` Spark GPU clock cap under the monotonic `88.0 C` hysteresis / `91.0 C` preemptive shed / `93.0 C` hard-cutoff thermal envelope (`< 120.0 kW` `single_hot_tunnel` DC breaker). `fleet_post_reboot.sh` allows 15 minutes after boot for the timer. |

## Not in this repository

The repository is public. These files stay in the private coordination store
(`sparkpipe-coord/node-files`), or with the owner for secrets:

- the host firewall ruleset `/etc/spark-firewall.nft` (the unit is here);
- the ordered uplink failover tool `ds4_spark_uplink.py`, its monitor units and
  `/etc/ds4-uplink/config.json`, because they name the owner's Wi-Fi networks;
- `ds4-extnvme-link`, which adapts GPL-3.0 code;
- secrets: Wi-Fi PSKs and profiles, Ceph keyrings and `ds4warm.secret`,
  Tailscale state, the `sparkemerg` account and its keys.

## Replacing or adding a node

A node still on its factory image goes through
[NODE_BRINGUP.md](https://github.com/sparkpipe/datacenter/blob/main/operations/NODE_BRINGUP.md) first: first contact, keys and sudo,
headless, and the first upgrade. It then continues here at step 2.

1. **Owner:** rack and cable the node exactly like its predecessor (port 0 to
   `cisco0`, port 1 to the CRS804, the USB OSD enclosure moves with it). Create
   the first-boot user `sparkN` (uid 1000) with hostname `sparkN`. Authorize the
   workstation and hub keys, and give the user passwordless sudo.
2. **Firmware:** compare the node's ESRT against a node of the same vendor. If
   MemTotal is below the baseline, stage the vendor's SoC and EC capsules with a
   pinned `fwupdmgr install <device-id> <version>` (never the PD capsule, never
   `fwupdmgr update`). Set BootNext to the disk entry, because PXE is first, and
   reboot. The capsules take about 10 silent minutes. FE target on 2026-10-20:
   SoC `0x02009b0b`, EC `0x03000508`.
3. **Identity:** carry `/var/lib/ceph`, `/etc/ceph`, the SSH host keys, root's
   `authorized_keys`, the Tailscale state and `/etc/ds4-node-rank` from the
   retired node. Retire the old node first: rename it, delete its fleet network
   profiles, restart its avahi and DMA guard, and keep it off the fabric. A
   powered-on predecessor otherwise answers as `sparkN.local` and reports guard
   events under the old name.
4. **Private files and secrets:** place the firewall ruleset, the uplink failover
   set, the Wi-Fi profiles and `ds4-extnvme-link` with its unit from the
   coordination store, and the owner's secrets. Apply refuses to run without
   `/etc/spark-firewall.nft`. Apply creates the node layout roots.
5. **Fleet agent:** install the fleet agent and weightd as in
   [FLEET_RELEASE_RUNBOOK.md](https://github.com/sparkpipe/datacenter/blob/main/operations/FLEET_RELEASE_RUNBOOK.md#7-bootstrap-and-fleet_syncsh).
   Apply enables linger for the node user so its user units start at boot.
6. **Baseline:** run `apply` on the node alone, reboot, then run `audit` and
   `tools/fleet_post_reboot.sh sparkN`. Both must pass before the node serves.
7. **Ceph:** hold `ceph osd set noout` from spark0 around the swap. If the OSD
   does not start, run `ceph cephadm osd activate sparkN`.

If the fleet agent logs `SAFE MODE` after several short boots, clear it with
`cat /proc/sys/kernel/random/boot_id > ~/.fleet_agent_safe_clear` and restart
`fleet-agent`.

## Open decisions

- **apt-daily:** spark0-6 mask `apt-daily.service` and `apt-daily-upgrade.service`;
  sparka-f and the FE nodes do not. Pick one.
- **GRUB serial terminal:** spark0-6 have it; sparka-f and the FE nodes do not.
- **Kernel and driver:** the FE nodes run 7.0.0-1019 with 580.178.04; the older
  nodes run 6.17.0-1026/1029 with 580.159/173. Label FE results in any A/B.
- **Offline Ceph host:** `lima-mds-macstudio` (10.20.0.2, a Lima VM on the Mac
  Studio) is still in the cephadm host list, Offline. It once served the MDS
  that the sparks reached at `10.10.100.2` through a host route. Both MDS
  daemons now run on the hub at 192.168.50.4, so the route was removed on
  2026-10-23. Removing the host from Ceph is the owner's call.
- **sparkf emergency path:** sparkf's `enP7s7` is the 10 GbE hub link, so it has no wired management address. The workstation resolves `sparkf` to Tailscale, where port 2222 is closed, and `sparkf.local` to an IPv6 link-local address. The controller's emergency probe therefore also tries the node's LAN address, `192.168.50.(128 + rank)`, which sparkf holds on its Wi-Fi.

## Six-Pillar Operational Specifications (`Family F` & Deployment Ledger)

All thresholds and state machines governing this baseline are formalized without magic constants in [`docs/FLEET_SIX_PILLAR_SPECS.md`](FLEET_SIX_PILLAR_SPECS.md), [`deployment/INVARIANTS.md`](../deployment/INVARIANTS.md), [`tools/fleet/ops_hardware_policy.json`](../tools/fleet/ops_hardware_policy.json), and [`tools/devcycle/spark_fleet_pillars.h`](../tools/devcycle/spark_fleet_pillars.h):

- **Brickproof Zero-CUDA, Zero-RAID & Zero-Symlink Baseline (`F1`, `F2`):** `0` `libcuda`/`libcudart`/`libcublas`/`libnccl` links in Direct-NVRM/`SKL2` binaries and receipts, `0` RAID mounts in serving/staging roots, `>= 104` static `1 GiB` hugepages (`MemTotal >= 127,000,000 kB`), `0` symbolic links or hardlink aliases (`nlink == 1`) inside data or release roots (`tests/test_no_symlinks.py`, `fleet_verify_node_baseline`, `fleet_verify_no_symlinks`).
- **Unified `114,688 MiB` Ledger & Verified Cgroup/Device Release (`F3`, `E31`, `E32`):** `spark_queue` jobs (`TTL <= 900 s`) and persistent engines share one `114,688 MiB` reservation ceiling; release requires both `cgroup_procs_alive == 0` and `active_device_ops == 0` (`spark_ledger_reserve`, `spark_ledger_release_verified`).
- **Zero-Drift `MANIFEST` Provenance & Independent Gates (`F4`, `E33`, `E34`):** Clean 40-hex commit SHA + 64-hex SHA-256 `MANIFEST` and pack digests outside `refactor_freeze`, with non-waivable parallel CI and Spark hardware gates (`fleet_verify_release_manifest`, `fleet_verify_independent_gates`).
- **Monotonic `2,000 MHz` Thermal Governor & `< 1.8 s` Dual-Slot Weight Flip (`F5`, `E4`, `T6`):** `2,000 MHz` GPU clock cap, `88.0 C` hysteresis recovery floor, `91.0 C` preemptive load shed, `93.0 C` latched hard cutoff, `< 70.0 C` NVMe guard (`83.0 C` `WCTEMP`), `< 120.0 kW` DC breaker (`fleet_thermal_governor_step`), and `<= 1,800 ms` checksum-verified inactive-slot weight flip with exact rollback on partial faults (`spark_actor_slot_flip`).
- **`omen5090` Cold Isolation, Protected Lanes, M5-Ultra Partition & Audited MCP (`F6`..`F10`, `M12`):** `omen5090` holds `0` hot TCP listeners and `flock`-serialized `dcraid5` `.zst` CAS sync (`fleet_verify_omen5090_cold`, `memcore_cold_archive_flock_sync`); `Fleet 5` (`kllm-5.4-fleet5`) and `lenovo9` prefill are fenced (`fleet_policy_check_protected_lanes`); `m5u0..m5u1` run SKL2 Metal 4 only while `m5u2..m5u7` run Plane-C Lean 4 / Rocq 9 proofs only (`fleet_schedule_apple_role`); Tool-Mediator MCP dispatches are lease-checked, replay-idempotent, and bounded to `<= 960 B` digests (`mcp_mediator_dispatch_audited`, `mcp_shadow_manager_emit_digest`).
