# Node baseline

Every fleet node (`spark0` to `sparkf`), staged datacenter Spark (`spark10` and
above across the `192 -> 512` Spark buildout), Lenovo GB10 node (`lenovo7`,
`lenovo8`, `lenovo9`), Quad-RTX-5090 Spine workstation (`quad5090-1`,
`quad5090-2`), datacenter/office primary workstation (`omen5090`, `rtx5090`),
dual-GPU ProArt / eGPU host, and M5 Ultra node (`m5u0` to `m5u7`, expanding to
`26x` M5 Ultra) runs one brickproof infrastructure-as-code policy. The
repository is its only source:

- [`tools/devcycle/ds4_spark_brickproof.py`](../tools/devcycle/ds4_spark_brickproof.py)
  installs it from a git ref (`apply`), verifies it (`audit`), safely prunes
  orphaned scratch below the `85%` disk ceiling (`prune-scratch`), and
  serializes NVMe-staged RAID corpus flushes (`raid-flush`). Apply runs a canary
  first, then the rest. Audit is read-only apart from staging its payload in
  `/tmp`.
- [`tools/fleet/run_1h_thermal_soak.py`](../tools/fleet/run_1h_thermal_soak.py)
  executes and certifies the mandatory `>= 60-minute` (`>= 3,600 s`) continuous
  Gate S1 (pure GPU full-duty) and Gate S2 (combined GPU + multi-core CPU/memory)
  thermal soaks under the `< 93.0 C (GB10 VBIOS 95.0 C Max Operating - 2.0 C; NVMe < 70.0 C)` thermal cutoff and `120.0 kW` Spark breaker
  ceiling (`150.0 kW` facility envelope).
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

# Dry-run the >= 60-minute Gate S1 + Gate S2 thermal soak plan (Fleet B prefill excluded during RMA window)
python3 tools/fleet/run_1h_thermal_soak.py --gate all --duration-sec 3600 --dry-run
```

Apply changes boot behaviour (masks, GRUB, the EFI order, the initramfs). Run
it on one node, reboot that node, and audit it before the others.

Nodes from `spark10` up belong to later fleets and are staged. The same tool
gives them the network-independent part of this policy, with no Ceph, fabric,
hub or management-network items
([NODE_BRINGUP.md, step 7](https://github.com/sparkpipe/datacenter/blob/main/operations/NODE_BRINGUP.md#7-hand-off-to-the-baseline)).

## Mandatory 6-Point Brickproof Node Configuration Runbook

Every online host across the datacenter and main office is continuously audited
and converged against six non-negotiable operational invariants:

1. **4-Key Passwordless Pubkey SSH Everywhere**:
   - Every node's `authorized_keys` (`root` and the operational admin account)
     must include all four required public keys: **(1) Mac Studio
     (`macstudio`)**, **(2) MacBook Air**, **(3) MacBook Pro**, and **(4) the
     shared Project/Fleet automation and recovery pubkey**.
   - Password and keyboard-interactive authentication stay disabled
     (`PasswordAuthentication no`, `KbdInteractiveAuthentication no`); any
     `Permission denied (publickey)` or concatenated-key drift (such as
     `lenovo7`, `lenovo8`, `lenovo9`) or residual password authentication on
     Spine workstations (`quad5090-1`, `quad5090-2`) is remediated through
     version-controlled baseline convergence.
2. **IPv4 PXE Network Boot Prioritized First in EFI**:
   - EFI `BootOrder` (`efibootmgr`) prioritizes **IPv4 PXE network boot ahead of
     local NVMe** (paired with `ds4_parallel_pxe_rescue.py`; Dell F7 one-time
     boot menu documented in `INCIDENT_RECOVERY_PLAYBOOK.md`) so a damaged local
     OS image never bricks a remote node.
3. **Backup Emergency SSH on `:2222` (Zero `pam_nologin` Lockout)**:
   - An independent emergency SSH daemon (`ssh-emergency.service` /
     `sshd-emergency.service`) listens on TCP `:2222` (`PermitRootLogin
     prohibit-password`, `AllowUsers root sparkemerg`) with `UsePAM no` and a
     dedicated `/etc/pam.d/sshd-emergency` stack **omitting `pam_nologin.so`**,
     guaranteeing `:2222` accepts key login even while `systemd-user-sessions`
     holds `/run/nologin` during stalled early boot.
4. **Zero Boot-Time Lockups Blocking `sshd`**:
   - Every non-root data mount in `/etc/fstab` must carry
     `nofail,x-systemd.device-timeout=10s` and `fs_passno=0` so missing drives
     or multi-hour `fsck` passes never drop the host into an unreachable
     emergency shell.
   - Default target is `multi-user.target` with `plymouth-quit-wait.service`
     masked.
   - Hang-prone optional units are masked (`systemd-networkd-wait-online.service`,
     `rbdmap.service`, `nvmf-autoconnect.service`, `open-iscsi.service`,
     `iscsid.service`, `srp_daemon.service`, `srptools.service`,
     `cloud-init.service`, `cloud-init-local.service`, `cloud-config.service`,
     `cloud-final.service`, `pollinate.service`,
     `nvidia-spark-run-apt-upgrade-once.service`,
     `nvidia-spark-mlnx-firmware-manager.service`); `dgx-dashboard-admin.service`
     is disabled and guarded by a systemd drop-in; Ceph and RoCE fabric units
     are ordered outside the `sshd` critical boot path.
   - ARM SBSA hardware watchdog (`RuntimeWatchdogSec=10min`,
     `RebootWatchdogSec=5min`), `spark-dma-guard`, `earlyoom -m 2`, dirty-page
     writeback caps (`vm.dirty_bytes=4294967296`,
     `vm.dirty_background_bytes=536870912`), `104x1G` static hugepages on
     kLLM/serving profiles, and the `2200 MHz` Spark GPU clock cap are armed.
5. **Continuous Disk Pruning (`< 85%` Utilization Ceiling)**:
   - Automated scratch hygiene (`ds4_spark_brickproof.py prune-scratch`) purges
     orphaned `/tmp` and `/var/tmp` build directories, core dumps, unreferenced
     conversion scratch, and rotated logs while refusing to touch protected
     model weights or corpus directories, keeping filesystems (including
     `rtx5090:/srv/workspace`, `rtx5090:/mnt/cold-raid6`, `lenovo7:/`, and
     `m5u0`) strictly below `85%` utilization.
6. **`flock`-Serialized RAID Updates for the `~100 TB` `kLLM 6.0` Corpus**:
   - Concurrent unserialized writes to RAID5/RAID6 arrays cause severe parity
     read-modify-write thrashing and multi-minute I/O stalls, and **RAID arrays
     are strictly forbidden in active inference paths (`exit 67`)**.
   - All corpus updates stage on local NVMe first and flush sequentially under
     mandatory exclusive `flock` locks:
     - Datacenter **`dcraid5`** (`70+ TB` / `77 TB` on `omen5090`):
       `flock --exclusive /tmp/dc-raid5-write.lock`
     - Main-office **`cold-raid5`** (`88 TB`) and **`cold-raid6`** (`59 TB`) on
       `rtx5090` (`8 Gbps` WAN, `>16 TB` NVMe staging):
       `flock --exclusive /tmp/cold-raid5-write.lock`
     - Main-office **`sneakerraid`** (`77 TB`, filling at main office for
       physical transport and direct datacenter workstation attachment once
       full): `flock --exclusive /var/lock/sneakerraid.lock` plus SHA-256
       manifest verification prior to physical transport.

## Master Hardware, Switch Fabric & Electrical Capacity (`192 -> 512` Sparks)

| Subsystem | Verified Hardware & Topology Specification | Operational Rule & Rollout Schedule |
|---|---|---|
| Office & DC Primary Workstations | Main-office `rtx5090`: `8 Gbps` WAN internet, `>16 TB` NVMe, `cold-raid5` (`88 TB`), `cold-raid6` (`59 TB`), `sneakerraid` (`77 TB`) filling. Datacenter `omen5090`: fronts `dcraid5` (`77 TB`). Quad-RTX-5090 Spine boxes (`quad5090-1`, `quad5090-2`): `4x RTX 5090`, `256 GB` RAM, and `32 TB` NVMe (`4x 8 TB` Samsung 9100 PRO) each. | Use `rtx5090` `8 Gbps` pipe for external dataset/model pulls; physically transport and direct-attach `sneakerraid` at DC after SHA-256 manifest verification. |
| Active Faults & `~10-Day` RMA Window | 1 Spark experiences an hourly `100 Gbps` link disconnect (RMA replacement arriving in `~10 days`). `lenovo9` currently completes Fleet B (`0xb` / Fleet 11). | **Fleet B cannot run high-intensity prefill** until the `~10-day` RMA Spark arrives, replaces the faulty unit, and restores `lenovo9` to the Spine. |
| Cisco `9336` (`N9K-C9336C-FX2`) Plane B Spine Pair | First half arrives next week. Doubles per-Spark bandwidth (`100 -> 200 Gbps` intra-pod for long prefill) and connects all `16x` Pods (`2` Fleets/Pod) at `2x 100 Gbps` per Spine switch = `400 Gbps` between any two Pods. | `8` extra Spine ports (after `32` pod ports/spine): `3x` Lenovo (post-RMA), `2x` Quad-5090, `1x` `omen5090`, and `2x` to overflow Cisco `9232` (`N9K-C9232C`) enabling `30x` additional 1-hop devices. |
| Plane C (`Cisco 93108`), OOB & Security | `93108` leaf switches `2x` cross-connect across the aisle to their counterpart leaf; 4th-rank switches (other than root `93108`) `2x` connect to the leaf pair. Dedicated `100 Mbps` switch OOB; modern WAN gateway; **Cisco Firepower `4150` (`FPR4150`)**. | High non-inference bisection across all nodes; `FPR4150` enforces dynamic per-customer fleet segmentation when secondary public rentals open. |
| Auxiliary GPUs & Next-Month M5 Ultra | `7x` spare RTX `5080` + `2x` spare RTX `5090` across `1x` eGPU + `4x` dual-GPU ProArt boxes (`2x 5080+5080`, `2x 5080/5090`). `+18x` M5 Ultra (`512 GB` each) arriving next month (expanding `8x 256 GB` M5U to `26x` M5U total). | Onboard all 4 ProArts + eGPU into Tailscale and the 6-point brickproof baseline; pre-provision switch ports and power for `+18x 512 GB` M5 Ultras. |
| Max Electrical Capacity (`512` Sparks) | `192` active DC Sparks + `320` incoming Sparks = `512` Sparks hits the **`120.0 kW` Spark breaker ceiling** (`150.0 kW` total facility electrical envelope). | Legacy `20 kW` / `30 kW` office breaker constants are permanently retired; enforce `120.0 kW` Spark breaker telemetry and `< 93.0 C (GB10 VBIOS 95.0 C Max Operating - 2.0 C; NVMe < 70.0 C)` hard thermal cutoff. |

## M5 Ultra 3-Pillar Fleet Assignment & Plane-C Baseline (`8x 256 GB -> 26x`)

All online Apple Silicon M5 Ultra hosts (`m5u0..m5u7`, `256 GB` unified RAM each, expanding next month with `+18x 512 GB` M5 Ultra units to `26x` M5 Ultra total) are governed by the 6-point brickproof baseline (4-source passwordless pubkey SSH, `:2222` emergency `sshd` launchd service without `pam_nologin`, `< 85%` `/System/Volumes/Data` ceiling, and Plane-C `Cisco 93108` + Tailscale dual-path reachability) and partitioned across three strict workload pillars:

| M5 Ultra Slice | Hardware Envelope | Reserved Workload Pillar |
|---|---|---|
| `m5u0..m5u1` (`2x` hosts) | `256 GB` unified RAM each, Metal 3.1 / 4.0 | **`SKL2 Compiler Kernel Optimization`** — dedicated Metal 3.1/4.0 shader compilation, microbenchmarking, and deterministic CI gates. |
| `m5u2..m5u7` (`6x` hosts) | `256 GB` unified RAM each (`1.5 TB` aggregate) | **`native bughunter`** (Lean4 / Rocq / ASan formal & sanitizer verifier farm) + **`native memcore`** (`256 GB` unified-RAM `10M`-token episodic replay). |
| `m5u8..m5u25` (`+18x` next month) | `512 GB` unified RAM each (`9.0 TB` aggregate) | High-capacity `512 GB` Plane-C expansion for `kLLM 6.0` exocortex, `memcore` long-horizon replay, and formal verification shards. |

## Pinned 24/7 Assistant Pool Quarantine & Stale `*-residentd` Hygiene

- **Pinned `4x dsv4.1-1214` Pool (`dsv41_flash_a`, `:18912`) Quarantine Policy**: Any rank in a 24/7 pinned assistant slice (such as `spark7b` at `100.105.179.40` / `10.10.205.31` in `spark78..spark7b`) that goes offline across Tailscale and the `100 Gbps` RoCEv2 fabric (`100%` packet loss, requiring OOB/PDU recovery) or exhibits the recurring hourly `100 Gbps` link disconnect (`~10-day` RMA window) is automatically quarantined out of the 24/7 pinned pool via `evaluate_pinned_pool_quarantine` in `tools/devcycle/ds4_spark_brickproof.py` and replaced by a verified healthy spare Spark on the same leaf switch (`ciscod` `10.10.205.0/24`) so `dsv41_flash_a` maintains `4/4` stable ranks.
- **Stale Crash-Looping `*-residentd` Cleanup (`no_lane=20`)**: Orphaned model-residency units left behind from retired slice assignments (such as `minimax_m31_flash-residentd.service` crash-looping with `no_lane=20` on `spark79` and `spark7a`) are detected and disabled cleanly via `find_stale_crashloop_residentd_units` and `remediate_stale_residentd_units` in `tools/devcycle/ds4_spark_brickproof.py` (`systemctl disable --now` + `systemctl reset-failed`), preserving active leased/serving units untouched.

## Mandatory `>= 1-Hour` (`>= 60 min`) Thermal Soak Protocol

A short `46.0 s` GPU burn (`task_0337`: `174` GPUs, `11.95 kW` GPU die /
`25.78 kW` wall, tripping `93.0 C (VBIOS-derived; retired legacy 72.0 C)` on `sparka2`, `sparkcc`, `sparkc7`,
`lenovo7`, `sparka3`) does not reach heatsink or aisle thermal equilibrium and
omits `kLLM 6.0` multi-core CPU/exocortex heat. `tools/fleet/run_1h_thermal_soak.py`
enforces two sequential `>= 60-minute` (`>= 3,600 s`) certification gates:

- **Soak Gate S1 (Lower Bound — Pure GPU Full-Duty Soak)**: `>= 60 minutes`
  (`>= 3,600 s`) continuous full-load `skl2` GEMM/RoCEv2 GPU soak across active
  fleets sustaining `>= 85%` roofline TFLOP/s, keeping `100%` of nodes
  `< 93.0 C (GB10 VBIOS 95.0 C Max Operating - 2.0 C; NVMe < 70.0 C)` (`< 69.0 C` steady-state target) and Spark wall power `< 120.0 kW`.
- **Soak Gate S2 (Production Envelope — Combined GPU + Multi-Core CPU Soak)**:
  `>= 60 minutes` (`>= 3,600 s`) simultaneous GPU (`>= 85%` roofline TFLOP/s)
  plus multi-core CPU/memory (`>= 70%` duty target) soak matching full
  `kLLM 6.0` training + `bughunter` + `memcore` duty cycles with `0` thermal
  trips (`< 93.0 C (GB10 VBIOS 95.0 C Max Operating - 2.0 C; NVMe < 70.0 C)`), `< 120.0 kW` wall power, `0` unhandled `100 Gbps` link
  drops, and Fleet B excluded from high-intensity prefill until the RMA Spark
  restores `lenovo9` to the Spine.

## What the baseline holds

| Item | Installed by | Why |
|---|---|---|
| `multi-user.target` default, `plymouth-quit-wait.service` masked | apply (`set-default`, mask list) | The factory DGX OS image boots `graphical.target`. Its splash wait never ends, so `multi-user.target` is never reached and every unit ordered after it, including the DMA guard, never starts (spark7/8/9, 2026-10-20). |
| Factory boot units masked: rbdmap, nvmf-autoconnect, open-iscsi, iscsid, srp_daemon, srptools, cloud-init (4), pollinate, nvidia-spark-run-apt-upgrade-once, nvidia-spark-mlnx-firmware-manager, systemd-networkd-wait-online | apply (`OPTIONAL_BOOT_UNITS`) | Boot work the fleet does not use. srp_daemon is an RDMA consumer on every port. Apply refuses while remote storage is configured. The firmware manager flashes the ConnectX-7 at any boot with a cable attached: version 6.0.1-1 wrote 28.50.1002 over the fleet's 28.45.4028 on spark17 (2026-11-19). |
| Non-blocking `/etc/fstab` data mounts (`nofail,x-systemd.device-timeout=10s`, `fs_passno=0`) | apply / audit (`canonical_fstab`, `audit_fstab_nonblocking`) | Prevents missing external NVMe/RAID enclosures or boot-time `fsck` runs from dropping headless nodes into emergency mode before `sshd` starts. |
| `dgx-dashboard-admin.service` disabled and stopped, kept off by `dgx-dashboard-admin.service.d/sparkpipe-off.conf` | apply (assets, `stop_vendor_update_service`) | The DGX Dashboard admin runs NVIDIA's update check every hour: `apt-get update`, a self-upgrade of `nvidia-spark-ota-check`, and `mstflint -d <ConnectX-7> q`. `mstflint_access` keeps the device nodes it made at boot after the ConnectX-7 hotplug driver powers an uncabled card off. After a hot cable insert, the next check used a stale node and the kernel oopsed on spark16, spark18 and spark1b (2026-11-19). The watchdog reset left each one at its lowest CPU and GPU clocks until an AC power cycle. The unit file lives in `/etc/systemd/system`, so it cannot be masked, and the package's postinst enables and starts it on every upgrade. The drop-in's `ConditionPathExists` names a file that does not exist, so no start runs. The dashboard UI (`dgx-dashboard.service`) keeps serving. |
| Fabric ports unmanaged by NetworkManager | `ds4-switched-fabric-apply --network-manager` (`90-ds4-switched-fabric-unmanaged.conf`) | NetworkManager reads `conf.d` in name order and the last `unmanaged-devices` wins. A leftover `ds4-200g-unmanaged.conf` sorted last and left `enp1s0f0np0`/`enp1s0f1np1` managed, which flushes their manual addresses on carrier changes. The step moves the legacy override files to `/var/backups/ds4-fleet`. |
| `95-ds4-uplink-no-assume.conf` (`keep-configuration=no` on `enP7s7`) | same step | The initramfs turns the kernel `ip=` argument into `/run/netplan/enP7s7.yaml`. When carrier is already up as NetworkManager starts, it adopts that profile (gateway 10.20.0.1, no internet) instead of `ds4-uplink-wired`. The fleet-agent then cannot reach the hub. The FE nodes lose this race on every boot. Older nodes win it only on carrier timing. On sparkf the rule activates `ds4-speculation-link` (priority 300), as today. |
| `ds4-switched-fabric` and `ds4-rail2-fabric` scripts and timers | apply (assets) | The boot runs bring each rail's port up with 1024-entry rings, MTU 9000 and its fabric address. Rail 2 also takes its lossless QoS and turns the idle PCIe function of port 0 down ([FLEET_FABRIC.md](https://github.com/sparkpipe/datacenter/blob/main/network/FLEET_FABRIC.md)). The direct-pair units are retired since 2026-11-06. |
| `sparkpipe-hub-route.service` | apply (`LINKED_RANK_ASSET_SOURCES`, ranks 0-14) | Route to the hub through sparkf. Rank 15 is the hub gateway and has no unit. |
| DMA guard installed and armed | apply (`spark-dma-guard install --notify 192.168.50.4:5514`) | sysrq-b on the first CX-7 uncorrectable error or SMMU failure line. Audit requires `event=start mode=armed` in the current boot. The 7.0 kernel prints the same formats; a dry-run injection on spark7 on 2026-10-20 matched both the AER and the CMD_SYNC lines. |
| Hardware watchdog, recovery sysctls | apply (`/etc/systemd/system.conf.d/90-ds4-recovery.conf`, sysctl files), audited | `RuntimeWatchdogSec=10min`, `RebootWatchdogSec=5min`; `kernel.panic=60`, soft-lockup and hung-task panics, `vm.swappiness=10`. Without the watchdog the SBSA watchdog stays off and a hard hang never reboots. |
| 4-source SSH pubkey policy & password/keyboard-interactive login off (`/etc/ssh/sshd_config.d/90-spark-hardening.conf`) | apply, audited (`sshd -T`, `classify_authorized_keys_roles`) | Key login only, on the main sshd as on the emergency one, requiring Mac Studio, MacBook Air, MacBook Pro, and the Project/Fleet recovery key. Apply refuses unless the node account holds at least two login keys besides the fleet recovery key, validates with `sshd -t`, and reloads sshd. |
| Emergency SSH on 2222 (`/etc/pam.d/sshd-emergency` without `pam_nologin.so`), recovery key in root and Dropbear, GRUB recovery `ip=`, IPv4 PXE first | apply (`install_sshd_config`, `install_efi_boot_order`) | The out-of-band and PXE rescue paths ([INCIDENT_RECOVERY_PLAYBOOK.md](https://github.com/sparkpipe/datacenter/blob/main/operations/INCIDENT_RECOVERY_PLAYBOOK.md)). Emergency sshd admits `root` and `sparkemerg` on `:2222` with `UsePAM no` and a `pam_nologin`-free `/etc/pam.d/sshd-emergency` guard so `/run/nologin` never blocks rescue access. |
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
| GPU clock cap 2200 MHz | the hub `fleet-clockcap` timer, runtime only | spark5 power workaround (owner, 2026-10-12). `fleet_post_reboot.sh` allows 15 minutes after boot for the timer. |

## Not in this repository

The repository is public. These files stay in the private coordination store
(`sparkpipe-coord/node-files`), or with the owner for secrets:

- the host firewall ruleset `/etc/spark-firewall.nft` (the unit is here);
- the ordered uplink failover tool `ds4_spark_uplink.py`, its monitor units and
  `/etc/ds4-uplink/config.json`, because they name the owner's Wi-Fi networks;
- `ds4-extnvme-link`, which adapts GPL-3.0 code;
- secrets: Wi-Fi PSKs and profiles, Ceph keyrings and `ds4warm.secret`,
  Tailscale state, the `sparkemerg` account and its keys, BMC passwords, and
  Cisco Firepower `4150` (`FPR4150`) credentials.

## Replacing or adding a node

A node still on its factory image goes through
[NODE_BRINGUP.md](https://github.com/sparkpipe/datacenter/blob/main/operations/NODE_BRINGUP.md) first: first contact, keys and sudo,
headless, and the first upgrade. It then continues here at step 2.

1. **Owner:** rack and cable the node exactly like its predecessor (port 0 to
   `cisco0`, port 1 to the CRS804, the USB OSD enclosure moves with it). Create
   the first-boot user `sparkN` (uid 1000) with hostname `sparkN`. Authorize all
   4 required SSH public keys (Mac Studio, MacBook Air, MacBook Pro, and
   Project/Fleet recovery key), and give the user passwordless sudo.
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
  daemons now run on the hub at 192.168.50.4, so the route was removed.

## 100 Gbps Pod Management Fallback (Unlatched / Missing RJ45 Resilience)
- Dual pod-head gateways per 100G L2 pod enable `net.ipv4.ip_forward=1` and `MASQUERADE` on `enP7s7`.
- Every pod Spark installs fallback `default via <pod_gw> dev enp1s0f0np0 metric 900` (`910` secondary), `resolvectl dns enp1s0f0np0 1.1.1.1 8.8.8.8`, `UseDNS no`, and coordinator `ProxyJump` aliases (`sparkXX-100g`) so popped or unlatched RJ45 cables never hang SSH or drop `tailscaled`.

## Spine 100 Gbps Memcore/CAS vs Non-100G Cold Storage
- `quad5090-1` (`172.30.0.36` / `100.84.14.59`) and `quad5090-2` (`172.30.3.235` / `100.110.88.108`) (`256 GB` RAM, `32 TB` NVMe each, `100 Gbps` Spine) are the official Spine-resident hosts for unified `memcore` and Raw NVMe CAS.
- `omen5090` does **not** have `100 Gbps` and is restricted strictly to low-bandwidth `flock`-serialized `dcraid5` cold storage and lightweight bus duties.


### 4-Zone VBIOS-Grounded Thermal Soak Topology
- **GB10 VBIOS Thermal Thresholds**: `95.0 C` Max Operating (`T.Limit = 0 C` on VBIOS `9A.0B.1E.00.00`; `96.0 C` on Lenovo `9A.0B.0F.00.16` with `-2 C` Slowdown / `-5 C` Shutdown); software guard set at `93.0 C` (`VBIOS Max Operating - 2.0 C`) plus live `hw_thermal_slowdown` / `sw_thermal_slowdown` checks and NVMe composite `< 70.0 C` (`13.0 C` below `id-ctrl` `wctemp = 83.0 C / 356 K`).
- **4 Physical Zones**: DC `tunnel_A_fleets_1_4` (`spark10..spark4f`), DC `tunnel_B_fleets_5_8` (`spark50..spark8f`), and DC `tunnel_C_fleets_9_12` (`spark90..sparkcf`) governed by the `< 120.0 kW` datacenter Spark breaker ceiling, plus Main-Office `office_fleet0_window_exhaust` (`spark0..sparkf`, 16 Sparks on office table with unsealed window exhaust fan and open next-room intake) on its separate office electrical domain.
