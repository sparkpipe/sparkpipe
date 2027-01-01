import base64
import errno
import importlib.util
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "devcycle" / "ds4_spark_brickproof.py"
SPEC = importlib.util.spec_from_file_location("ds4_spark_brickproof_audit",SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

FSID = MODULE.CEPH_CLUSTER_FSID
PUBLIC_KEY = (ROOT / "tools" / "devcycle" / "sparkpipe_fleet_root.pub").read_text().strip()


def login_key(seed: int) -> str:
    key_type = b"ssh-ed25519"
    blob = base64.b64encode(struct.pack(">I",len(key_type)) + key_type + bytes([seed]) * 32).decode("ascii")
    return(f"ssh-ed25519 {blob} login-{seed}")


USER_KEYS = f"{login_key(1)}\n{login_key(2)}\n"
SSHD_EFFECTIVE = "port 22\npasswordauthentication no\nkbdinteractiveauthentication no\npubkeyauthentication yes\n"
FLEET_NETWORK_MANAGER = """[keyfile]
unmanaged-devices=interface-name:enp1s0f0np0;interface-name:enp1s0f1np1;interface-name:enP2p1s0f0np0;interface-name:enP2p1s0f1np1
[device-ds4-uplink-wired]
match-device=interface-name:enP7s7
keep-configuration=no
"""
FACTORY_NETWORK_MANAGER = """[keyfile]
unmanaged-devices=interface-name:enP2p1s0f0np0;interface-name:enP2p1s0f1np1
"""
EFI = """BootCurrent: 0004
BootOrder: 0002,0004
Boot0002* UEFI: PXE IPv4 Realtek PCIe 10 GBE Family Controller\tPcieRoot(0x7)
Boot0004* ubuntu\tHD(1,GPT,x)/File(\\EFI\\ubuntu\\shimaa64.efi)
"""


class Node:
    def __init__(self,node: str = "spark3") -> None:
        self.node = node
        self.rank = None if MODULE.node_is_staged(node) else MODULE.spark_rank(node)
        self.fsids = [] if self.rank is None else [FSID]
        self.commands = {
            "sysctl -n vm.swappiness":"10","sysctl -n kernel.panic":"60","sysctl -n kernel.softlockup_panic":"1",
            "sysctl -n kernel.hung_task_panic":"1","sysctl -n net.core.default_qdisc":"fq_codel",
            "pgrep -af earlyoom":"812 /usr/bin/earlyoom -m 2 -s 100 -r 5 --avoid sshd|systemd|init",
            "modinfo -F filename sch_fq_codel":"/lib/modules/x/sch_fq_codel.ko","readlink -f /boot/initrd.img":"/boot/initrd.img-x",
            "efibootmgr -v":EFI,"ss -ltn":"LISTEN 0 128 0.0.0.0:2222 0.0.0.0:*","findmnt -n -o OPTIONS /":"rw,relatime",
            "hostname -s":node,"uname -r":"6.17.0-1026-nvidia","systemctl is-system-running":"running",
            "systemctl --failed --no-legend --plain":"","systemctl get-default":"multi-user.target",
            "journalctl -b -u spark-dma-guard.service -o cat --no-pager":f"SPARK-DMA-GUARD host={node} event=start mode=armed",
            "NetworkManager --print-config":FLEET_NETWORK_MANAGER,
            "nmcli -t -f NAME,DEVICE connection show --active":"ds4-uplink-wired:enP7s7",
            "ip -4 route show default":"default via 192.168.50.1 dev enP7s7 proto static metric 10",
            "timedatectl show-timesync -p ServerName --value":"192.168.50.4","timedatectl show -p NTPSynchronized --value":"yes",
            "systemctl show -p RuntimeWatchdogUSec --value":"10min","systemctl show -p RebootWatchdogUSec --value":"5min",
            f"loginctl show-user {node} -p Linger --value":"yes",
            "sysctl -n vm.dirty_bytes":"4294967296","sysctl -n vm.dirty_background_bytes":"536870912",
            "/usr/sbin/sshd -T":SSHD_EFFECTIVE,
        }
        self.user_keys = USER_KEYS
        for root in ("extnvme","kvcache","sparkdata","srcdata"):
            self.commands[f"findmnt -rn -T /home/{node}/{root} -o TARGET,SOURCE,FSTYPE,OPTIONS"] = "/ /dev/nvme0n1p2 ext4 rw,relatime"
        self.unit_states = {unit:"masked" for unit in MODULE.OPTIONAL_BOOT_UNITS}
        self.unit_states.update({unit:"enabled" for unit in (
            "serial-getty@ttyS0.service","sparkpipe-fsck-health.timer","ds4-switched-fabric.timer","ds4-rail2-fabric.timer",
            "ssh.service","spark-dma-guard.timer","spark-osd-guard-scan.timer","restart-resolved.service","ds4-ceph-warm-mount.service",
            "sparkpipe-hub-route.service","spark-firewall.service","sparkpipe-roce-qos.service","chrony.service",f"ceph-{FSID}@osd.3.service",
        )})
        self.unit_states.update({"fstrim.service":"static","fstrim.timer":"enabled","ds4-switched-fabric.service":"static","ds4-rail2-fabric.service":"static","sparkpipe-fsck-health.service":"static"})
        self.memtotal = 127600808
        self.sta_unsync = True
        self.chrony_conf = "pool ntp.ubuntu.com iburst\nmakestep 1 3\n"
        self.chrony_dropins: dict[str,str] = {}
        self.no_ec_rtc_grub = MODULE.NO_EC_RTC_GRUB_DROPIN
        self.drift: list[str] = []
        self.enabled_instances = ["osd.3"]
        self.missing_packages: set[str] = set()
        self.firewall = True
        self.running_kernel = "6.17.0-1026-nvidia"
        self.missing_module_trees: set[str] = set()
        self.unloaded_modules: set[str] = set()
        self.ceph_log_owner = f"{MODULE.CEPH_UID}:{MODULE.CEPH_UID}"

    def command(self,argv: list[str],timeout: int = 120,check: bool = True) -> str:
        key = " ".join(argv)
        if argv[0] == "lsinitramfs":
            return("root/.ssh/authorized_keys")
        return(self.commands.get(key,""))

    def run(self,argv: list[str],**_kwargs: object) -> object:
        return(mock.Mock(returncode=0,stdout=b"",stderr=b""))

    def service_value(self,unit: str,name: str) -> str:
        if name == "ActiveState":
            return("active")
        if unit == "user-1000.slice":
            return({"MemoryHigh":str(100 * 1024**3),"MemoryMax":str(108 * 1024**3),"MemorySwapMax":"0"}[name])
        if name == "TimeoutStartUSec":
            return("15s")
        return("")

    def read_optional(self,path: Path) -> str:
        text = str(path)
        if text == "/etc/modules-load.d/90-ds4-network.conf":
            return(MODULE.KERNEL_MODULES_LOAD)
        if text in ("/root/.ssh/authorized_keys","/etc/dropbear/initramfs/authorized_keys"):
            return(PUBLIC_KEY + "\n")
        if text == f"/home/{self.node}/.ssh/authorized_keys":
            return(self.user_keys)
        if text == "/etc/default/grub":
            tokens = " ".join(MODULE.recovery_ip_tokens(MODULE.recovery_network_for_node(self.node)))
            return(f'GRUB_DEFAULT=0\nGRUB_CMDLINE_LINUX_DEFAULT="quiet console=tty0 console=ttyS0,921600 {tokens} fsck.mode=skip fsck.repair=no"\n')
        if text == str(MODULE.NO_EC_RTC_GRUB_DROPIN_PATH):
            return(self.no_ec_rtc_grub)
        if text == str(MODULE.CHRONY_CONF_PATH):
            return(self.chrony_conf)
        if text in self.chrony_dropins:
            return(self.chrony_dropins[text])
        if text == "/etc/hosts":
            return(MODULE.canonical_hosts("127.0.0.1\tlocalhost\n",{self.node},MODULE.node_alias_lines(self.node)))
        if text == "/proc/meminfo":
            return(f"MemTotal:       {self.memtotal} kB\n")
        if text == "/etc/ds4-node-rank":
            return("" if self.rank is None else f"{self.rank}\n")
        if text.startswith("/etc/systemd/system/ds4-"):
            return("[Service]\nTimeoutStartSec=60\n")
        return("")

    def audit(self) -> set[str]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root / "payload.json"
            payload.write_text(json.dumps({
                "assets":{"/a":{"text":"a\n","mode":0o644},**{path:{"text":"s\n","mode":0o644} for path in MODULE.STAGED_ASSET_DESTINATIONS}},
                "linked_rank_assets":{"/route":{"text":"r\n","mode":0o644}},
                "node_layout_roots":["extnvme","kvcache","sparkdata","srcdata"],
                "fleet_public_key":PUBLIC_KEY,
                "recovery_network":MODULE.recovery_network_for_node(self.node),
                "source_commit":"abc",
            }))
            logs = root / "log"
            (logs / FSID).mkdir(parents=True)
            ruleset = root / "spark-firewall.nft"
            if self.firewall:
                ruleset.write_text("table inet spark_guard {}\n")
            states = {unit:"masked" for unit in MODULE.CEPH_MASK_UNITS}
            states.update({"ceph.target":"enabled",f"ceph-{FSID}.target":"enabled"})
            patches = (
                mock.patch.object(MODULE,"command",side_effect=self.command),
                mock.patch.object(MODULE,"run",side_effect=self.run),
                mock.patch.object(MODULE,"service_value",side_effect=self.service_value),
                mock.patch.object(MODULE,"is_enabled",side_effect=lambda unit: self.unit_states.get(unit,"disabled")),
                mock.patch.object(MODULE,"read_optional",side_effect=self.read_optional),
                mock.patch.object(MODULE,"package_installed",side_effect=lambda name: name not in self.missing_packages),
                mock.patch.object(MODULE,"package_verification_lines",return_value=()),
                mock.patch.object(MODULE,"boot_kernel_release",return_value="6.17.0-1026-nvidia"),
                mock.patch.object(MODULE,"running_kernel_release",return_value=self.running_kernel),
                mock.patch.object(MODULE,"module_tree_present",side_effect=lambda release: release not in self.missing_module_trees),
                mock.patch.object(MODULE,"kernel_module_loaded",side_effect=lambda module: module not in self.unloaded_modules),
                mock.patch.object(MODULE,"directory_owner",side_effect=lambda path: self.ceph_log_owner),
                mock.patch.object(MODULE,"audit_fleet_hardware",return_value=([],{})),
                mock.patch.object(MODULE,"audit_gpu",return_value=([],{})),
                mock.patch.object(MODULE,"ceph_unit_file_states",return_value=states),
                mock.patch.object(MODULE,"ceph_fsids",return_value=self.fsids),
                mock.patch.object(MODULE,"ceph_daemons",return_value=["osd.3"]),
                mock.patch.object(MODULE,"ceph_enabled_instances",return_value=self.enabled_instances),
                mock.patch.object(MODULE,"asset_drift",side_effect=lambda assets: [path for path in self.drift if path in assets]),
                mock.patch.object(MODULE,"stale_snap_units",return_value=[]),
                mock.patch.object(MODULE,"retired_paths",return_value=[root / "absent"]),
                mock.patch.object(MODULE,"kernel_timex_sta_unsync",side_effect=lambda: self.sta_unsync),
                mock.patch.object(MODULE,"chrony_dropin_paths",side_effect=lambda *_args: [Path(p) for p in sorted(self.chrony_dropins)]),
                mock.patch.object(MODULE,"CEPH_LOG_ROOT",logs),
                mock.patch.object(MODULE,"FIREWALL_RULESET",ruleset),
            )
            for patch in patches:
                patch.start()
            try:
                return(set(MODULE.remote_audit(json.loads(payload.read_text()))["failures"]))
            finally:
                for patch in patches:
                    patch.stop()


class RemoteAuditTest(unittest.TestCase):
    def assert_adds(self,change,expected: set[str],node: str = "spark3") -> None:
        healthy = Node(node).audit()
        broken = Node(node)
        change(broken)
        self.assertEqual(broken.audit() - healthy,expected)

    def test_each_baseline_rule_reports_exactly_its_own_failure(self) -> None:
        cases = (
            (lambda n: n.commands.__setitem__("systemctl get-default","graphical.target"),{"default-target:graphical.target"}),
            (lambda n: n.commands.__setitem__("journalctl -b -u spark-dma-guard.service -o cat --no-pager","event=start mode=watch-only"),{"dma-guard:active:watch-only"}),
            (lambda n: n.commands.__setitem__("NetworkManager --print-config",FACTORY_NETWORK_MANAGER),{"fabric-managed:enp1s0f0np0,enp1s0f1np1","uplink-assume-enabled"}),
            (lambda n: n.commands.__setitem__("ip -4 route show default","default via 192.168.50.1 dev enP7s7 proto static metric 100"),{"uplink-default-route"}),
            (lambda n: n.commands.__setitem__("nmcli -t -f NAME,DEVICE connection show --active","netplan-enP7s7:enP7s7"),{"uplink-profile-inactive"}),
            (lambda n: setattr(n,"memtotal",125505916),{"firmware-carveout:125505916"}),
            (lambda n: n.commands.__setitem__("timedatectl show -p NTPSynchronized --value","no"),{"ntp-unsynchronized:no"}),
            (lambda n: n.commands.__setitem__("loginctl show-user spark3 -p Linger --value","no"),{"linger:no"}),
            (lambda n: n.commands.__setitem__("systemctl show -p RuntimeWatchdogUSec --value","0"),{"systemd-watchdog:0:5min"}),
            (lambda n: n.commands.__setitem__("sysctl -n vm.swappiness","60"),{"sysctl:vm.swappiness=60"}),
            (lambda n: n.missing_packages.add("iperf3"),{"missing-package:iperf3"}),
            (lambda n: setattr(n,"drift",["/a"]),{"asset-drift:/a"}),
            (lambda n: setattr(n,"drift",["/route"]),{"asset-drift:/route"}),
            (lambda n: setattr(n,"enabled_instances",["osd.3","crash"]),{f"ceph-stray-unit:ceph-{FSID}@crash.service"}),
            (lambda n: n.unit_states.__setitem__("plymouth-quit-wait.service","static"),{"optional-boot-unit:plymouth-quit-wait.service=static"}),
            (lambda n: n.unit_states.__setitem__("nvidia-spark-mlnx-firmware-manager.service","enabled"),{"optional-boot-unit:nvidia-spark-mlnx-firmware-manager.service=enabled"}),
            (lambda n: n.unit_states.__setitem__("dgx-dashboard-admin.service","enabled"),{"vendor-update-service:enabled/"}),
            (lambda n: n.commands.__setitem__("systemctl is-active dgx-dashboard-admin.service","active"),{"vendor-update-service:disabled/active"}),
            (lambda n: setattr(n,"drift",[MODULE.VENDOR_UPDATE_GUARD]),{f"asset-drift:{MODULE.VENDOR_UPDATE_GUARD}"}),
            (lambda n: n.unit_states.__setitem__("sparkpipe-roce-qos.service","disabled"),{"sparkpipe-roce-qos.service:disabled:active"}),
            (lambda n: n.commands.__setitem__("/usr/sbin/sshd -T",SSHD_EFFECTIVE.replace("passwordauthentication no","passwordauthentication yes")),{"sshd-passwordauthentication:yes"}),
            (lambda n: n.commands.__setitem__("/usr/sbin/sshd -T",""),{"sshd-passwordauthentication:missing","sshd-kbdinteractiveauthentication:missing"}),
            (lambda n: setattr(n,"user_keys",f"{login_key(1)}\n{PUBLIC_KEY}\n"),{"sshd-user-keys:1"}),
        )
        for change,expected in cases:
            with self.subTest(expected=sorted(expected)):
                self.assert_adds(change,expected)

    def test_a_healthy_node_audits_clean(self) -> None:
        for node in ("spark0","spark3","sparkf"):
            with self.subTest(node=node):
                self.assertEqual(Node(node).audit(),set())

    def test_host_kernel_and_ownership_rules_report_their_failures(self) -> None:
        cases = (
            (lambda n: n.missing_module_trees.add("6.17.0-1026-nvidia"),{"missing-module-tree:6.17.0-1026-nvidia"}),
            (lambda n: (setattr(n,"running_kernel","6.17.0-1024-nvidia"),n.missing_module_trees.add("6.17.0-1024-nvidia")),{"missing-module-tree:6.17.0-1024-nvidia"}),
            (lambda n: n.unloaded_modules.add("sch_fq_codel"),{"kernel-module-not-loaded:sch_fq_codel"}),
            (lambda n: setattr(n,"ceph_log_owner","0:0"),{"ceph-log-dir:0:0"}),
            (lambda n: setattr(n,"ceph_log_owner","missing"),{"ceph-log-dir:missing"}),
        )
        for change,expected in cases:
            with self.subTest(expected=sorted(expected)):
                self.assert_adds(change,expected)

    def test_a_missing_firewall_ruleset_is_reported(self) -> None:
        healthy = Node().audit()
        broken = Node()
        broken.firewall = False
        added = broken.audit() - healthy
        self.assertEqual(len(added),1)
        self.assertTrue(next(iter(added)).startswith("firewall-ruleset-missing:"))

    def test_chrony_no_rtcsync_sta_unsync_grub_dropin_and_upower_rules_report_failures(self) -> None:
        self.assert_adds(lambda n: setattr(n,"sta_unsync",False),{"timex-sta-unsync:false"})
        self.assert_adds(lambda n: setattr(n,"chrony_conf","pool ntp.ubuntu.com iburst\nrtcsync\n"),{"chrony-rtcsync-enabled:/etc/chrony/chrony.conf"})
        self.assert_adds(lambda n: n.chrony_dropins.__setitem__("/etc/chrony/conf.d/10-rtc.conf","rtcsync\n"),{"chrony-rtcsync-enabled:/etc/chrony/conf.d/10-rtc.conf"})
        self.assert_adds(lambda n: n.unit_states.__setitem__("chrony.service","disabled"),{"chrony.service:disabled:active"})
        self.assert_adds(lambda n: n.unit_states.__setitem__("systemd-timesyncd.service","enabled"),{"timesyncd-service:enabled/"})
        self.assert_adds(lambda n: n.commands.__setitem__("systemctl is-active systemd-timesyncd.service","active"),{"timesyncd-service:disabled/active"})
        self.assert_adds(lambda n: setattr(n,"no_ec_rtc_grub",""),{"grub-no-ec-rtc-missing"})
        self.assert_adds(lambda n: n.unit_states.__setitem__("upower.service","disabled"),{"optional-boot-unit:upower.service=disabled"})
        self.assert_adds(lambda n: n.commands.__setitem__("systemctl is-active upower.service","active"),{"upower-service-active:masked/active"})

    def test_the_dirty_page_cap_must_be_live(self) -> None:
        self.assert_adds(lambda n: n.commands.__setitem__("sysctl -n vm.dirty_bytes","0"),{"sysctl:vm.dirty_bytes=0"})
        self.assert_adds(lambda n: n.commands.__setitem__("sysctl -n vm.dirty_background_bytes","0"),{"sysctl:vm.dirty_background_bytes=0"})

    def test_every_node_layout_root_must_be_a_writable_directory(self) -> None:
        self.assertEqual(Node("spark3").audit() & {f"layout-root-not-writable:{root}" for root in ("extnvme","kvcache","sparkdata","srcdata")},set())
        self.assert_adds(lambda n: n.commands.pop("findmnt -rn -T /home/spark3/srcdata -o TARGET,SOURCE,FSTYPE,OPTIONS"),{"layout-root-not-writable:srcdata"})
        self.assert_adds(lambda n: n.commands.__setitem__("findmnt -rn -T /home/spark3/extnvme -o TARGET,SOURCE,FSTYPE,OPTIONS","/ /dev/nvme0n1p2 ext4 ro,relatime"),{"layout-root-not-writable:extnvme"})

    def test_hub_gateway_rank_skips_the_wired_uplink_and_the_hub_route(self) -> None:
        def detach(node: Node) -> None:
            node.commands["ip -4 route show default"] = "default via 192.168.50.1 dev wlP9s9 proto static metric 100"
            node.commands["nmcli -t -f NAME,DEVICE connection show --active"] = "ds4-speculation-link:enP7s7"
            node.drift = ["/route"]
            node.unit_states["sparkpipe-hub-route.service"] = "not-found"
        self.assert_adds(detach,set(),node="sparkf")

    def test_a_healthy_staged_node_audits_clean_without_fleet_network_or_ceph(self) -> None:
        for node in ("spark10","spark11","spark1f","spark20"):
            with self.subTest(node=node):
                staged = Node(node)
                staged.commands["NetworkManager --print-config"] = FACTORY_NETWORK_MANAGER
                staged.commands["nmcli -t -f NAME,DEVICE connection show --active"] = "Wired connection 5:enp1s0f1np1"
                staged.commands["ip -4 route show default"] = ""
                staged.commands["timedatectl show-timesync -p ServerName --value"] = "ntp.ubuntu.com"
                staged.commands["timedatectl show -p NTPSynchronized --value"] = "no"
                staged.commands["efibootmgr -v"] = "BootCurrent: 0004\nBootOrder: 0004\nBoot0004* ubuntu\tHD(1,GPT,x)\n"
                for unit in ("ds4-switched-fabric.timer","ds4-rail2-fabric.timer","spark-osd-guard-scan.timer","restart-resolved.service",
                             "ds4-ceph-warm-mount.service","sparkpipe-hub-route.service","sparkpipe-roce-qos.service",
                             "ds4-switched-fabric.service","ds4-rail2-fabric.service"):
                    staged.unit_states.pop(unit,None)
                self.assertEqual(staged.audit(),set())

    def test_staged_rules_report_their_own_failures(self) -> None:
        def grub_with_ip(node: Node) -> None:
            original = node.read_optional
            node.read_optional = lambda path: original(path).replace("fsck.mode=skip","ip=10.20.0.27::10.20.0.1:255.255.255.0:spark11:enP7s7:none fsck.mode=skip") if str(path) == "/etc/default/grub" else original(path)
        def ranked(node: Node) -> None:
            original = node.read_optional
            node.read_optional = lambda path: "17\n" if str(path) == "/etc/ds4-node-rank" else original(path)
        cases = (
            (lambda n: setattr(n,"fsids",[FSID]),{f"ceph-on-staged-node:{FSID}"}),
            (grub_with_ip,{"grub-staged-ip"}),
            (ranked,{"node-rank:17"}),
            (lambda n: n.unit_states.__setitem__("spark-firewall.service","disabled"),{"spark-firewall.service:disabled:active"}),
            (lambda n: n.commands.__setitem__("journalctl -b -u spark-dma-guard.service -o cat --no-pager",""),{"dma-guard:active:no-start"}),
            (lambda n: n.unit_states.__setitem__("plymouth-quit-wait.service","static"),{"optional-boot-unit:plymouth-quit-wait.service=static"}),
            (lambda n: n.unit_states.__setitem__("nvidia-spark-mlnx-firmware-manager.service","enabled"),{"optional-boot-unit:nvidia-spark-mlnx-firmware-manager.service=enabled"}),
            (lambda n: n.unit_states.__setitem__("dgx-dashboard-admin.service","enabled"),{"vendor-update-service:enabled/"}),
            (lambda n: n.commands.__setitem__("systemctl is-active dgx-dashboard-admin.service","active"),{"vendor-update-service:disabled/active"}),
            (lambda n: setattr(n,"drift",[MODULE.VENDOR_UPDATE_GUARD]),{f"asset-drift:{MODULE.VENDOR_UPDATE_GUARD}"}),
            (lambda n: setattr(n,"drift",[MODULE.DMA_GUARD_RUNTIME]),{f"asset-drift:{MODULE.DMA_GUARD_RUNTIME}"}),
            (lambda n: setattr(n,"drift",["/a","/route"]),set()),
        )
        for change,expected in cases:
            with self.subTest(expected=sorted(expected)):
                self.assert_adds(change,expected,node="spark11")

    def test_guard_mode_falls_back_to_the_state_file_after_journal_vacuum(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "boots.json"
            state.write_text(json.dumps({"boots":[{"id":"old","armed":False},{"id":"current","armed":True}]}))
            with mock.patch.object(MODULE,"command",return_value=""), \
                    mock.patch.object(MODULE,"read_optional",return_value="current\n"):
                self.assertEqual(MODULE.dma_guard_mode(state),"armed")
            state.write_text(json.dumps({"boots":[{"id":"current","armed":False}]}))
            with mock.patch.object(MODULE,"command",return_value=""), \
                    mock.patch.object(MODULE,"read_optional",return_value="current\n"):
                self.assertEqual(MODULE.dma_guard_mode(state),"")


class ControllerTest(unittest.TestCase):
    def arguments(self,directory: str,action: str,nodes: str) -> object:
        identity = Path(directory) / "identity"
        identity.write_text("key\n")
        return(mock.Mock(action=action,nodes=nodes,canary="spark0",jobs=1,sparkpipe_repo=Path(directory),source_ref="HEAD",recovery_identity=identity,apt_proxy=""))

    def test_apply_stops_after_the_first_failure_and_keeps_a_receipt(self) -> None:
        applied = []

        def apply_one(host: str,_payload: object,_identity: object) -> dict[str,object]:
            applied.append(host)
            if host == "spark1":
                raise MODULE.BrickproofError("spark1 failed post-apply audit")
            return({"node":host,"failures":[]})

        with tempfile.TemporaryDirectory() as directory:
            receipts = []
            with mock.patch.object(MODULE,"build_payload",return_value={}), \
                    mock.patch.object(MODULE,"apply_one",side_effect=apply_one), \
                    mock.patch.object(MODULE,"write_receipt",side_effect=lambda action,documents: receipts.append(documents) or Path(directory) / "r.json"):
                rc = MODULE.controller_main(self.arguments(directory,"apply","spark0,spark1,spark2,spark3"))
        self.assertEqual(rc,1)
        self.assertEqual(applied[:2],["spark0","spark1"])
        self.assertNotIn("spark3",applied)
        nodes = {item["node"]:item["failures"] for item in receipts[0]}
        self.assertEqual(nodes["spark0"],[])
        self.assertTrue(nodes["spark1"][0].startswith("controller-error:"))
        self.assertTrue(all(failures and failures[0].startswith("skipped") for node,failures in nodes.items() if node not in ("spark0","spark1")))

    def test_audit_records_an_unreachable_node_and_audits_the_rest(self) -> None:
        def remote_action(host: str,_action: str,_payload: object) -> dict[str,object]:
            if host == "spark2":
                raise MODULE.BrickproofError("ssh: connect to host spark2 port 22: timed out")
            return({"node":host,"failures":[]})

        with tempfile.TemporaryDirectory() as directory:
            receipts = []
            with mock.patch.object(MODULE,"build_payload",return_value={}), \
                    mock.patch.object(MODULE,"remote_action",side_effect=remote_action), \
                    mock.patch.object(MODULE,"emergency_probe",return_value="ok"), \
                    mock.patch.object(MODULE,"write_receipt",side_effect=lambda action,documents: receipts.append(documents) or Path(directory) / "r.json"):
                rc = MODULE.controller_main(self.arguments(directory,"audit","spark1,spark2,spark3"))
        self.assertEqual(rc,1)
        nodes = {item["node"]:item["failures"] for item in receipts[0]}
        self.assertEqual(nodes["spark1"],[])
        self.assertEqual(nodes["spark3"],[])
        self.assertTrue(nodes["spark2"][0].startswith("controller-error:"))

    def test_emergency_probe_falls_back_to_the_local_name(self) -> None:
        targets = []

        def run(argv: list[str],**_kwargs: object) -> object:
            targets.append(argv[-2])
            return(mock.Mock(returncode=0 if argv[-2] == "root@sparkf.local" else 255,stdout=b"",stderr=b"refused"))

        with mock.patch.object(MODULE,"run",side_effect=run):
            self.assertEqual(MODULE.emergency_probe("sparkf",Path("/k")),"ok")
        self.assertEqual(targets,["root@sparkf","root@sparkf.local"])

    def test_emergency_probe_of_a_staged_node_has_no_lan_fallback(self) -> None:
        targets = []
        with mock.patch.object(MODULE,"run",side_effect=lambda argv,**_k: (targets.append(argv[-2]),mock.Mock(returncode=255,stdout=b"",stderr=b"refused"))[1]):
            self.assertEqual(MODULE.emergency_probe("spark11",Path("/k")),"refused")
        self.assertEqual(targets,["root@spark11","root@spark11.local"])

    def test_the_apt_proxy_reaches_the_payload_only_as_a_loopback_url(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            payloads = []
            arguments = self.arguments(directory,"audit","spark11")
            arguments.apt_proxy = "socks5h://127.0.0.1:1080"
            with mock.patch.object(MODULE,"build_payload",return_value={}), \
                    mock.patch.object(MODULE,"audit_one",side_effect=lambda host,payload,_identity: payloads.append(dict(payload)) or {"node":host,"failures":[]}), \
                    mock.patch.object(MODULE,"write_receipt",return_value=Path(directory) / "r.json"):
                self.assertEqual(MODULE.controller_main(arguments),0)
            self.assertEqual(payloads,[{"apt_proxy":"socks5h://127.0.0.1:1080"}])
            arguments.apt_proxy = "socks5h://192.168.50.9:1080"
            with mock.patch.object(MODULE,"build_payload",return_value={}),self.assertRaises(MODULE.BrickproofError):
                MODULE.controller_main(arguments)
        self.assertEqual(MODULE.apt_proxy_options(""),[])
        self.assertEqual(MODULE.apt_proxy_options("http://127.0.0.1:3128"),["-o","Acquire::http::Proxy=http://127.0.0.1:3128","-o","Acquire::https::Proxy=http://127.0.0.1:3128"])

    def test_child_processes_get_no_terminal_input(self) -> None:
        with mock.patch.object(MODULE.subprocess,"run",return_value=mock.Mock(returncode=0,stdout=b"",stderr=b"")) as call:
            MODULE.run(["true"])
            self.assertIs(call.call_args.kwargs["stdin"],MODULE.subprocess.DEVNULL)
            MODULE.run(["tee","x"],input_bytes=b"data")
            self.assertIsNone(call.call_args.kwargs["stdin"])

    def test_a_sysfs_attribute_that_answers_einval_reads_as_absent_and_other_errors_still_raise(self) -> None:
        def raising(code: int):
            def read_text(path: Path, *args: object, **keywords: object) -> str:
                raise OSError(code,os.strerror(code),str(path))
            return(read_text)
        with mock.patch.object(MODULE.Path,"read_text",raising(errno.EINVAL)):
            self.assertEqual(MODULE.read_optional(Path("/sys/class/net/enp1s0f1np1/speed")),"")
        with mock.patch.object(MODULE.Path,"read_text",raising(errno.EIO)):
            with self.assertRaises(OSError):
                MODULE.read_optional(Path("/sys/class/net/enp1s0f1np1/speed"))

    def test_a_missing_program_is_a_failed_command_not_a_crash(self) -> None:
        result = MODULE.run(["/nonexistent/sparkpipe-missing-tool","-i","x"],check=False)
        self.assertEqual(result.returncode,127)
        self.assertIn(b"command not found",result.stderr)
        self.assertEqual(MODULE.command(["/nonexistent/sparkpipe-missing-tool"],check=False),"")
        with self.assertRaises(MODULE.BrickproofError):
            MODULE.run(["/nonexistent/sparkpipe-missing-tool"])

    def test_a_fabric_port_without_link_is_reported_down_not_a_crash(self) -> None:
        original = MODULE.Path.read_text
        def read_text(path: Path, *args: object, **keywords: object) -> str:
            if str(path).startswith("/sys/class/net/") and path.name in ("speed","duplex","carrier"):
                raise OSError(errno.EINVAL,"Invalid argument",str(path))
            return(original(path,*args,**keywords))
        with mock.patch.object(MODULE.Path,"read_text",read_text), \
                mock.patch.object(MODULE,"audit_rail2",return_value=([],{})), \
                mock.patch.object(MODULE,"audit_gpu",return_value=([],{})), \
                mock.patch.object(MODULE,"run",return_value=mock.Mock(returncode=0,stdout=b'{"BackendState":"Running","Self":{"Online":true,"Tags":["tag:spark"]}}',stderr=b"")):
            failures,observations = MODULE.audit_fleet_hardware("spark1")
        self.assertEqual(failures,[f"fabric-link:{MODULE.SWITCHED_INTERFACE}",f"fabric-link:{MODULE.RAIL2_INTERFACE}"])
        self.assertEqual(observations[f"link:{MODULE.SWITCHED_INTERFACE}"],{"carrier":"","duplex":"","speed_mbit":""})

    def test_route_metric_must_be_exactly_the_uplink_metric(self) -> None:
        self.assertTrue(MODULE.uplink_default_route_present(["default via 192.168.50.1 dev enP7s7 proto static metric 10"]))
        for metric in ("100","101","1000"):
            self.assertFalse(MODULE.uplink_default_route_present([f"default via 192.168.50.1 dev enP7s7 proto static metric {metric}"]))

    def test_vanished_failed_units_are_reset(self) -> None:
        listing = "snap-core22-2438.mount not-found failed failed snap-core22-2438.mount\nceph-x@osd.3.service loaded failed failed Ceph\n"
        with mock.patch.object(MODULE,"command",return_value=listing),mock.patch.object(MODULE,"run") as run:
            self.assertEqual(MODULE.reset_vanished_failed_units(),["snap-core22-2438.mount"])
        run.assert_called_once_with(["systemctl","reset-failed","snap-core22-2438.mount"],check=False)


class GpuAuditTest(unittest.TestCase):
    VERSION = "NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  580.178.04  Release Build  (builder)  Tue Jul  7 13:36:23 UTC 2026\n"
    INFORMATION = ("Model: \t\t Unknown\nGPU UUID: \t GPU-06759622-c673-b343-e038-1439403d8f57\nBus Location: \t 000f:01:00.0\n"
                   "Device Minor: \t 0\nGPU Firmware: \t 580.178.04\nGPU Excluded:\t No\n")

    def tree(self,directory: str,version: str | None = VERSION,devices: dict[str,tuple[str,str,str]] | None = None) -> tuple[Path,Path]:
        proc = Path(directory) / "proc"
        pci = Path(directory) / "pci"
        (proc / "gpus").mkdir(parents=True)
        pci.mkdir()
        if version is not None:
            (proc / "version").write_text(version)
        for bus,(information,vendor,device) in (devices if devices is not None else {"000f:01:00.0":(self.INFORMATION,"0x10de","0x2e12")}).items():
            (proc / "gpus" / bus).mkdir()
            (proc / "gpus" / bus / "information").write_text(information)
            (pci / bus).mkdir()
            (pci / bus / "vendor").write_text(vendor + "\n")
            (pci / bus / "device").write_text(device + "\n")
        return(proc,pci)

    def test_a_gb10_with_its_module_and_firmware_passes_without_nvidia_smi(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            failures,observations = MODULE.audit_gpu(*self.tree(directory))
        self.assertEqual(failures,[])
        self.assertEqual((observations["gpu_module"],observations["gpu_pci_id"],observations["gpu_firmware"]),("580.178.04","0x10de:0x2e12","580.178.04"))
        self.assertEqual(observations["gpu_temperature"],"not measured: waits for the runtime's RM thermal telemetry")

    def test_each_missing_or_wrong_gpu_property_is_a_finding(self) -> None:
        cases = (
            ({"version":None},["gpu-module-missing"]),
            ({"devices":{}},["gpu-count:0"]),
            ({"devices":{"000f:01:00.0":(self.INFORMATION,"0x10de","0x2b85")}},["gpu-not-gb10:0x10de:0x2b85"]),
            ({"devices":{"000f:01:00.0":(self.INFORMATION.replace("GPU Excluded:\t No","GPU Excluded:\t Yes"),"0x10de","0x2e12")}},["gpu-excluded:Yes"]),
            ({"devices":{"000f:01:00.0":(self.INFORMATION.replace("GPU Firmware: \t 580.178.04","GPU Firmware: \t 580.159.03"),"0x10de","0x2e12")}},["gpu-firmware:580.159.03!=580.178.04"]),
        )
        for arguments,expected in cases:
            with self.subTest(expected=expected),tempfile.TemporaryDirectory() as directory:
                self.assertEqual(MODULE.audit_gpu(*self.tree(directory,**arguments))[0],expected)

    def test_the_audit_runs_no_gpu_user_space_tool(self) -> None:
        with mock.patch.object(MODULE,"run") as run,mock.patch.object(MODULE,"command") as command,tempfile.TemporaryDirectory() as directory:
            MODULE.audit_gpu(*self.tree(directory))
        run.assert_not_called()
        command.assert_not_called()


if __name__ == "__main__":
    unittest.main()


def test_100g_mgmt_fallback_plan_routes_rj45_less_nodes_over_qsfp():
    from tools.hosted_image.stage_baseline import build_100g_mgmt_fallback_plan

    leaf = build_100g_mgmt_fallback_plan(
        "10.10.205.0/24", ("10.10.205.28", "10.10.205.29"), "10.10.205.31"
    )
    assert not leaf["is_pod_gateway"]
    assert "metric 900" in leaf["route_commands"][0]
    assert "metric 910" in leaf["route_commands"][1]
    assert "UseDNS no" in leaf["sshd_nodns_dropin"]
    assert any("resolvectl dns enp1s0f0np0" in c for c in leaf["dns_commands"])

    gw = build_100g_mgmt_fallback_plan(
        "10.10.205.0/24", ("10.10.205.28", "10.10.205.29"), "10.10.205.28"
    )
    assert gw["is_pod_gateway"]
    assert any("MASQUERADE" in c for c in gw["nat_commands"])


def test_spine_100g_vs_non_100g_omen_role_separation():
    from tools.hosted_image.stage_baseline import (
        COLD_STORAGE_NON_100G_HOSTS,
        SPINE_100G_MEMCORE_CAS_HOSTS,
    )

    assert SPINE_100G_MEMCORE_CAS_HOSTS == ("quad5090-1", "quad5090-2")
    assert "omen5090" in COLD_STORAGE_NON_100G_HOSTS
    assert "omen5090" not in SPINE_100G_MEMCORE_CAS_HOSTS
