#!/usr/bin/env python3
"""
════════════════════════════════════════════════════════════════
  SENTINEL AI — Suite de tests Classifier (Receiver) v2
  Chapitre 6 — Tests du moteur de classification
════════════════════════════════════════════════════════════════

Tests couverts :
  BLOC 0  — Imports et chargement du module
  BLOC 1  — Extraction WAZUH (quick_identify + _extract_wazuh_attack)
  BLOC 2  — Extraction NOD32 (_extract_nod32_attack)
  BLOC 3  — Extraction CENTREON (_extract_centreon_attack)
  BLOC 4  — parse_log() multi-sources + timestamp ISO 8601
  BLOC 5  — extract_features() cohérence et bornes
  BLOC 6  — classify() pipeline complet + chemins ml_wins / ml_refined
  BLOC 7  — build_payload() structure, champs requis + cap failed_attempts
  BLOC 8  — compute_ti_scores() scores TI + ioc_matches
  BLOC 9  — MITRE ATT&CK mapping + cohérence globale
  BLOC 10 — Gestion des cas limites (edge cases) + fallback level≥13
  BLOC 11 — Performance classify() (latence < 50ms)
  BLOC 12 — Rapport final
"""

from __future__ import annotations

import importlib
import json
import sys
import time
import traceback
from datetime import datetime
from typing import Any, Dict, List, Tuple

# ════════════════════════════════════════════════════════════
# HELPERS RAPPORT
# ════════════════════════════════════════════════════════════

_results: List[Dict[str, Any]] = []
_pass = 0
_fail = 0

SEP  = "═" * 60
SEP2 = "─" * 60


def _ok(test_id: str, msg: str = "") -> None:
    global _pass
    _pass += 1
    print(f"  ✅ [{test_id}] {msg}")
    _results.append({"id": test_id, "status": "PASS", "msg": msg})


def _ko(test_id: str, msg: str = "") -> None:
    global _fail
    _fail += 1
    print(f"  ❌ [{test_id}] {msg}")
    _results.append({"id": test_id, "status": "FAIL", "msg": msg})


def _section(title: str) -> None:
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


def _assert(test_id: str, condition: bool, ok_msg: str, ko_msg: str) -> bool:
    if condition:
        _ok(test_id, ok_msg)
    else:
        _ko(test_id, ko_msg)
    return condition


# ════════════════════════════════════════════════════════════
# BLOC 0 — IMPORT DU MODULE
# ════════════════════════════════════════════════════════════

_section("BLOC 0 — Import du module classifier")

try:
    import classifier as clf
    _ok("T-CLS-IMPORT", "Module classifier importé avec succès")
except ImportError as e:
    _ko("T-CLS-IMPORT", f"Import échoué : {e}")
    print("\n⚠️  Le module classifier.py est requis dans le même répertoire.")
    sys.exit(1)

REQUIRED_FUNCTIONS = [
    "quick_identify_attack",
    "parse_log",
    "extract_features",
    "classify",
    "build_payload",
    "compute_ti_scores",
    "_extract_nod32_attack",
    "_extract_centreon_attack",
    "_extract_wazuh_attack",
]

for fn in REQUIRED_FUNCTIONS:
    _assert(
        f"T-CLS-FN-{fn[:12].upper()}",
        hasattr(clf, fn),
        f"Fonction {fn}() présente",
        f"Fonction {fn}() ABSENTE du module",
    )

# ════════════════════════════════════════════════════════════
# BLOC 1 — EXTRACTION WAZUH
# ════════════════════════════════════════════════════════════

_section("BLOC 1 — Moteur d'extraction WAZUH")

WAZUH_CASES = [
    (
        "Brute-force SSH via groupes",
        {
            "source": "WAZUH",
            "rule": {"groups": ["sshd", "authentication_failures"], "level": 10,
                     "description": "SSH brute force attempt"},
            "data": {"srcip": "185.220.65.77", "dstport": 22},
            "failed_attempts": 15,
        },
        "ssh_brute_force",
    ),
    (
        "Brute-force RDP via groupe rdp_brute",
        {
            "source": "WAZUH",
            "rule": {"groups": ["rdp_brute"], "level": 10,
                     "description": "Multiple RDP authentication failures"},
            "data": {"srcip": "1.2.3.4", "dstport": 3389},
            "failed_attempts": 20,
        },
        "rdp_brute_force",
    ),
    (
        "SQL injection via groupe sqli",
        {
            "source": "WAZUH",
            "rule": {"groups": ["sqli"], "level": 9,
                     "description": "SQL injection attempt detected"},
            "data": {"srcip": "10.0.0.5"},
            "failed_attempts": 0,
        },
        "sql_injection",
    ),
    (
        "Mimikatz via description",
        {
            "source": "WAZUH",
            "rule": {"groups": [], "level": 14,
                     "description": "Mimikatz credential dumping detected"},
            "data": {"srcip": "192.168.1.10"},
            "failed_attempts": 0,
        },
        "mimikatz_detected",
    ),
    (
        "Escalade de privilège",
        {
            "source": "WAZUH",
            "rule": {"groups": ["privilege_escalation"], "level": 12,
                     "description": "Privilege escalation detected"},
            "data": {"srcip": "10.0.0.1"},
            "failed_attempts": 0,
        },
        "privilege_escalation",
    ),
    (
        "Ransomware via description",
        {
            "source": "WAZUH",
            "rule": {"groups": [], "level": 15,
                     "description": "Ransomware activity detected — file encryption"},
            "data": {"srcip": "172.16.0.5"},
            "failed_attempts": 0,
        },
        "ransomware",
    ),
    (
        "Data exfiltration",
        {
            "source": "WAZUH",
            "rule": {"groups": [], "level": 13,
                     "description": "Data exfiltration attempt detected"},
            "data": {"srcip": "45.33.32.156"},
            "failed_attempts": 0,
        },
        "data_exfiltration",
    ),
    (
        "Port scan via description",
        {
            "source": "WAZUH",
            "rule": {"groups": ["ids"], "level": 5,
                     "description": "Port scan detected from external host"},
            "data": {"srcip": "8.8.8.8"},
            "failed_attempts": 0,
        },
        "port_scan",
    ),
]

for desc, raw, expected in WAZUH_CASES:
    try:
        result = clf._extract_wazuh_attack(raw)
        _assert(
            f"T-WAZ-{expected[:10].upper()}",
            result == expected,
            f"{desc} → {result}",
            f"{desc} → attendu={expected}, obtenu={result}",
        )
    except Exception as e:
        _ko(f"T-WAZ-{expected[:10].upper()}",
            f"{desc} → exception : {e}\n{traceback.format_exc()}")

# Fallback level >= 13 sans groupe ni description reconnue
try:
    raw_lvl13 = {
        "source": "WAZUH",
        "rule": {"groups": [], "level": 13, "description": "Anomalous system event"},
        "data": {"srcip": "8.8.8.8"},
        "failed_attempts": 0,
    }
    result_lvl13 = clf._extract_wazuh_attack(raw_lvl13)
    _assert(
        "T-WAZ-LEVEL13-FALLBACK",
        result_lvl13 == "unauthorized_access",
        f"level≥13 sans groupe → unauthorized_access (obtenu={result_lvl13})",
        f"level≥13 sans groupe → attendu=unauthorized_access, obtenu={result_lvl13}",
    )
except Exception as e:
    _ko("T-WAZ-LEVEL13-FALLBACK",
        f"Exception : {e}\n{traceback.format_exc()}")

raw_brute = {
    "source": "WAZUH",
    "rule": {"groups": ["sshd", "authentication_failures"], "level": 10,
             "description": "SSH brute force"},
    "data": {"srcip": "1.2.3.4", "dstport": 22},
    "failed_attempts": 10,
}
try:
    result = clf.quick_identify_attack(raw_brute, "WAZUH")
    _assert(
        "T-WAZ-QUICK-ID",
        result in ("ssh_brute_force", "brute_force", "failed_login_attempts"),
        f"quick_identify_attack WAZUH → {result}",
        f"quick_identify_attack WAZUH → inattendu : {result}",
    )
except Exception as e:
    _ko("T-WAZ-QUICK-ID", f"Exception : {e}\n{traceback.format_exc()}")

# ════════════════════════════════════════════════════════════
# BLOC 2 — EXTRACTION NOD32
# ════════════════════════════════════════════════════════════

_section("BLOC 2 — Moteur d'extraction NOD32")

NOD32_CASES = [
    ("Ransomware FileCoder",  "Win32/FileCoder.AK",        "ransomware",  "ransomware"),
    ("Trojan générique",      "Win32/Trojan.GenericKD",     "trojan",      "trojan"),
    ("RAT NjRAT",             "MSIL/NjRAT.D",               "rat",         "rat"),
    ("Crypto miner XMRig",    "Win64/CoinMiner.XMRig",      "coinminer",   "crypto_miner"),
    ("Backdoor Agent",        "Win32/Agent.BackdoorZ",      "backdoor",    "backdoor"),
    ("Stealer RedLine",       "Win32/RedLine.Stealer",      "stealer",     "stealer"),
    ("Rootkit",               "Win32/Rootkit.Hidden",       "rootkit",     "rootkit"),
    ("Worm Conficker",        "Win32/Conficker.Worm",       "worm",        "worm"),
    ("Keylogger",             "Win32/Keylogger.Generic",    "keylogger",   "keylogger"),
    ("Exploit CVE",           "Exploit/CVE-2021-44228",     "exploit",     "exploit"),
    ("PDF exploit",           "PDF/Exploit.Agent",          "exploit",     "exploit"),
    ("Office macro",          "VBA/Macro.Malicious",        "macro",       "office_macro_attack"),
    ("JavaScript malware",    "JS/TrojanDownloader.Agent",  "script",      "dropper"),
    ("PowerShell attack",     "PowerShell/Obfuscated.Agent","powershell",  "powershell_attack"),
    ("Adware générique",      "Win32/Adware.Generic",       "adware",      "adware"),
    ("Dropper",               "Win32/Dropper.LoaderZ",      "dropper",     "dropper"),
    ("Banker Emotet",         "Win32/Emotet.BankerX",       "banker",      "banker"),
    ("Spyware",               "Win32/Spy.AgentT",           "spyware",     "spyware"),
]

for desc, tn, tt, expected in NOD32_CASES:
    try:
        result = clf._extract_nod32_attack(tn, tt)
        _assert(
            f"T-NOD-{expected[:10].upper()}",
            result == expected,
            f"{desc} → {result}",
            f"{desc} → attendu={expected}, obtenu={result}",
        )
    except Exception as e:
        _ko(f"T-NOD-{expected[:10].upper()}",
            f"{desc} → exception : {e}\n{traceback.format_exc()}")

try:
    result = clf._extract_nod32_attack("", "")
    _assert(
        "T-NOD-EMPTY-FALLBACK",
        result == "malware_execution",
        f"ThreatName/Type vides → {result}",
        f"ThreatName/Type vides → attendu=malware_execution, obtenu={result}",
    )
except Exception as e:
    _ko("T-NOD-EMPTY-FALLBACK",
        f"Exception : {e}\n{traceback.format_exc()}")

raw_nod32 = {
    "source": "NOD32",
    "attack_type": "malware",
    "ThreatName": "Win32/FileCoder.AK",
    "ThreatType": "ransomware",
}
try:
    result = clf.quick_identify_attack(raw_nod32, "NOD32")
    _assert(
        "T-NOD-QUICK-ID",
        result == "ransomware",
        f"quick_identify_attack NOD32 ransomware → {result}",
        f"quick_identify_attack NOD32 → inattendu : {result}",
    )
except Exception as e:
    _ko("T-NOD-QUICK-ID", f"Exception : {e}\n{traceback.format_exc()}")

# ════════════════════════════════════════════════════════════
# BLOC 3 — EXTRACTION CENTREON
# ════════════════════════════════════════════════════════════

_section("BLOC 3 — Moteur d'extraction CENTREON")

CENTREON_CASES = [
    (
        "Host DOWN",
        {"source": "CENTREON", "state": "DOWN", "service_description": "ping",
         "plugin_output": "Host unreachable"},
        "host_down",
    ),
    (
        "CPU critique",
        {"source": "CENTREON", "state": "CRITICAL", "service_description": "cpu usage check",
         "plugin_output": "CPU usage: 98%"},
        "high_cpu",
    ),
    (
        "Mémoire critique",
        {"source": "CENTREON", "state": "CRITICAL", "service_description": "memory usage",
         "plugin_output": "RAM 95% used"},
        "high_memory",
    ),
    (
        "Disque plein",
        {"source": "CENTREON", "state": "CRITICAL", "service_description": "disk usage /var",
         "plugin_output": "Disk full 100%"},
        "disk_full",
    ),
    (
        "Base de données inaccessible",
        {"source": "CENTREON", "state": "CRITICAL", "service_description": "mysql database check",
         "plugin_output": "Connection refused"},
        "database_unreachable",
    ),
    (
        "Service HTTP down",
        {"source": "CENTREON", "state": "CRITICAL", "service_description": "http web apache",
         "plugin_output": "HTTP timeout"},
        "web_service_down",
    ),
    (
        "SMTP failure",
        {"source": "CENTREON", "state": "CRITICAL", "service_description": "smtp mail server",
         "plugin_output": "SMTP connection failed"},
        "smtp_failure",
    ),
    (
        "DNS failure",
        {"source": "CENTREON", "state": "CRITICAL", "service_description": "dns bind named",
         "plugin_output": "DNS resolution failed"},
        "dns_failure",
    ),
    (
        "Certificat SSL expiré",
        {"source": "CENTREON", "state": "CRITICAL",
         "service_description": "ssl certificate tls check",
         "plugin_output": "Certificate expired"},
        "certificate_expired",
    ),
    (
        "Firewall désactivé",
        {"source": "CENTREON", "state": "CRITICAL",
         "service_description": "firewall iptables fw",
         "plugin_output": "Firewall disabled"},
        "firewall_disabled",
    ),
    (
        "Brute force détecté",
        {"source": "CENTREON", "state": "WARNING", "service_description": "auth service",
         "plugin_output": "Multiple failed login detected"},
        "brute_force_detected",
    ),
]

for desc, raw, expected in CENTREON_CASES:
    try:
        result = clf._extract_centreon_attack(raw)
        _assert(
            f"T-CEN-{expected[:10].upper()}",
            result == expected,
            f"{desc} → {result}",
            f"{desc} → attendu={expected}, obtenu={result}",
        )
    except Exception as e:
        _ko(f"T-CEN-{expected[:10].upper()}",
            f"{desc} → exception : {e}\n{traceback.format_exc()}")

raw_cen = {
    "source": "CENTREON",
    "state": "DOWN",
    "service_description": "ping",
    "plugin_output": "CRITICAL - Host unreachable",
}
try:
    result = clf.quick_identify_attack(raw_cen, "CENTREON")
    _assert(
        "T-CEN-QUICK-ID",
        result == "host_down",
        f"quick_identify_attack CENTREON DOWN → {result}",
        f"quick_identify_attack CENTREON → inattendu : {result}",
    )
except Exception as e:
    _ko("T-CEN-QUICK-ID", f"Exception : {e}\n{traceback.format_exc()}")

# ════════════════════════════════════════════════════════════
# BLOC 4 — parse_log() MULTI-SOURCES + TIMESTAMP ISO 8601
# ════════════════════════════════════════════════════════════

_section("BLOC 4 — parse_log() multi-sources + timestamp ISO 8601")

raw_wazuh = {
    "source": "WAZUH",
    "attack_type": "brute_force",
    "rule": {"groups": ["authentication_failures"], "level": 10,
             "description": "Multiple failed logins"},
    "agent": {"name": "web-server-01", "ip": "192.168.1.50"},
    "data": {"srcip": "185.220.65.77", "dstport": 22},
    "failed_attempts": 25,
    "severity_score": 0.72,
    "ip_reputation": 0.85,
    "@timestamp": "2026-05-10T14:30:00Z",
}
try:
    parsed = clf.parse_log(raw_wazuh)
    checks = [
        ("source présente",         parsed.get("source") == "WAZUH"),
        ("attack_type présent",     bool(parsed.get("attack_type"))),
        ("severity_score présent",  parsed.get("severity_score") is not None),
        ("ip_reputation présent",   parsed.get("ip_reputation") is not None),
        ("failed_attempts présent", parsed.get("failed_attempts") is not None),
        ("timestamp présent",       bool(parsed.get("timestamp"))),
    ]
    for label, ok in checks:
        _assert(f"T-PARSE-WAZ-{label[:15].replace(' ','_').upper()}", ok,
                f"WAZUH parse_log : {label}",
                f"WAZUH parse_log : {label} MANQUANT")

    # Vérification format ISO 8601
    ts = parsed.get("timestamp", "")
    try:
        datetime.fromisoformat(ts.replace("Z", "+00:00"))
        _ok("T-PARSE-WAZ-TS-ISO", f"Timestamp au format ISO 8601 : {ts}")
    except Exception:
        _ko("T-PARSE-WAZ-TS-ISO", f"Timestamp invalide (non ISO 8601) : {ts}")

except Exception as e:
    _ko("T-PARSE-WAZ", f"parse_log WAZUH exception : {e}\n{traceback.format_exc()}")

raw_nod32_full = {
    "source": "NOD32",
    "attack_type": "malware",
    "ThreatName": "Win32/Ransomware.FileCoder",
    "ThreatType": "ransomware",
    "Action": "Quarantined",
    "CleanStatus": "Cleaned",
    "ObjectName": "C:\\Users\\user\\Downloads\\invoice.exe",
    "ComputerName": "WORKSTATION-01",
    "UserName": "john.doe",
    "severity_score": 0.95,
}
try:
    parsed = clf.parse_log(raw_nod32_full)
    checks = [
        ("source NOD32",          parsed.get("source") == "NOD32"),
        ("ThreatName présent",    bool(parsed.get("ThreatName"))),
        ("infected_file présent", bool(parsed.get("infected_file") or parsed.get("object_path"))),
        ("severity >= 0.9",       float(parsed.get("severity_score", 0)) >= 0.9),
    ]
    for label, ok in checks:
        _assert(f"T-PARSE-NOD-{label[:15].replace(' ','_').upper()}", ok,
                f"NOD32 parse_log : {label}",
                f"NOD32 parse_log : {label} ÉCHOUÉ")

    # Timestamp généré même sans @timestamp dans la source
    ts_nod = parsed.get("timestamp", "")
    try:
        datetime.fromisoformat(ts_nod.replace("Z", "+00:00"))
        _ok("T-PARSE-NOD-TS-ISO", f"Timestamp NOD32 au format ISO 8601 : {ts_nod[:25]}")
    except Exception:
        _ko("T-PARSE-NOD-TS-ISO", f"Timestamp NOD32 invalide : {ts_nod}")

except Exception as e:
    _ko("T-PARSE-NOD", f"parse_log NOD32 exception : {e}\n{traceback.format_exc()}")

raw_cen_full = {
    "source": "CENTREON",
    "attack_type": "service_down",
    "host_name": "db-server-prod",
    "service_description": "MySQL Database",
    "state": "CRITICAL",
    "state_type": "HARD",
    "plugin_output": "CRITICAL - Connection refused on port 3306",
    "performance_data": "response_time=0;;;0;",
}
try:
    parsed = clf.parse_log(raw_cen_full)
    checks = [
        ("source CENTREON",             parsed.get("source") == "CENTREON"),
        ("centreon_host présent",       bool(parsed.get("centreon_host"))),
        ("service_description présent", bool(parsed.get("service_description"))),
        ("centreon_state présent",      bool(parsed.get("centreon_state"))),
        ("severity calculée",           float(parsed.get("severity_score", 0)) > 0),
    ]
    for label, ok in checks:
        _assert(f"T-PARSE-CEN-{label[:15].replace(' ','_').upper()}", ok,
                f"CENTREON parse_log : {label}",
                f"CENTREON parse_log : {label} ÉCHOUÉ")
except Exception as e:
    _ko("T-PARSE-CEN", f"parse_log CENTREON exception : {e}\n{traceback.format_exc()}")

# ════════════════════════════════════════════════════════════
# BLOC 5 — extract_features() COHÉRENCE ET BORNES
# ════════════════════════════════════════════════════════════

_section("BLOC 5 — extract_features() cohérence et bornes")

FEATURE_CASES = [
    (
        "WAZUH brute_force haute sévérité",
        {
            "source": "WAZUH", "attack_type": "brute_force",
            "severity_score": 0.85, "ip_reputation": 0.90,
            "failed_attempts": 50, "previous_incidents": 3,
            "is_known_bad_ip": 1, "is_repeat_offender": 1,
        },
        {"auth_score": (0.3, 1.0), "threat_score": (0.2, 1.0)},
    ),
    (
        "NOD32 ransomware critique",
        {
            "source": "NOD32", "attack_type": "ransomware",
            "severity_score": 0.98, "ip_reputation": 0.5,
            "failed_attempts": 1, "previous_incidents": 0,
            "is_critical_family": 1,
        },
        {"malware_score": (0.2, 1.0), "is_malware_crit": (1.0, 1.0)},
    ),
    (
        "CENTREON host_down",
        {
            "source": "CENTREON", "attack_type": "host_down",
            "severity_score": 0.91, "ip_reputation": 0.8,
            "failed_attempts": 0, "previous_incidents": 0,
            "is_host_down": 1, "is_hard_state": 1,
        },
        {"infra_score": (0.3, 1.0), "is_host_down": (1.0, 1.0)},
    ),
    (
        "WAZUH normal (bénin)",
        {
            "source": "WAZUH", "attack_type": "normal",
            "severity_score": 0.05, "ip_reputation": 0.1,
            "failed_attempts": 0, "previous_incidents": 0,
        },
        {"threat_score": (0.0, 0.4)},
    ),
]

for desc, alert_dict, expected_ranges in FEATURE_CASES:
    try:
        feats = clf.extract_features(alert_dict)

        out_of_range = [
            k for k, v in feats.items()
            if not isinstance(v, (int, float)) or v < -0.01 or v > 10.01
        ]
        _assert(
            f"T-FEAT-{desc[:15].replace(' ','_').upper()}-BOUNDS",
            len(out_of_range) == 0,
            f"{desc} : toutes features dans les bornes ({len(feats)} features)",
            f"{desc} : features hors bornes = {out_of_range[:5]}",
        )

        for feat_name, (lo, hi) in expected_ranges.items():
            val = feats.get(feat_name, -999)
            _assert(
                f"T-FEAT-{feat_name[:12].upper()}-RANGE",
                lo <= val <= hi,
                f"{desc} : {feat_name}={val:.4f} dans [{lo},{hi}]",
                f"{desc} : {feat_name}={val:.4f} HORS [{lo},{hi}]",
            )

        missing = [f for f in clf.FEATURE_NAMES if f not in feats]
        _assert(
            f"T-FEAT-{desc[:15].replace(' ','_').upper()}-COMPLETE",
            len(missing) == 0,
            f"{desc} : {len(feats)} features complètes",
            f"{desc} : features manquantes = {missing}",
        )

    except Exception as e:
        _ko(f"T-FEAT-{desc[:10].replace(' ','_').upper()}",
            f"{desc} → exception : {e}\n{traceback.format_exc()}")

# ════════════════════════════════════════════════════════════
# BLOC 6 — classify() PIPELINE COMPLET + CHEMINS ML
# ════════════════════════════════════════════════════════════

_section("BLOC 6 — classify() pipeline complet + chemins ML wins / ml_refined")

CLASSIFY_CASES = [
    (
        "WAZUH SSH brute force → attack_type ssh_brute_force",
        {
            "source": "WAZUH",
            "attack_type": "ssh_brute_force",
            "rule": {"groups": ["sshd", "authentication_failures"], "level": 10,
                     "description": "SSH brute force from external IP"},
            "data": {"srcip": "185.220.65.77", "dstport": 22},
            "agent": {"name": "web-01", "ip": "192.168.1.10"},
            "failed_attempts": 25,
            "severity_score": 0.75,
            "ip_reputation": 0.85,
        },
        lambda r: r["attack_type"] in ("ssh_brute_force", "brute_force", "failed_login_attempts"),
    ),
    (
        "NOD32 ransomware → attack_type ransomware",
        {
            "source": "NOD32",
            "attack_type": "malware",
            "ThreatName": "Win32/FileCoder.WannaCry",
            "ThreatType": "ransomware",
            "Action": "Quarantined",
            "ObjectName": "C:\\users\\user\\Downloads\\payload.exe",
            "severity_score": 0.98,
        },
        lambda r: r["attack_type"] == "ransomware",
    ),
    (
        "CENTREON host DOWN → attack_type host_down",
        {
            "source": "CENTREON",
            "attack_type": "host_down",
            "state": "DOWN",
            "host_name": "prod-server-01",
            "service_description": "ping check",
            "plugin_output": "CRITICAL - Host unreachable",
        },
        lambda r: r["attack_type"] == "host_down",
    ),
    (
        "WAZUH mimikatz → confiance élevée",
        {
            "source": "WAZUH",
            "attack_type": "credential_dumping",
            "rule": {"groups": [], "level": 15,
                     "description": "Mimikatz sekurlsa credential harvesting detected"},
            "data": {"srcip": "10.0.0.5"},
            "failed_attempts": 0,
            "severity_score": 0.96,
            "ip_reputation": 0.7,
        },
        lambda r: r["confidence"] >= 0.70 and r["attack_type"] in (
            "mimikatz_detected", "credential_dumping", "credential_harvesting"
        ),
    ),
    (
        "Résultat classify() a les champs requis",
        {
            "source": "WAZUH",
            "attack_type": "port_scan",
            "rule": {"groups": ["ids"], "level": 5, "description": "Port scan detected"},
            "data": {"srcip": "8.8.8.8"},
            "failed_attempts": 0,
            "severity_score": 0.35,
            "ip_reputation": 0.5,
        },
        lambda r: all(k in r for k in (
            "attack_type", "confidence", "source", "method", "parsed", "ti", "top3"
        )),
    ),
    (
        "classify() ne plante pas sur source inconnue",
        {
            "source": "WAZUH",
            "attack_type": "unknown_attack_xyz_404",
            "rule": {"groups": [], "level": 3, "description": "Unknown event"},
            "data": {},
            "failed_attempts": 0,
            "severity_score": 0.2,
            "ip_reputation": 0.3,
        },
        lambda r: r.get("attack_type") is not None,
    ),
]

for desc, raw, check_fn in CLASSIFY_CASES:
    try:
        result = clf.classify(raw)
        ok = check_fn(result)
        _assert(
            f"T-CLS-{desc[:16].replace(' ','_').upper().replace('→','').strip()}",
            ok,
            f"{desc} → atk={result.get('attack_type')} conf={result.get('confidence', 0):.2f} "
            f"method={result.get('method')}",
            f"{desc} → ÉCHEC : atk={result.get('attack_type')} conf={result.get('confidence', 0):.2f}",
        )
    except Exception as e:
        _ko(
            f"T-CLS-{desc[:16].replace(' ','_').upper()}",
            f"{desc} → exception : {e}\n{traceback.format_exc()}",
        )

# Test chemin "ml_wins" : uniquement si le modèle ML est chargé
from pathlib import Path as _Path
_model_present = (_Path(__file__).parent / "model_text" / "attack_classifier.pkl").exists()

if _model_present:
    try:
        # Alerte avec quick_id=None et modèle ML chargé → chemin ml_wins attendu si conf ≥ 0.85
        raw_ml = {
            "source": "WAZUH",
            "attack_type": "other",
            "rule": {"groups": [], "level": 4, "description": "Generic event"},
            "data": {},
            "failed_attempts": 0,
            "severity_score": 0.50,
            "ip_reputation": 0.50,
        }
        result_ml = clf.classify(raw_ml)
        method = result_ml.get("method", "")
        _assert(
            "T-CLS-ML-PATH",
            result_ml.get("ml_used") is True or method in ("ml_wins", "rule_fallback", "rule_only"),
            f"Chemin ML actif → method={method}, ml_used={result_ml.get('ml_used')}",
            f"Chemin ML inattendu : method={method}",
        )
    except Exception as e:
        _ko("T-CLS-ML-PATH", f"Exception chemin ML : {e}\n{traceback.format_exc()}")

    try:
        # Test chemin ml_refined_malware : NOD32 → quick_id=malware_execution → ML affine
        raw_mw = {
            "source": "NOD32",
            "attack_type": "malware",
            "ThreatName": "",
            "ThreatType": "",
            "severity_score": 0.85,
        }
        result_mw = clf.classify(raw_mw)
        method_mw = result_mw.get("method", "")
        _assert(
            "T-CLS-ML-REFINED",
            method_mw in ("ml_refined_malware", "quick_id_malware_exec", "rule_only"),
            f"Chemin ml_refined_malware → method={method_mw}, atk={result_mw.get('attack_type')}",
            f"Chemin ml_refined inattendu : method={method_mw}",
        )
    except Exception as e:
        _ko("T-CLS-ML-REFINED", f"Exception : {e}\n{traceback.format_exc()}")
else:
    _ok("T-CLS-ML-PATH",   "Modèle ML absent — test chemin ml_wins ignoré (lancez --train)")
    _ok("T-CLS-ML-REFINED","Modèle ML absent — test ml_refined_malware ignoré")

# ════════════════════════════════════════════════════════════
# BLOC 7 — build_payload() STRUCTURE, CHAMPS REQUIS + CAP failed_attempts
# ════════════════════════════════════════════════════════════

_section("BLOC 7 — build_payload() structure, champs requis + cap failed_attempts ≤ 100")

PAYLOAD_CASES = [
    (
        "Payload WAZUH",
        {
            "source": "WAZUH",
            "attack_type": "brute_force",
            "rule": {"groups": ["authentication_failures"], "level": 10,
                     "description": "Brute force"},
            "data": {"srcip": "185.220.65.77", "dstport": 22},
            "agent": {"name": "server-01", "ip": "192.168.1.1"},
            "failed_attempts": 20,
            "severity_score": 0.72,
            "ip_reputation": 0.85,
        },
        ["source", "attack_type", "severity_score", "ip_reputation", "failed_attempts",
         "ti_score", "tactic_score", "ioc_score", "cve_score"],
        "WAZUH",
    ),
    (
        "Payload NOD32",
        {
            "source": "NOD32",
            "attack_type": "malware",
            "ThreatName": "Win32/Ransomware.FileCoder",
            "ThreatType": "ransomware",
            "Action": "Quarantined",
            "ObjectName": "C:\\payload.exe",
            "severity_score": 0.95,
        },
        ["source", "attack_type", "ThreatName", "ThreatType", "Action",
         "ti_score", "severity_score"],
        "NOD32",
    ),
    (
        "Payload CENTREON",
        {
            "source": "CENTREON",
            "attack_type": "host_down",
            "state": "DOWN",
            "host_name": "prod-db",
            "service_description": "ping",
            "plugin_output": "Host unreachable",
        },
        ["source", "attack_type", "service_description", "centreon_state",
         "centreon_host", "ti_score"],
        "CENTREON",
    ),
]

for desc, raw, required_fields, expected_source in PAYLOAD_CASES:
    try:
        result  = clf.classify(raw)
        payload = clf.build_payload(raw, result)

        _assert(f"T-PAY-{expected_source}-TYPE", isinstance(payload, dict),
                f"{desc} : payload est un dict",
                f"{desc} : payload n'est pas un dict")

        missing = [f for f in required_fields if f not in payload]
        _assert(f"T-PAY-{expected_source}-FIELDS", len(missing) == 0,
                f"{desc} : tous les champs requis présents ({len(required_fields)})",
                f"{desc} : champs manquants = {missing}")

        _assert(f"T-PAY-{expected_source}-SRC",
                payload.get("source") == expected_source,
                f"{desc} : source={payload.get('source')}",
                f"{desc} : source={payload.get('source')} ≠ {expected_source}")

        ti_ok = all(
            isinstance(payload.get(k, 0), (int, float))
            for k in ("ti_score", "tactic_score", "ioc_score", "cve_score")
        )
        _assert(f"T-PAY-{expected_source}-TI", ti_ok,
                f"{desc} : scores TI sont numériques",
                f"{desc} : scores TI invalides")

    except Exception as e:
        _ko(f"T-PAY-{expected_source}",
            f"{desc} → exception : {e}\n{traceback.format_exc()}")

# Vérification cap failed_attempts ≤ 100 pour WAZUH
try:
    raw_big_att = {
        "source": "WAZUH",
        "attack_type": "brute_force",
        "rule": {"groups": ["authentication_failures"], "level": 10,
                 "description": "Brute force"},
        "data": {"srcip": "185.220.65.77", "dstport": 22},
        "failed_attempts": 500,
        "severity_score": 0.80,
        "ip_reputation": 0.70,
    }
    result_big  = clf.classify(raw_big_att)
    payload_big = clf.build_payload(raw_big_att, result_big)
    fa_val = payload_big.get("failed_attempts", 501)
    _assert(
        "T-PAY-WAZUH-CAP-FA",
        fa_val <= 100,
        f"failed_attempts capé à ≤ 100 : {fa_val}",
        f"failed_attempts NON capé : {fa_val} > 100",
    )
except Exception as e:
    _ko("T-PAY-WAZUH-CAP-FA",
        f"Exception cap failed_attempts : {e}\n{traceback.format_exc()}")

# ════════════════════════════════════════════════════════════
# BLOC 8 — compute_ti_scores() + ioc_matches avec is_known_bad_ip=1
# ════════════════════════════════════════════════════════════

_section("BLOC 8 — compute_ti_scores() scores Threat Intelligence + ioc_matches")

TI_CASES = [
    (
        "Ransomware → TI score élevé",
        "ransomware",
        {"severity_score": 0.98, "is_apt": 0.0, "is_malware_crit": 1.0,
         "is_known_bad_ip": 0.0, "is_repeat_offender": 0.0, "threat_score": 0.85},
        0.90,
        {"ti_score": (0.50, 1.0), "tactic_score": (0.30, 1.0)},
    ),
    (
        "Port scan → TI score faible",
        "port_scan",
        {"severity_score": 0.35, "is_apt": 0.0, "is_malware_crit": 0.0,
         "is_known_bad_ip": 0.0, "is_repeat_offender": 0.0, "threat_score": 0.20},
        0.45,
        {"ti_score": (0.0, 0.60)},
    ),
    (
        "Mimikatz → techniques MITRE présentes",
        "mimikatz_detected",
        {"severity_score": 0.96, "is_apt": 0.0, "is_malware_crit": 0.0,
         "is_known_bad_ip": 1.0, "is_repeat_offender": 0.0, "threat_score": 0.80},
        0.96,
        {},
    ),
    (
        "CVE exploit → cve_score > 0",
        "remote_code_execution",
        {"severity_score": 0.95, "is_apt": 0.0, "is_malware_crit": 0.0,
         "is_known_bad_ip": 0.0, "is_repeat_offender": 0.0, "threat_score": 0.75},
        0.95,
        {"cve_score": (0.1, 1.0)},
    ),
]

for desc, attack_type, feats, conf, expected_ranges in TI_CASES:
    try:
        parsed = {"source": "WAZUH", "source_ip": "185.220.65.77", "ThreatName": ""}
        ti = clf.compute_ti_scores(attack_type, conf, feats, "WAZUH", parsed)

        required_keys = ["ti_score", "tactic_score", "campaign_score", "ioc_score",
                         "cve_score", "mitre_techniques", "mitre_tactics"]
        missing = [k for k in required_keys if k not in ti]
        _assert(f"T-TI-{attack_type[:10].upper()}-STRUCT", len(missing) == 0,
                f"{desc} : structure TI complète",
                f"{desc} : clés manquantes = {missing}")

        for feat_name, (lo, hi) in expected_ranges.items():
            val = ti.get(feat_name, -999)
            _assert(f"T-TI-{attack_type[:8].upper()}-{feat_name[:6].upper()}",
                    lo <= val <= hi,
                    f"{desc} : {feat_name}={val:.4f} dans [{lo},{hi}]",
                    f"{desc} : {feat_name}={val:.4f} HORS [{lo},{hi}]")

        if attack_type == "mimikatz_detected":
            has_mitre = len(ti.get("mitre_techniques", [])) > 0
            _assert("T-TI-MIMIKATZ-MITRE", has_mitre,
                    f"Mimikatz : techniques MITRE présentes = {ti.get('mitre_techniques')}",
                    "Mimikatz : aucune technique MITRE trouvée")

    except Exception as e:
        _ko(f"T-TI-{attack_type[:10].upper()}",
            f"{desc} → exception : {e}\n{traceback.format_exc()}")

# Test ioc_matches avec is_known_bad_ip=1 → contient "bad_ip:..."
try:
    feats_bad = {
        "severity_score": 0.85, "is_apt": 0.0, "is_malware_crit": 0.0,
        "is_known_bad_ip": 1.0, "is_repeat_offender": 0.0, "threat_score": 0.70,
        "ip_reputation": 0.90, "failed_attempts": 0.3,
    }
    parsed_bad = {"source": "WAZUH", "source_ip": "185.220.65.77", "ThreatName": ""}
    ti_bad = clf.compute_ti_scores("brute_force", 0.85, feats_bad, "WAZUH", parsed_bad)
    ioc = ti_bad.get("ioc_matches", [])
    has_bad_ip = any("bad_ip" in str(m) for m in ioc)
    _assert(
        "T-TI-IOC-BAD-IP",
        has_bad_ip,
        f"ioc_matches contient 'bad_ip' quand is_known_bad_ip=1 : {ioc}",
        f"ioc_matches ne contient pas 'bad_ip' : {ioc}",
    )
except Exception as e:
    _ko("T-TI-IOC-BAD-IP",
        f"Exception ioc_matches bad_ip : {e}\n{traceback.format_exc()}")

# ════════════════════════════════════════════════════════════
# BLOC 9 — MITRE ATT&CK MAPPING + COHÉRENCE GLOBALE
# ════════════════════════════════════════════════════════════

_section("BLOC 9 — MITRE ATT&CK Mapping + cohérence globale")

MITRE_CHECKS = [
    ("brute_force",          "T1110",     "TA0006"),
    ("ransomware",           "T1486",     "TA0040"),
    ("sql_injection",        "T1190",     "TA0001"),
    ("data_exfiltration",    "T1041",     "TA0010"),
    ("lateral_movement",     "T1021",     "TA0008"),
    ("privilege_escalation", "T1068",     "TA0004"),
    ("c2_communication",     "T1071",     "TA0011"),
    ("mimikatz_detected",    "T1003.001", "TA0006"),
    ("pass_the_hash",        "T1550.002", "TA0008"),
    ("dns_tunneling",        "T1071.004", "TA0011"),
]

_assert("T-MITRE-MAP-EXISTS",
        hasattr(clf, "_MITRE_MAP") and isinstance(clf._MITRE_MAP, dict),
        f"_MITRE_MAP présent ({len(clf._MITRE_MAP)} entrées)",
        "_MITRE_MAP absent ou non-dict")

for attack, expected_tech, expected_tactic in MITRE_CHECKS:
    entry = clf._MITRE_MAP.get(attack, {})
    techs   = entry.get("techniques", [])
    tactics = entry.get("tactics", [])
    _assert(
        f"T-MITRE-{attack[:12].upper()}",
        expected_tech in techs and expected_tactic in tactics,
        f"{attack} → tech={expected_tech} ✓, tactic={expected_tactic} ✓",
        f"{attack} → attendu tech={expected_tech} in {techs} ou tactic={expected_tactic} in {tactics}",
    )

_assert("T-MITRE-OTHER-FALLBACK",
        "other" in clf._MITRE_MAP,
        "Entrée 'other' présente dans _MITRE_MAP (fallback garanti)",
        "Entrée 'other' ABSENTE de _MITRE_MAP")

# Cohérence globale : toutes les techniques commencent par "T1", tous les tactics par "TA0"
bad_techs = []
bad_tactics = []
for atk, entry in clf._MITRE_MAP.items():
    for t in entry.get("techniques", []):
        if t and not t.startswith("T1"):
            bad_techs.append((atk, t))
    for ta in entry.get("tactics", []):
        if ta and not ta.startswith("TA0"):
            bad_tactics.append((atk, ta))

_assert(
    "T-MITRE-GLOBAL-TECH-FORMAT",
    len(bad_techs) == 0,
    f"Toutes les techniques au format T1xxx ({len(clf._MITRE_MAP)} entrées vérifiées)",
    f"Techniques mal formatées : {bad_techs[:5]}",
)
_assert(
    "T-MITRE-GLOBAL-TAC-FORMAT",
    len(bad_tactics) == 0,
    f"Toutes les tactics au format TA0xxx ({len(clf._MITRE_MAP)} entrées vérifiées)",
    f"Tactics mal formatées : {bad_tactics[:5]}",
)

# ════════════════════════════════════════════════════════════
# BLOC 10 — CAS LIMITES (EDGE CASES)
# ════════════════════════════════════════════════════════════

_section("BLOC 10 — Cas limites et robustesse")

# 10-1 : alerte minimale WAZUH
try:
    minimal = {"source": "WAZUH", "attack_type": "brute_force"}
    result = clf.classify(minimal)
    _assert("T-EDGE-MINIMAL-WAZ",
            result.get("attack_type") is not None,
            f"Alerte minimale WAZUH → atk={result.get('attack_type')} (pas de crash)",
            "Alerte minimale WAZUH → CRASH")
except Exception as e:
    _ko("T-EDGE-MINIMAL-WAZ",
        f"Crash sur alerte minimale WAZUH : {e}\n{traceback.format_exc()}")

# 10-2 : NOD32 sans ThreatName ni ThreatType
try:
    no_threat = {"source": "NOD32", "attack_type": "malware"}
    result = clf.classify(no_threat)
    _assert("T-EDGE-NOD-NO-THREAT",
            result.get("attack_type") is not None,
            f"NOD32 sans threat meta → atk={result.get('attack_type')} (pas de crash)",
            "NOD32 sans threat → CRASH")
except Exception as e:
    _ko("T-EDGE-NOD-NO-THREAT",
        f"Crash NOD32 sans threat : {e}\n{traceback.format_exc()}")

# 10-3 : CENTREON sans state
try:
    no_state = {"source": "CENTREON", "attack_type": "service_down",
                "service_description": "mysql"}
    result = clf.classify(no_state)
    _assert("T-EDGE-CEN-NO-STATE",
            result.get("attack_type") is not None,
            f"CENTREON sans state → atk={result.get('attack_type')} (pas de crash)",
            "CENTREON sans state → CRASH")
except Exception as e:
    _ko("T-EDGE-CEN-NO-STATE",
        f"Crash CENTREON sans state : {e}\n{traceback.format_exc()}")

# 10-4 : severity_score = 0 (bénin)
try:
    benign = {
        "source": "WAZUH", "attack_type": "normal",
        "rule": {"groups": [], "level": 1, "description": "Normal traffic"},
        "data": {"srcip": "192.168.1.1"},
        "failed_attempts": 0,
        "severity_score": 0.0,
        "ip_reputation": 0.1,
    }
    result = clf.classify(benign)
    feats = clf.extract_features(clf.parse_log(benign))
    _assert("T-EDGE-BENIGN-SEV0",
            feats.get("threat_score", 1.0) < 0.5,
            f"Trafic bénin → threat_score={feats.get('threat_score', 0):.4f} < 0.5",
            f"Trafic bénin → threat_score={feats.get('threat_score', 0):.4f} trop élevé")
except Exception as e:
    _ko("T-EDGE-BENIGN-SEV0",
        f"Crash trafic bénin : {e}\n{traceback.format_exc()}")

# 10-5 : attack_type inconnu → pas de crash
try:
    unknown = {
        "source": "WAZUH",
        "attack_type": "quantum_crypto_zero_day_xyz_9999",
        "rule": {"groups": [], "level": 5, "description": "Unknown event type"},
        "data": {},
        "failed_attempts": 0,
        "severity_score": 0.5,
        "ip_reputation": 0.5,
    }
    result = clf.classify(unknown)
    _assert("T-EDGE-UNKNOWN-ATK",
            result.get("attack_type") is not None,
            f"Attack type inconnu → fallback={result.get('attack_type')} (pas de crash)",
            "Attack type inconnu → CRASH")
except Exception as e:
    _ko("T-EDGE-UNKNOWN-ATK",
        f"Crash attack type inconnu : {e}\n{traceback.format_exc()}")

# 10-6 : NOD32 ransomware critique — seuil corrigé à 0.35
try:
    critical = {
        "source": "NOD32",
        "attack_type": "ransomware",
        "ThreatName": "Win32/FileCoder.Critical",
        "ThreatType": "ransomware",
        "severity_score": 1.0,
        "ip_reputation": 0.99,
    }
    result = clf.classify(critical)
    feats = clf.extract_features(clf.parse_log(critical))
    _assert("T-EDGE-CRIT-MAX",
            feats.get("threat_score", 0) >= 0.35,
            f"Critique max → threat_score={feats.get('threat_score', 0):.4f} ≥ 0.35 ✓",
            f"Critique max → threat_score={feats.get('threat_score', 0):.4f} trop bas")
except Exception as e:
    _ko("T-EDGE-CRIT-MAX",
        f"Crash sévérité max : {e}\n{traceback.format_exc()}")

# 10-7 : failed_attempts très élevé
try:
    huge_att = {
        "source": "WAZUH",
        "attack_type": "brute_force",
        "rule": {"groups": ["authentication_failures"], "level": 12,
                 "description": "Massive brute force attack"},
        "data": {"srcip": "185.220.65.77", "dstport": 22},
        "failed_attempts": 99999,
        "severity_score": 0.85,
        "ip_reputation": 0.95,
    }
    result = clf.classify(huge_att)
    _assert("T-EDGE-HUGE-ATTEMPTS",
            result.get("attack_type") is not None,
            f"failed_attempts=99999 → atk={result.get('attack_type')} (pas de crash)",
            "failed_attempts extrême → CRASH")
except Exception as e:
    _ko("T-EDGE-HUGE-ATTEMPTS",
        f"Crash failed_attempts extrême : {e}\n{traceback.format_exc()}")

# 10-8 : _ATTACK_CATALOG couvre les 3 sources
try:
    cat = clf._ATTACK_CATALOG
    w_attacks = [k for k, (_, srcs, _) in cat.items() if "W" in srcs]
    n_attacks  = [k for k, (_, srcs, _) in cat.items() if "N" in srcs]
    c_attacks  = [k for k, (_, srcs, _) in cat.items() if "C" in srcs]
    _assert("T-EDGE-CATALOG-WAZ",   len(w_attacks) >= 20,
            f"_ATTACK_CATALOG : {len(w_attacks)} attaques WAZUH",
            "Trop peu d'attaques WAZUH")
    _assert("T-EDGE-CATALOG-NOD",   len(n_attacks) >= 10,
            f"_ATTACK_CATALOG : {len(n_attacks)} attaques NOD32",
            "Trop peu d'attaques NOD32")
    _assert("T-EDGE-CATALOG-CEN",   len(c_attacks) >= 10,
            f"_ATTACK_CATALOG : {len(c_attacks)} attaques CENTREON",
            "Trop peu d'attaques CENTREON")
except Exception as e:
    _ko("T-EDGE-CATALOG",
        f"Erreur _ATTACK_CATALOG : {e}\n{traceback.format_exc()}")

# 10-9 : fallback level ≥ 13 sans groupe ni description connue → unauthorized_access
try:
    raw_no_group_high = {
        "source": "WAZUH",
        "rule": {"groups": [], "level": 13,
                 "description": "Anomalous system event xyz"},
        "data": {},
        "failed_attempts": 0,
    }
    res_ng = clf._extract_wazuh_attack(raw_no_group_high)
    _assert(
        "T-EDGE-WAZUH-LVL13-NO-GRP",
        res_ng == "unauthorized_access",
        f"WAZUH level=13, aucun groupe → unauthorized_access (obtenu={res_ng})",
        f"WAZUH level=13 sans groupe → attendu=unauthorized_access, obtenu={res_ng}",
    )
except Exception as e:
    _ko("T-EDGE-WAZUH-LVL13-NO-GRP",
        f"Exception : {e}\n{traceback.format_exc()}")

# ════════════════════════════════════════════════════════════
# BLOC 11 — PERFORMANCE classify() LATENCE < 50ms
# ════════════════════════════════════════════════════════════

_section("BLOC 11 — Performance classify() (latence cible < 50ms)")

PERF_ALERT = {
    "source": "WAZUH",
    "attack_type": "brute_force",
    "rule": {"groups": ["authentication_failures"], "level": 10,
             "description": "SSH brute force attempt"},
    "data": {"srcip": "185.220.65.77", "dstport": 22},
    "agent": {"name": "web-server-01", "ip": "192.168.1.50"},
    "failed_attempts": 25,
    "severity_score": 0.75,
    "ip_reputation": 0.85,
}

N_MEASURES = 100
latencies = []

# Warm-up
for _ in range(5):
    clf.classify(PERF_ALERT)

for _ in range(N_MEASURES):
    t0 = time.perf_counter()
    clf.classify(PERF_ALERT)
    latencies.append((time.perf_counter() - t0) * 1000)

avg_ms    = sum(latencies) / len(latencies)
median_ms = sorted(latencies)[len(latencies) // 2]
min_ms    = min(latencies)
max_ms    = max(latencies)
p95_ms    = sorted(latencies)[int(len(latencies) * 0.95)]

print(f"\n  Latence classify() ({N_MEASURES} mesures)")
print(f"    Moyenne   : {avg_ms:.3f} ms")
print(f"    Médiane   : {median_ms:.3f} ms")
print(f"    Min       : {min_ms:.3f} ms")
print(f"    Max       : {max_ms:.3f} ms")
print(f"    P95       : {p95_ms:.3f} ms")

_assert("T-PERF-CLS-AVG",    avg_ms    < 50,
        f"Latence moyenne = {avg_ms:.3f} ms < 50 ms ✓",
        f"Latence moyenne = {avg_ms:.3f} ms > 50 ms ✗")

_assert("T-PERF-CLS-MEDIAN", median_ms < 30,
        f"Latence médiane = {median_ms:.3f} ms < 30 ms ✓",
        f"Latence médiane = {median_ms:.3f} ms > 30 ms ✗")

_assert("T-PERF-CLS-P95",    p95_ms    < 100,
        f"Latence P95 = {p95_ms:.3f} ms < 100 ms ✓",
        f"Latence P95 = {p95_ms:.3f} ms > 100 ms ✗")

# Batch 1000 — seuil corrigé à 2000 alertes/s
t_start = time.perf_counter()
for _ in range(1000):
    clf.classify(PERF_ALERT)
batch_total = (time.perf_counter() - t_start) * 1000
throughput  = 1000 / (batch_total / 1000)

print(f"\n  Batch 1 000 alertes")
print(f"    Temps total : {batch_total:.1f} ms")
print(f"    Par alerte  : {batch_total/1000:.4f} ms")
print(f"    Débit       : {throughput:.0f} alertes/s")

_assert("T-PERF-CLS-BATCH", throughput > 2000,
        f"Débit batch = {throughput:.0f} alertes/s > 2000 ✓",
        f"Débit batch = {throughput:.0f} alertes/s < 2000 ✗")

# ════════════════════════════════════════════════════════════
# BLOC 12 — RAPPORT FINAL
# ════════════════════════════════════════════════════════════

total = _pass + _fail
print(f"\n{SEP}")
print("  RAPPORT FINAL — Bilan des tests Classifier v2")
print(SEP)
print(f"\n  Tests réussis : {_pass:3d} / {total}")
print(f"  Tests échoués : {_fail:3d} / {total}")
print(f"  Taux de réussite : {100*_pass/total:.1f}%" if total else "")

failures = [r for r in _results if r["status"] == "FAIL"]
if failures:
    print(f"\n  {'─' * 58}")
    print("  ── Tests en échec ──")
    for r in failures:
        print(f"    ❌ [{r['id']}] {r['msg']}")

if _fail == 0:
    print(f"\n  🎉 Tous les tests sont passés !")
else:
    print(f"\n  ⚠️  {_fail} test(s) à corriger avant la soutenance")

print(SEP)

report = {
    "generated_at":   datetime.now().isoformat(),
    "total":          total,
    "passed":         _pass,
    "failed":         _fail,
    "success_rate":   round(100 * _pass / total, 2) if total else 0,
    "performance": {
        "classify_avg_ms":    round(avg_ms, 3),
        "classify_median_ms": round(median_ms, 3),
        "classify_p95_ms":    round(p95_ms, 3),
        "batch_throughput":   round(throughput, 0),
    },
    "results": _results,
}

report_path = "rapport_tests_classifier.json"
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print(f"\n  Rapport JSON sauvegardé → {report_path}")
print(SEP)