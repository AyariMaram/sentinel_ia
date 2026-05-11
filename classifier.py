#!/usr/bin/env python3
"""
classifier.py — Sentinel AI v5.0 (Windows)
============================================
Receiver + ML Classifier pour Windows

Flux complet :
  Ubuntu sender → TCP JSON → Extraction features → Quick ID (règles)
               → ML Ensemble (fallback) → POST /process_alert

Sources supportées : WAZUH | NOD32 | CENTREON
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import re
import socket
import socketserver
import sys
import threading
import time
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import requests

# ── .env support ──────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── optional deps ─────────────────────────────────────────────
try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False
    xgb = None

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════

LOG_FILE  = os.getenv("LOG_FILE", "classifier.log")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] [%(threadName)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ],
)
log = logging.getLogger("classifier")

# ══════════════════════════════════════════════════════════════
# CONFIG — depuis .env
# ══════════════════════════════════════════════════════════════

LISTEN_HOST  = os.getenv("LISTEN_HOST", "0.0.0.0")
LISTEN_PORT  = int(os.getenv("LISTEN_PORT", "9999"))

API_URL          = os.getenv("API_URL",         "http://localhost:8000/process_alert")
API_TOKEN_URL    = os.getenv("API_TOKEN_URL",   "http://localhost:8000/login")
API_REFRESH_URL  = os.getenv("API_REFRESH_URL", "http://localhost:8000/refresh")
API_LOGOUT_URL   = os.getenv("API_LOGOUT_URL",  "http://localhost:8000/logout")
API_ME_URL       = os.getenv("API_ME_URL",      "http://localhost:8000/me")
API_EMAIL        = os.getenv("API_EMAIL",        "")
API_PASSWORD     = os.getenv("API_PASSWORD",     "")
API_TIMEOUT      = int(os.getenv("API_TIMEOUT",  "30"))
WORKER_COUNT     = int(os.getenv("WORKER_COUNT", "4"))

ACCESS_TOKEN_TTL_MIN     = int(os.getenv("ACCESS_TOKEN_TTL_MIN",     "15"))
TOKEN_REFRESH_MARGIN_SEC = int(os.getenv("TOKEN_REFRESH_MARGIN_SEC", "180"))
SESSION_MAX_HOURS        = int(os.getenv("SESSION_MAX_HOURS",        "8"))

MODEL_DIR_NAME     = os.getenv("MODEL_DIR", "model_text")
MODEL_DIR          = Path(__file__).parent / MODEL_DIR_NAME
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH         = MODEL_DIR / "attack_classifier.pkl"
SCALER_PATH        = MODEL_DIR / "scaler.pkl"
ENCODER_PATH       = MODEL_DIR / "encoders.pkl"
META_PATH          = MODEL_DIR / "meta.json"

DLQ_FILE           = os.getenv("DLQ_FILE", "dead_letter.jsonl")
RETRAIN_INTERVAL   = int(os.getenv("RETRAIN_INTERVAL", "300"))
RETRAIN_MIN_SAMPLES= int(os.getenv("RETRAIN_MIN_SAMPLES", "50"))
NOVELTY_CONF_MIN   = float(os.getenv("NOVELTY_CONF_MIN", "0.40"))
TRAIN_SAMPLES      = 6_000

# Circuit-breaker
CB_FAIL_THRESHOLD  = int(os.getenv("CB_FAIL_THRESHOLD", "3"))
CB_RECOVERY_SEC    = int(os.getenv("CB_RECOVERY_SEC",   "20"))

# Retry
RETRY_MAX          = int(os.getenv("RETRY_MAX",  "3"))
RETRY_BASE         = float(os.getenv("RETRY_BASE", "2.0"))

# ══════════════════════════════════════════════════════════════
# AUTH MANAGER
# ══════════════════════════════════════════════════════════════

class _AuthManager:
    def __init__(self) -> None:
        self._lock          = threading.Lock()
        self._access_token  : Optional[str] = None
        self._refresh_token : Optional[str] = None
        self._token_expiry  : float = 0.0
        self._session_start : float = 0.0
        self._logged_in     : bool  = False

    def get_bearer(self) -> str:
        with self._lock:
            self._ensure_valid()
            return f"Bearer {self._access_token}" if self._access_token else ""

    def logout(self) -> None:
        with self._lock:
            self._do_logout()

    def is_authenticated(self) -> bool:
        with self._lock:
            return bool(self._access_token) and self._logged_in

    def _ensure_valid(self) -> None:
        now = time.time()
        if self._logged_in and self._session_start > 0:
            if now - self._session_start > SESSION_MAX_HOURS * 3600:
                log.info("[Auth] Session max → re-login")
                self._do_logout()
        if not self._logged_in or not self._access_token:
            self._do_login()
            return
        if now >= (self._token_expiry - TOKEN_REFRESH_MARGIN_SEC):
            log.info("[Auth] Token proche expiry → refresh")
            self._do_refresh()

    def _do_login(self) -> None:
        if not API_EMAIL or not API_PASSWORD:
            log.warning("[Auth] API_EMAIL/API_PASSWORD non définis — mode sans auth")
            return
        try:
            resp = requests.post(
                API_TOKEN_URL,
                json={"email": API_EMAIL, "password": API_PASSWORD},
                timeout=API_TIMEOUT,
            )
            if resp.status_code == 200:
                data = resp.json()
                self._access_token  = data.get("token") or data.get("access_token")
                self._refresh_token = data.get("refresh_token")
                self._token_expiry  = time.time() + ACCESS_TOKEN_TTL_MIN * 60
                self._session_start = time.time()
                self._logged_in     = True
                log.info(f"[Auth] ✓ Login réussi — user={API_EMAIL}")
            elif resp.status_code == 401:
                log.error("[Auth] Login échoué — identifiants incorrects")
            else:
                log.error(f"[Auth] Login HTTP {resp.status_code}: {resp.text[:200]}")
        except Exception as exc:
            log.error(f"[Auth] Erreur login : {exc}")

    def _do_refresh(self) -> None:
        if not self._refresh_token:
            self._do_login()
            return
        try:
            resp = requests.post(
                API_REFRESH_URL,
                json={"refresh_token": self._refresh_token},
                timeout=API_TIMEOUT,
            )
            if resp.status_code == 200:
                data = resp.json()
                self._access_token  = data.get("token") or data.get("access_token")
                self._refresh_token = data.get("refresh_token", self._refresh_token)
                self._token_expiry  = time.time() + ACCESS_TOKEN_TTL_MIN * 60
                log.info("[Auth] ✓ Token rafraîchi")
            else:
                self._access_token = None
                self._refresh_token = None
                self._logged_in = False
                self._do_login()
        except Exception as exc:
            log.error(f"[Auth] Erreur refresh : {exc}")
            self._do_login()

    def _do_logout(self) -> None:
        if self._refresh_token and self._logged_in:
            try:
                requests.post(
                    API_LOGOUT_URL,
                    json={"refresh_token": self._refresh_token},
                    headers={"Authorization": f"Bearer {self._access_token}"},
                    timeout=API_TIMEOUT,
                )
                log.info("[Auth] ✓ Logout envoyé")
            except Exception as exc:
                log.warning(f"[Auth] Logout échoué (ignoré) : {exc}")
        self._access_token  = None
        self._refresh_token = None
        self._logged_in     = False
        self._token_expiry  = 0.0
        self._session_start = 0.0


_auth = _AuthManager()


def _token_refresh_loop() -> None:
    while True:
        time.sleep(60)
        try:
            _ = _auth.get_bearer()
        except Exception as exc:
            log.error(f"[Auth] Refresh loop : {exc}")


# ══════════════════════════════════════════════════════════════
# CIRCUIT BREAKER
# ══════════════════════════════════════════════════════════════

class _CircuitBreaker:
    def __init__(self, fail_threshold: int = CB_FAIL_THRESHOLD, recovery_sec: float = CB_RECOVERY_SEC):
        self._lock         = threading.Lock()
        self._failures     = 0
        self._threshold    = fail_threshold
        self._recovery_sec = recovery_sec
        self._opened_at    : Optional[float] = None
        self._state        = "closed"  # closed | open | half-open

    def is_open(self) -> bool:
        with self._lock:
            if self._state == "open":
                if time.time() - self._opened_at >= self._recovery_sec:
                    self._state = "half-open"
                    log.info("[CB] Half-open — test prochain envoi")
                    return False
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            if self._state != "closed":
                log.info("[CB] Closed — API de nouveau disponible")
            self._state = "closed"
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self._threshold:
                self._state     = "open"
                self._opened_at = time.time()
                log.warning(f"[CB] OPEN — {self._failures} échecs consécutifs")


_cb = _CircuitBreaker()

# ══════════════════════════════════════════════════════════════
# MITRE ATT&CK MAPPING
# ══════════════════════════════════════════════════════════════

_MITRE_MAP: Dict[str, Dict[str, Any]] = {
    "brute_force":               {"techniques": ["T1110"],          "tactics": ["TA0006"]},
    "ssh_brute_force":           {"techniques": ["T1110.001"],       "tactics": ["TA0006"]},
    "rdp_brute_force":           {"techniques": ["T1110.001"],       "tactics": ["TA0006"]},
    "failed_login_attempts":     {"techniques": ["T1110"],           "tactics": ["TA0006"]},
    "credential_stuffing":       {"techniques": ["T1110.004"],       "tactics": ["TA0006"]},
    "password_spraying":         {"techniques": ["T1110.003"],       "tactics": ["TA0006"]},
    "unauthorized_access":       {"techniques": ["T1078"],           "tactics": ["TA0001","TA0005"]},
    "account_takeover":          {"techniques": ["T1078","T1110"],   "tactics": ["TA0006","TA0005"]},
    "session_hijacking":         {"techniques": ["T1563","T1550"],   "tactics": ["TA0008"]},
    "sql_injection":             {"techniques": ["T1190"],           "tactics": ["TA0001"]},
    "blind_sql_injection":       {"techniques": ["T1190"],           "tactics": ["TA0001"]},
    "xss":                       {"techniques": ["T1190"],           "tactics": ["TA0001"]},
    "stored_xss":                {"techniques": ["T1190"],           "tactics": ["TA0001"]},
    "reflected_xss":             {"techniques": ["T1190"],           "tactics": ["TA0001"]},
    "csrf":                      {"techniques": ["T1185"],           "tactics": ["TA0009"]},
    "file_inclusion":            {"techniques": ["T1190"],           "tactics": ["TA0001"]},
    "local_file_inclusion":      {"techniques": ["T1190"],           "tactics": ["TA0001"]},
    "remote_file_inclusion":     {"techniques": ["T1190"],           "tactics": ["TA0001"]},
    "path_traversal":            {"techniques": ["T1190"],           "tactics": ["TA0001"]},
    "command_injection":         {"techniques": ["T1059","T1190"],   "tactics": ["TA0001","TA0002"]},
    "remote_code_execution":     {"techniques": ["T1059","T1190"],   "tactics": ["TA0001","TA0002"]},
    "web_shell":                 {"techniques": ["T1505.003"],       "tactics": ["TA0003"]},
    "deserialization_attack":    {"techniques": ["T1190"],           "tactics": ["TA0001"]},
    "web_attack":                {"techniques": ["T1190"],           "tactics": ["TA0001"]},
    "trojan":                    {"techniques": ["T1204","T1059"],   "tactics": ["TA0002"]},
    "ransomware":                {"techniques": ["T1486"],           "tactics": ["TA0040"]},
    "worm":                      {"techniques": ["T1091","T1204"],   "tactics": ["TA0008","TA0002"]},
    "spyware":                   {"techniques": ["T1056","T1113"],   "tactics": ["TA0009"]},
    "adware":                    {"techniques": ["T1204"],           "tactics": ["TA0002"]},
    "rootkit":                   {"techniques": ["T1014"],           "tactics": ["TA0005"]},
    "keylogger":                 {"techniques": ["T1056.001"],       "tactics": ["TA0009"]},
    "crypto_miner":              {"techniques": ["T1496"],           "tactics": ["TA0040"]},
    "backdoor":                  {"techniques": ["T1543","T1505"],   "tactics": ["TA0003"]},
    "dropper":                   {"techniques": ["T1204","T1059"],   "tactics": ["TA0002"]},
    "virus":                     {"techniques": ["T1204"],           "tactics": ["TA0002"]},
    "botnet_activity":           {"techniques": ["T1583.005","T1071"],"tactics": ["TA0011"]},
    "malware_execution":         {"techniques": ["T1204","T1059"],   "tactics": ["TA0002"]},
    "rat":                       {"techniques": ["T1219"],           "tactics": ["TA0011"]},
    "downloader":                {"techniques": ["T1105"],           "tactics": ["TA0011"]},
    "exploit":                   {"techniques": ["T1203","T1190"],   "tactics": ["TA0002"]},
    "banker":                    {"techniques": ["T1056","T1539"],   "tactics": ["TA0009"]},
    "stealer":                   {"techniques": ["T1555","T1539"],   "tactics": ["TA0006","TA0009"]},
    "packed_malware":            {"techniques": ["T1027"],           "tactics": ["TA0005"]},
    "infected_file":             {"techniques": ["T1204.002"],       "tactics": ["TA0002"]},
    "malicious_attachment":      {"techniques": ["T1566.001"],       "tactics": ["TA0001"]},
    "dangerous_script":          {"techniques": ["T1059"],           "tactics": ["TA0002"]},
    "javascript_malware":        {"techniques": ["T1059.007"],       "tactics": ["TA0002"]},
    "vbscript_malware":          {"techniques": ["T1059.005"],       "tactics": ["TA0002"]},
    "office_macro_attack":       {"techniques": ["T1137","T1566.001"],"tactics": ["TA0001","TA0002"]},
    "pdf_exploit":               {"techniques": ["T1203"],           "tactics": ["TA0002"]},
    "suspicious_memory_access":  {"techniques": ["T1055"],           "tactics": ["TA0005"]},
    "malicious_macro":           {"techniques": ["T1137"],           "tactics": ["TA0002"]},
    "powershell_attack":         {"techniques": ["T1059.001"],       "tactics": ["TA0002"]},
    "exploit_attempt":           {"techniques": ["T1203","T1190"],   "tactics": ["TA0002"]},
    "exploit_blocked":           {"techniques": ["T1203"],           "tactics": ["TA0002"]},
    "persistence_detected":      {"techniques": ["T1053","T1543"],   "tactics": ["TA0003"]},
    "registry_modification":     {"techniques": ["T1112"],           "tactics": ["TA0005"]},
    "startup_modification":      {"techniques": ["T1547"],           "tactics": ["TA0003"]},
    "process_hollowing":         {"techniques": ["T1055.012"],       "tactics": ["TA0005"]},
    "code_injection":            {"techniques": ["T1055"],           "tactics": ["TA0005"]},
    "mimikatz_detected":         {"techniques": ["T1003.001"],       "tactics": ["TA0006"]},
    "pass_the_hash":             {"techniques": ["T1550.002"],       "tactics": ["TA0008"]},
    "pass_the_ticket":           {"techniques": ["T1550.003"],       "tactics": ["TA0008"]},
    "kerberoasting":             {"techniques": ["T1558.003"],       "tactics": ["TA0006"]},
    "golden_ticket":             {"techniques": ["T1558.001"],       "tactics": ["TA0006"]},
    "silver_ticket":             {"techniques": ["T1558.002"],       "tactics": ["TA0006"]},
    "privilege_escalation":      {"techniques": ["T1068","T1078"],   "tactics": ["TA0004"]},
    "token_impersonation":       {"techniques": ["T1134"],           "tactics": ["TA0004"]},
    "lateral_movement":          {"techniques": ["T1021","T1570"],   "tactics": ["TA0008"]},
    "persistence_registry":      {"techniques": ["T1547.001"],       "tactics": ["TA0003"]},
    "port_scan":                 {"techniques": ["T1046"],           "tactics": ["TA0007"]},
    "reconnaissance":            {"techniques": ["T1595","T1046"],   "tactics": ["TA0043"]},
    "dos_attack":                {"techniques": ["T1499"],           "tactics": ["TA0040"]},
    "ddos_attack":               {"techniques": ["T1498"],           "tactics": ["TA0040"]},
    "arp_spoofing":              {"techniques": ["T1557.002"],       "tactics": ["TA0009"]},
    "dns_tunneling":             {"techniques": ["T1071.004"],       "tactics": ["TA0011"]},
    "c2_communication":          {"techniques": ["T1071","T1095"],   "tactics": ["TA0011"]},
    "suspicious_traffic_spike":  {"techniques": ["T1498","T1499"],   "tactics": ["TA0040"]},
    "beaconing_activity":        {"techniques": ["T1071","T1132"],   "tactics": ["TA0011"]},
    "man_in_the_middle":         {"techniques": ["T1557"],           "tactics": ["TA0009"]},
    "botnet_connection":         {"techniques": ["T1583.005"],       "tactics": ["TA0011"]},
    "malicious_domain":          {"techniques": ["T1071.001"],       "tactics": ["TA0011"]},
    "phishing_site":             {"techniques": ["T1566","T1598"],   "tactics": ["TA0001"]},
    "c2_server_contact":         {"techniques": ["T1071","T1095"],   "tactics": ["TA0011"]},
    "suspicious_dns_request":    {"techniques": ["T1071.004"],       "tactics": ["TA0011"]},
    "ddos_suspected":            {"techniques": ["T1498"],           "tactics": ["TA0040"]},
    "network_flood":             {"techniques": ["T1498","T1499"],   "tactics": ["TA0040"]},
    "high_connection_rate":      {"techniques": ["T1498"],           "tactics": ["TA0040"]},
    "suspicious_network_scan":   {"techniques": ["T1046"],           "tactics": ["TA0007"]},
    "data_exfiltration":         {"techniques": ["T1041","T1048"],   "tactics": ["TA0010"]},
    "sensitive_file_access":     {"techniques": ["T1005","T1083"],   "tactics": ["TA0009"]},
    "suspicious_download":       {"techniques": ["T1105"],           "tactics": ["TA0011"]},
    "suspicious_upload":         {"techniques": ["T1041"],           "tactics": ["TA0010"]},
    "insider_threat":            {"techniques": ["T1078","T1005"],   "tactics": ["TA0006","TA0009"]},
    "suspicious_process":        {"techniques": ["T1543","T1059"],   "tactics": ["TA0002"]},
    "malicious_powershell":      {"techniques": ["T1059.001"],       "tactics": ["TA0002"]},
    "encoded_command":           {"techniques": ["T1059.001","T1027"],"tactics": ["TA0002","TA0005"]},
    "process_injection":         {"techniques": ["T1055"],           "tactics": ["TA0005"]},
    "dll_injection":             {"techniques": ["T1055.001"],       "tactics": ["TA0005"]},
    "log_tampering":             {"techniques": ["T1562.002"],       "tactics": ["TA0005"]},
    "unauthorized_service":      {"techniques": ["T1543"],           "tactics": ["TA0003"]},
    "host_down":                 {"techniques": ["T1499"],           "tactics": ["TA0040"]},
    "service_down":              {"techniques": ["T1489"],           "tactics": ["TA0040"]},
    "network_timeout":           {"techniques": ["T1499"],           "tactics": ["TA0040"]},
    "database_unreachable":      {"techniques": ["T1489","T1485"],   "tactics": ["TA0040"]},
    "web_service_down":          {"techniques": ["T1489"],           "tactics": ["TA0040"]},
    "dns_failure":               {"techniques": ["T1498"],           "tactics": ["TA0040"]},
    "smtp_failure":              {"techniques": ["T1489"],           "tactics": ["TA0040"]},
    "backup_failed":             {"techniques": ["T1490"],           "tactics": ["TA0040"]},
    "high_cpu":                  {"techniques": ["T1496"],           "tactics": ["TA0040"]},
    "high_memory":               {"techniques": ["T1496"],           "tactics": ["TA0040"]},
    "disk_full":                 {"techniques": ["T1485","T1490"],   "tactics": ["TA0040"]},
    "unusual_bandwidth_usage":   {"techniques": ["T1030","T1048"],   "tactics": ["TA0010"]},
    "firewall_disabled":         {"techniques": ["T1562.004"],       "tactics": ["TA0005"]},
    "unauthorized_port_open":    {"techniques": ["T1571"],           "tactics": ["TA0011"]},
    "certificate_expired":       {"techniques": ["T1588.003"],       "tactics": ["TA0042"]},
    "ssl_failure":               {"techniques": ["T1557.001"],       "tactics": ["TA0009"]},
    "brute_force_detected":      {"techniques": ["T1110"],           "tactics": ["TA0006"]},
    "unauthorized_service_started":{"techniques": ["T1543"],         "tactics": ["TA0003"]},
    "apt_activity":              {"techniques": ["T1566","T1190","T1059"],"tactics": ["TA0001","TA0002","TA0003"]},
    "zero_day_exploit":          {"techniques": ["T1190","T1203"],   "tactics": ["TA0001","TA0002"]},
    "supply_chain_attack":       {"techniques": ["T1195"],           "tactics": ["TA0001"]},
    "firmware_attack":           {"techniques": ["T1542"],           "tactics": ["TA0003"]},
    "uefi_rootkit":              {"techniques": ["T1542.001"],       "tactics": ["TA0003"]},
    "cloud_account_takeover":    {"techniques": ["T1078.004"],       "tactics": ["TA0006"]},
    "container_escape":          {"techniques": ["T1611"],           "tactics": ["TA0004"]},
    "kubernetes_attack":         {"techniques": ["T1611","T1610"],   "tactics": ["TA0004"]},
    "docker_breakout":           {"techniques": ["T1611"],           "tactics": ["TA0004"]},
    "api_abuse":                 {"techniques": ["T1106","T1190"],   "tactics": ["TA0002"]},
    "oauth_token_theft":         {"techniques": ["T1528"],           "tactics": ["TA0006"]},
    "shadow_it_activity":        {"techniques": ["T1072"],           "tactics": ["TA0002"]},
    "insider_attack":            {"techniques": ["T1078"],           "tactics": ["TA0006"]},
    "nation_state_attack":       {"techniques": ["T1566","T1190","T1059","T1003"],
                                  "tactics": ["TA0001","TA0002","TA0006"]},
    "other":                     {"techniques": [],                  "tactics": []},
}

_TACTIC_LABELS: Dict[str, str] = {
    "TA0001": "Initial Access",      "TA0002": "Execution",
    "TA0003": "Persistence",         "TA0004": "Privilege Escalation",
    "TA0005": "Defense Evasion",     "TA0006": "Credential Access",
    "TA0007": "Discovery",           "TA0008": "Lateral Movement",
    "TA0009": "Collection",          "TA0010": "Exfiltration",
    "TA0011": "Command and Control", "TA0040": "Impact",
    "TA0042": "Resource Development","TA0043": "Reconnaissance",
}

# ══════════════════════════════════════════════════════════════
# TAXONOMIE ATTAQUES
# ══════════════════════════════════════════════════════════════

_ATTACK_CATALOG: Dict[str, Tuple[float, List[str], str]] = {
    "brute_force":                  (0.72, ["W","C"],    "auth"),
    "ssh_brute_force":              (0.75, ["W"],        "auth"),
    "rdp_brute_force":              (0.78, ["W"],        "auth"),
    "failed_login_attempts":        (0.52, ["W","C"],    "auth"),
    "credential_stuffing":          (0.80, ["W"],        "auth"),
    "password_spraying":            (0.77, ["W"],        "auth"),
    "unauthorized_access":          (0.78, ["W","C"],    "auth"),
    "account_takeover":             (0.85, ["W"],        "auth"),
    "session_hijacking":            (0.82, ["W"],        "auth"),
    "sql_injection":                (0.85, ["W"],        "web"),
    "blind_sql_injection":          (0.88, ["W"],        "web"),
    "xss":                          (0.65, ["W"],        "web"),
    "stored_xss":                   (0.72, ["W"],        "web"),
    "reflected_xss":                (0.65, ["W"],        "web"),
    "csrf":                         (0.60, ["W"],        "web"),
    "file_inclusion":               (0.80, ["W"],        "web"),
    "local_file_inclusion":         (0.78, ["W"],        "web"),
    "remote_file_inclusion":        (0.85, ["W"],        "web"),
    "path_traversal":               (0.75, ["W"],        "web"),
    "command_injection":            (0.88, ["W"],        "web"),
    "remote_code_execution":        (0.95, ["W"],        "web"),
    "web_shell":                    (0.92, ["W"],        "web"),
    "deserialization_attack":       (0.88, ["W"],        "web"),
    "web_attack":                   (0.74, ["W"],        "web"),
    "trojan":                       (0.89, ["N","W"],    "malware"),
    "ransomware":                   (0.98, ["N","W"],    "malware"),
    "worm":                         (0.93, ["N","W"],    "malware"),
    "spyware":                      (0.82, ["N"],        "malware"),
    "adware":                       (0.38, ["N"],        "malware"),
    "rootkit":                      (0.95, ["N","W"],    "malware"),
    "keylogger":                    (0.84, ["N","W"],    "malware"),
    "crypto_miner":                 (0.77, ["N","W"],    "malware"),
    "backdoor":                     (0.88, ["N","W"],    "malware"),
    "dropper":                      (0.82, ["N"],        "malware"),
    "virus":                        (0.79, ["N"],        "malware"),
    "botnet_activity":              (0.88, ["N","W"],    "malware"),
    "malware_execution":            (0.85, ["N","W"],    "malware"),
    "rat":                          (0.91, ["N"],        "malware"),
    "downloader":                   (0.75, ["N"],        "malware"),
    "exploit":                      (0.88, ["N","W"],    "malware"),
    "banker":                       (0.90, ["N"],        "malware"),
    "stealer":                      (0.88, ["N"],        "malware"),
    "packed_malware":               (0.80, ["N"],        "malware"),
    "infected_file":                (0.75, ["N"],        "malware"),
    "malicious_attachment":         (0.80, ["N"],        "malware"),
    "dangerous_script":             (0.78, ["N","W"],    "malware"),
    "javascript_malware":           (0.80, ["N","W"],    "malware"),
    "vbscript_malware":             (0.78, ["N"],        "malware"),
    "office_macro_attack":          (0.82, ["N"],        "malware"),
    "pdf_exploit":                  (0.80, ["N"],        "malware"),
    "suspicious_memory_access":     (0.82, ["N","W"],    "behavioral"),
    "malicious_macro":              (0.80, ["N","W"],    "behavioral"),
    "powershell_attack":            (0.85, ["N","W"],    "behavioral"),
    "exploit_attempt":              (0.82, ["N","W"],    "behavioral"),
    "exploit_blocked":              (0.75, ["N","W"],    "behavioral"),
    "persistence_detected":         (0.85, ["N","W"],    "behavioral"),
    "registry_modification":        (0.75, ["N","W"],    "behavioral"),
    "startup_modification":         (0.80, ["N","W"],    "behavioral"),
    "process_hollowing":            (0.88, ["N","W"],    "behavioral"),
    "code_injection":               (0.88, ["N","W"],    "behavioral"),
    "mimikatz_detected":            (0.96, ["W"],        "ad_windows"),
    "pass_the_hash":                (0.93, ["W"],        "ad_windows"),
    "pass_the_ticket":              (0.93, ["W"],        "ad_windows"),
    "kerberoasting":                (0.88, ["W"],        "ad_windows"),
    "golden_ticket":                (0.98, ["W"],        "ad_windows"),
    "silver_ticket":                (0.95, ["W"],        "ad_windows"),
    "privilege_escalation":         (0.90, ["W"],        "ad_windows"),
    "token_impersonation":          (0.88, ["W"],        "ad_windows"),
    "lateral_movement":             (0.88, ["W"],        "ad_windows"),
    "persistence_registry":         (0.80, ["W"],        "ad_windows"),
    "port_scan":                    (0.45, ["W","C"],    "network"),
    "reconnaissance":               (0.50, ["W","C"],    "network"),
    "dos_attack":                   (0.75, ["W","C"],    "network"),
    "ddos_attack":                  (0.85, ["W","C"],    "network"),
    "arp_spoofing":                 (0.68, ["W"],        "network"),
    "dns_tunneling":                (0.80, ["W"],        "network"),
    "c2_communication":             (0.93, ["W","N"],    "network"),
    "suspicious_traffic_spike":     (0.62, ["W","C"],    "network"),
    "beaconing_activity":           (0.85, ["W"],        "network"),
    "man_in_the_middle":            (0.88, ["W"],        "network"),
    "botnet_connection":            (0.88, ["N","W"],    "network"),
    "malicious_domain":             (0.82, ["N","W"],    "network"),
    "phishing_site":                (0.75, ["N"],        "network"),
    "c2_server_contact":            (0.90, ["N","W"],    "network"),
    "suspicious_dns_request":       (0.70, ["N","W"],    "network"),
    "ddos_suspected":               (0.82, ["C"],        "network"),
    "network_flood":                (0.80, ["C"],        "network"),
    "high_connection_rate":         (0.72, ["C"],        "network"),
    "suspicious_network_scan":      (0.68, ["C"],        "network"),
    "data_exfiltration":            (0.91, ["W"],        "data_theft"),
    "sensitive_file_access":        (0.80, ["W"],        "data_theft"),
    "suspicious_download":          (0.70, ["W","N"],    "data_theft"),
    "suspicious_upload":            (0.72, ["W"],        "data_theft"),
    "insider_threat":               (0.85, ["W","C"],    "data_theft"),
    "suspicious_process":           (0.68, ["W"],        "system"),
    "malicious_powershell":         (0.85, ["W"],        "system"),
    "encoded_command":              (0.80, ["W"],        "system"),
    "process_injection":            (0.88, ["W"],        "system"),
    "dll_injection":                (0.88, ["W"],        "system"),
    "log_tampering":                (0.84, ["W"],        "system"),
    "unauthorized_service":         (0.66, ["W","C"],    "system"),
    "host_down":                    (0.91, ["C"],        "infra"),
    "service_down":                 (0.85, ["C"],        "infra"),
    "network_timeout":              (0.58, ["C"],        "infra"),
    "database_unreachable":         (0.81, ["C"],        "infra"),
    "web_service_down":             (0.80, ["C"],        "infra"),
    "dns_failure":                  (0.70, ["C"],        "infra"),
    "smtp_failure":                 (0.65, ["C"],        "infra"),
    "backup_failed":                (0.63, ["C"],        "infra"),
    "high_cpu":                     (0.48, ["C"],        "infra"),
    "high_memory":                  (0.52, ["C"],        "infra"),
    "disk_full":                    (0.74, ["C"],        "infra"),
    "unusual_bandwidth_usage":      (0.65, ["C"],        "infra"),
    "firewall_disabled":            (0.88, ["C"],        "infra"),
    "unauthorized_port_open":       (0.75, ["C"],        "infra"),
    "certificate_expired":          (0.70, ["C"],        "infra"),
    "ssl_failure":                  (0.72, ["C"],        "infra"),
    "brute_force_detected":         (0.80, ["C"],        "infra"),
    "unauthorized_service_started": (0.66, ["C"],        "infra"),
    "apt_activity":                 (0.97, ["W","N"],    "apt"),
    "zero_day_exploit":             (0.99, ["W","N"],    "apt"),
    "supply_chain_attack":          (0.96, ["W","N"],    "apt"),
    "firmware_attack":              (0.95, ["W"],        "apt"),
    "uefi_rootkit":                 (0.97, ["W","N"],    "apt"),
    "cloud_account_takeover":       (0.90, ["W"],        "apt"),
    "container_escape":             (0.92, ["W"],        "apt"),
    "kubernetes_attack":            (0.90, ["W","C"],    "apt"),
    "docker_breakout":              (0.90, ["W"],        "apt"),
    "api_abuse":                    (0.80, ["W","C"],    "apt"),
    "oauth_token_theft":            (0.88, ["W"],        "apt"),
    "shadow_it_activity":           (0.70, ["C","W"],    "apt"),
    "insider_attack":               (0.88, ["W","C"],    "apt"),
    "nation_state_attack":          (0.99, ["W","N"],    "apt"),
    "other":                        (0.55, ["W","N","C"],"unknown"),
}

ALL_ATTACK_TYPES: List[str] = sorted(_ATTACK_CATALOG.keys())

_ATTACK_SEV: Dict[str, float] = {k: v[0] for k, v in _ATTACK_CATALOG.items()}

_WAZUH_ATTACKS    = [k for k, (_, srcs, _) in _ATTACK_CATALOG.items() if "W" in srcs and k != "other"]
_NOD32_ATTACKS    = [k for k, (_, srcs, _) in _ATTACK_CATALOG.items() if "N" in srcs and k != "other"]
_CENTREON_ATTACKS = [k for k, (_, srcs, _) in _ATTACK_CATALOG.items() if "C" in srcs and k != "other"]

_APT_ATTACKS      = frozenset(k for k, (_, _, cat) in _ATTACK_CATALOG.items() if cat == "apt")
_AD_ATTACKS       = frozenset(k for k, (_, _, cat) in _ATTACK_CATALOG.items() if cat == "ad_windows")
_MALWARE_CRITICAL = frozenset({
    "ransomware","rootkit","worm","backdoor","rat","trojan","dropper",
    "process_hollowing","code_injection","banker","stealer",
})
_NETWORK_CRITICAL = frozenset({
    "c2_communication","c2_server_contact","dns_tunneling",
    "beaconing_activity","data_exfiltration","botnet_activity",
})

_CENTREON_STATE_SEV: Dict[str, float] = {
    "CRITICAL": 0.85, "DOWN": 0.91, "WARNING": 0.52,
    "UNKNOWN":  0.43, "OK":   0.04, "UP":      0.04,
}

# ══════════════════════════════════════════════════════════════
# EXTRACTION NOD32
# ══════════════════════════════════════════════════════════════

_NOD32_THREATNAME_RULES: List[Tuple[str, str]] = [
    ("filecoder", "ransomware"), ("ransomware", "ransomware"),
    ("wannacry", "ransomware"),  ("cryptolocker", "ransomware"),
    ("locky", "ransomware"),     ("ryuk", "ransomware"),
    ("revil", "ransomware"),     ("darkside", "ransomware"),
    ("lockbit", "ransomware"),   ("blackcat", "ransomware"),
    ("petya", "ransomware"),     ("notpetya", "ransomware"),
    ("uefi", "uefi_rootkit"),    ("rootkit", "rootkit"),
    ("bootkit", "rootkit"),      ("worm", "worm"),
    ("conficker", "worm"),       ("njrat", "rat"),
    ("darkcomet", "rat"),        ("quasar", "rat"),
    ("remcos", "rat"),           ("nanocore", "rat"),
    ("asyncrat", "rat"),         ("/rat", "rat"),
    ("rat/", "rat"),             ("backdoor", "backdoor"),
    ("agent/", "backdoor"),      ("/agent", "backdoor"),
    ("stealer", "stealer"),      ("infostealer", "stealer"),
    ("redline", "stealer"),      ("vidar", "stealer"),
    ("raccoon", "stealer"),      ("azorult", "stealer"),
    ("banker", "banker"),        ("dridex", "banker"),
    ("emotet", "banker"),        ("trickbot", "banker"),
    ("qakbot", "banker"),        ("zloader", "banker"),
    ("ursnif", "banker"),        ("keylogger", "keylogger"),
    ("keylog", "keylogger"),     ("coinminer", "crypto_miner"),
    ("miner", "crypto_miner"),   ("xmrig", "crypto_miner"),
    ("spy", "spyware"),          ("spyware", "spyware"),
    ("dropper", "dropper"),      ("loader", "dropper"),
    ("downloader", "downloader"),("tldownload", "downloader"),
    ("adware", "adware"),        ("exploit", "exploit"),
    ("cve-", "exploit"),         ("pdf/exploit", "pdf_exploit"),
    ("pdf/", "pdf_exploit"),     ("vba/", "office_macro_attack"),
    ("macro", "office_macro_attack"), ("js/", "javascript_malware"),
    ("javascript", "javascript_malware"), ("vbs/", "vbscript_malware"),
    ("powershell", "powershell_attack"), ("ps1/", "powershell_attack"),
    ("injector", "code_injection"), ("inject", "code_injection"),
    ("hollow", "process_hollowing"), ("packed", "packed_malware"),
    ("obfusc", "packed_malware"), ("crypter", "packed_malware"),
    ("virus", "virus"),           ("phish", "phishing_site"),
    ("botnet", "botnet_activity"), ("bot/", "botnet_activity"),
    ("c2", "c2_server_contact"),  ("trojan", "trojan"),
    ("msil/", "trojan"),          ("win32/", "trojan"),
    ("win64/", "trojan"),
]

_NOD32_THREATTYPE_MAP: Dict[str, str] = {
    "ransomware": "ransomware", "filecoder": "ransomware",
    "trojan": "trojan",         "worm": "worm",
    "backdoor": "backdoor",     "rootkit": "rootkit",
    "spyware": "spyware",       "adware": "adware",
    "coinminer": "crypto_miner","miner": "crypto_miner",
    "dropper": "dropper",       "downloader": "downloader",
    "virus": "virus",           "rat": "rat",
    "keylogger": "keylogger",   "exploit": "exploit",
    "botnet": "botnet_activity","banker": "banker",
    "stealer": "stealer",       "phishing": "phishing_site",
    "macro": "office_macro_attack", "powershell": "powershell_attack",
    "injector": "code_injection","packed": "packed_malware",
    "script": "dangerous_script","hacktool": "exploit",
    "riskware": "suspicious_process", "pua": "adware",
}

_NOD32_SEV_MAP: Dict[str, float] = {
    "ransomware": 0.98, "uefi_rootkit": 0.97, "rootkit": 0.95,
    "worm": 0.93,       "rat": 0.91,          "trojan": 0.90,
    "c2_server_contact": 0.90, "backdoor": 0.88, "process_hollowing": 0.88,
    "code_injection": 0.88,    "keylogger": 0.85, "stealer": 0.88,
    "banker": 0.90,    "exploit": 0.88,       "office_macro_attack": 0.82,
    "spyware": 0.83,   "dropper": 0.82,       "virus": 0.80,
    "crypto_miner": 0.78, "packed_malware": 0.80, "dangerous_script": 0.78,
    "phishing_site": 0.75, "pdf_exploit": 0.80, "adware": 0.38,
    "javascript_malware": 0.80, "vbscript_malware": 0.78,
    "powershell_attack": 0.85, "downloader": 0.75,
    "botnet_activity": 0.88,   "malware_execution": 0.75,
}


def _extract_nod32_attack(threat_name: str, threat_type: str) -> str:
    tn = threat_name.lower().strip()
    tt = threat_type.lower().strip()
    if not tn and not tt:
        return "malware_execution"
    for substring, attack in _NOD32_THREATNAME_RULES:
        if substring in tn:
            return attack
    for keyword, attack in _NOD32_THREATTYPE_MAP.items():
        if keyword in tt:
            return attack
    if tt in _NOD32_THREATTYPE_MAP:
        return _NOD32_THREATTYPE_MAP[tt]
    return "malware_execution"


# ══════════════════════════════════════════════════════════════
# EXTRACTION WAZUH
# ══════════════════════════════════════════════════════════════

_WAZUH_GROUP_MAP: Dict[str, str] = {
    "authentication_failures": "failed_login_attempts",
    "authentication_failed":   "failed_login_attempts",
    "multiple_auth_fail":      "brute_force",
    "brute_force":             "brute_force",
    "sshd":                    "ssh_brute_force",
    "ssh_brute":               "ssh_brute_force",
    "rdp_brute":               "rdp_brute_force",
    "invalid_login":           "failed_login_attempts",
    "sqli":                    "sql_injection",
    "sql_injection":           "sql_injection",
    "xss":                     "xss",
    "web_appsec":              "web_attack",
    "web_attack":              "web_attack",
    "lfi":                     "local_file_inclusion",
    "rfi":                     "remote_file_inclusion",
    "path_traversal":          "path_traversal",
    "rce":                     "remote_code_execution",
    "command_injection":       "command_injection",
    "web_shell":               "web_shell",
    "csrf":                    "csrf",
    "deserialization":         "deserialization_attack",
    "rootkit":                 "rootkit",
    "rootcheck":               "rootkit",
    "ransomware":              "ransomware",
    "malware":                 "malware_execution",
    "trojan":                  "trojan",
    "backdoor":                "backdoor",
    "exploit":                 "exploit_attempt",
    "ids":                     "port_scan",
    "intrusion_detection":     "port_scan",
    "syscheck":                "sensitive_file_access",
    "policy_changed":          "unauthorized_service",
    "firewall":                "firewall_disabled",
    "windows_security":        "unauthorized_access",
    "audit_account_logon":     "failed_login_attempts",
    "network_scan":            "port_scan",
    "ddos":                    "ddos_attack",
    "dos":                     "dos_attack",
    "arp_spoofing":            "arp_spoofing",
    "dns_tunneling":           "dns_tunneling",
    "c2":                      "c2_communication",
    "privilege_escalation":    "privilege_escalation",
    "local_exploit":           "privilege_escalation",
}

_WAZUH_DESC_RULES: List[Tuple[str, str]] = [
    ("mimikatz", "mimikatz_detected"),          ("sekurlsa", "mimikatz_detected"),
    ("lsass dump", "mimikatz_detected"),        ("golden ticket", "golden_ticket"),
    ("silver ticket", "silver_ticket"),         ("pass-the-hash", "pass_the_hash"),
    ("pass the hash", "pass_the_hash"),         ("ntlm relay", "pass_the_hash"),
    ("pass-the-ticket", "pass_the_ticket"),     ("kerberoast", "kerberoasting"),
    ("token impersonat", "token_impersonation"),("lateral movement", "lateral_movement"),
    ("psexec", "lateral_movement"),             ("wmiexec", "lateral_movement"),
    ("privilege escalat", "privilege_escalation"), ("uac bypass", "privilege_escalation"),
    ("supply chain", "supply_chain_attack"),    ("container escape", "container_escape"),
    ("kubernetes", "kubernetes_attack"),        ("ransomware", "ransomware"),
    ("file encrypt", "ransomware"),             ("rootkit", "rootkit"),
    ("uefi", "uefi_rootkit"),                   ("backdoor", "backdoor"),
    ("reverse shell", "backdoor"),              ("web shell", "web_shell"),
    ("webshell", "web_shell"),                  ("c2 beacon", "c2_communication"),
    ("command and control", "c2_communication"),("cobalt strike", "c2_communication"),
    ("metasploit", "c2_communication"),         ("botnet", "botnet_activity"),
    ("dns tunnel", "dns_tunneling"),            ("data exfil", "data_exfiltration"),
    ("exfiltrat", "data_exfiltration"),         ("process hollow", "process_hollowing"),
    ("dll inject", "dll_injection"),            ("process inject", "process_injection"),
    ("code inject", "code_injection"),          ("log clear", "log_tampering"),
    ("log tamper", "log_tampering"),            ("persistence", "persistence_detected"),
    ("scheduled task", "persistence_detected"), ("registry run", "registry_modification"),
    ("powershell", "powershell_attack"),        ("encoded command", "encoded_command"),
    ("sql injection", "sql_injection"),         ("sqli", "sql_injection"),
    ("cross-site scripting", "xss"),            ("xss", "xss"),
    ("lfi", "local_file_inclusion"),            ("directory traversal", "path_traversal"),
    ("path traversal", "path_traversal"),       ("../", "path_traversal"),
    ("rfi", "remote_file_inclusion"),           ("command injection", "command_injection"),
    ("remote code execution", "remote_code_execution"), ("rce", "remote_code_execution"),
    ("deserialization", "deserialization_attack"), ("port scan", "port_scan"),
    ("nmap", "port_scan"),                      ("scanning", "port_scan"),
    ("recon", "reconnaissance"),                ("arp spoof", "arp_spoofing"),
    ("ddos", "ddos_attack"),                    ("syn flood", "dos_attack"),
    ("denial of service", "dos_attack"),        ("traffic spike", "suspicious_traffic_spike"),
    ("man in the middle", "man_in_the_middle"), ("mitm", "man_in_the_middle"),
    ("phishing", "phishing_site"),              ("credential stuff", "credential_stuffing"),
    ("password spray", "password_spraying"),    ("session hijack", "session_hijacking"),
    ("account takeover", "account_takeover"),   ("brute force", "brute_force"),
    ("brute-force", "brute_force"),             ("multiple failed", "brute_force"),
    ("sensitive file", "sensitive_file_access"),("insider threat", "insider_threat"),
    ("firewall disabl", "firewall_disabled"),   ("unauthorized service", "unauthorized_service"),
    ("unauthorized port", "unauthorized_port_open"),
]


def _extract_wazuh_attack(raw: Dict[str, Any]) -> Optional[str]:
    rule     = raw.get("rule", {}) or {}
    data     = raw.get("data", {}) or {}
    groups   = rule.get("groups", []) or []
    if isinstance(groups, str):
        groups = [groups]
    desc     = str(rule.get("description", "")).lower()
    dstport  = int(data.get("dstport") or data.get("dst_port") or 0 or 0)
    att      = int(raw.get("failed_attempts") or 0)
    rule_level = int(rule.get("level", 0) or 0)
    cmd      = str(data.get("command") or
                   data.get("win", {}).get("eventdata", {}).get("commandLine", "")).lower()
    proc     = str(data.get("process", {}).get("name", "") or
                   data.get("win", {}).get("eventdata", {}).get("processName", "")).lower()
    syscheck = raw.get("syscheck", {}) or {}
    sck_path = str(syscheck.get("path", "")).lower()

    for grp in groups:
        gl = grp.lower()
        if gl in _WAZUH_GROUP_MAP:
            candidate = _WAZUH_GROUP_MAP[gl]
            if candidate == "brute_force":
                if dstport == 22 or "ssh" in desc: candidate = "ssh_brute_force"
                elif dstport == 3389 or "rdp" in desc: candidate = "rdp_brute_force"
            return candidate
        for key, mapped in _WAZUH_GROUP_MAP.items():
            if key in gl and len(key) >= 5:
                return mapped

    for keyword, attack in _WAZUH_DESC_RULES:
        if keyword in desc:
            if attack == "brute_force":
                if dstport == 22 or "ssh" in desc: return "ssh_brute_force"
                if dstport == 3389 or "rdp" in desc: return "rdp_brute_force"
            if attack == "xss":
                if "stored" in desc: return "stored_xss"
                if "reflected" in desc: return "reflected_xss"
            return attack

    if proc:
        if "mimikatz" in proc: return "mimikatz_detected"
        if "powershell" in proc or "pwsh" in proc:
            mal_ps = ["downloadstring","iex","invoke-expression","bypass","encodedcommand","frombase64"]
            if any(kw in cmd for kw in mal_ps): return "powershell_attack"
        if "nmap" in proc or "masscan" in proc: return "port_scan"
        if "metasploit" in proc or "msf" in proc: return "exploit_attempt"

    if sck_path:
        sensitive = ["\\system32","\\windows\\","\\boot\\","/etc/passwd","/etc/shadow","/bin/","/sbin/"]
        if any(p in sck_path for p in sensitive) and rule_level >= 7:
            return "sensitive_file_access"

    if att >= 5 and rule_level >= 5:
        if dstport == 22: return "ssh_brute_force"
        if dstport == 3389: return "rdp_brute_force"
        return "failed_login_attempts"
    if rule_level >= 13: return "unauthorized_access"
    if rule_level >= 10: return "suspicious_process"

    return None


# ══════════════════════════════════════════════════════════════
# EXTRACTION CENTREON
# ══════════════════════════════════════════════════════════════

def _extract_centreon_attack(raw: Dict[str, Any]) -> str:
    state      = str(raw.get("state") or raw.get("centreon_state") or "").upper()
    service    = str(raw.get("service_description") or raw.get("service") or "").lower()
    plugin_out = str(raw.get("plugin_output") or raw.get("output") or "").lower()
    check_cmd  = str(raw.get("check_command") or raw.get("check_command_line") or "").lower()
    atk_hint   = str(raw.get("attack_type") or "").lower()

    if atk_hint and atk_hint not in ("", "unknown", "other", "n/a"):
        if atk_hint in _ATTACK_CATALOG:
            return atk_hint

    if state == "DOWN":
        return "host_down"

    if state in ("CRITICAL", "WARNING"):
        svc_checks = [
            (["mysql","postgres","oracle","mariadb","mssql","mongodb","redis","database","db ","influx"],
             "database_unreachable"),
            (["cpu","load","processor"],         "high_cpu"),
            (["mem","memory","ram","swap"],       "high_memory"),
            (["disk","partition","storage","filesystem","volume","mount"], "disk_full"),
            (["http","web","apache","nginx","iis","tomcat","haproxy"],     "web_service_down"),
            (["smtp","mail","postfix","exchange"],                          "smtp_failure"),
            (["dns","bind","named","resolv","unbound"],                     "dns_failure"),
            (["ssl","cert","tls","x509","pki"],
             "certificate_expired" if any(k in plugin_out for k in ["expir","expired"]) else "ssl_failure"),
            (["backup","bacula","veeam","rsync"],  "backup_failed"),
            (["bandwidth","traffic","throughput","interface","eth","bond"],
             "network_flood" if any(k in plugin_out for k in ["flood","spike","high","saturated"])
             else "unusual_bandwidth_usage"),
            (["connection","session","socket"],    "high_connection_rate"),
            (["network","ping","icmp","route"],    "network_timeout"),
            (["firewall","fw","iptables"],
             "firewall_disabled" if any(k in plugin_out for k in ["disabl","stopp","down","inactive"])
             else "service_down"),
        ]
        for keywords, attack in svc_checks:
            if any(k in service or k in check_cmd for k in keywords):
                return attack

        if any(k in plugin_out for k in ["brute","failed login","auth fail"]):
            return "brute_force_detected"
        if any(k in plugin_out for k in ["scan","nmap","probe"]):
            return "suspicious_network_scan"
        if any(k in plugin_out for k in ["ddos","flood","amplification"]):
            return "ddos_suspected"

        return "service_down"

    if any(k in plugin_out or k in service for k in ["brute","failed login","auth fail"]):
        return "brute_force_detected"
    if any(k in plugin_out or k in service for k in ["scan","nmap","probe"]):
        return "suspicious_network_scan"
    if "unauthorized" in plugin_out and "port" in service:
        return "unauthorized_port_open"

    return "service_down"


# ══════════════════════════════════════════════════════════════
# QUICK IDENTIFY
# ══════════════════════════════════════════════════════════════

def quick_identify_attack(raw: Dict[str, Any], src: str) -> Optional[str]:
    atk = str(raw.get("attack_type", "")).lower().strip()
    if atk and atk not in ("", "unknown", "n/a", "none", "other"):
        if atk in _ATTACK_CATALOG:
            return atk

    if src == "NOD32":
        tn = str(raw.get("ThreatName") or raw.get("threat_name") or "")
        tt = str(raw.get("ThreatType") or raw.get("threat_type") or "")
        result = _extract_nod32_attack(tn, tt)
        return result  # toujours quelque chose pour NOD32

    if src == "CENTREON":
        return _extract_centreon_attack(raw)

    if src == "WAZUH":
        result = _extract_wazuh_attack(raw)
        return result  # peut être None → ML

    return None


# ══════════════════════════════════════════════════════════════
# PARSING DÉTAILLÉ PAR SOURCE — Extraction complète de features
# ══════════════════════════════════════════════════════════════

def _ts_to_hour(ts: Any) -> int:
    if not ts:
        return datetime.now().hour
    s = str(ts).strip()
    try:
        f = float(s)
        if f > 1e9:
            return datetime.fromtimestamp(f, tz=timezone.utc).hour
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).hour
    except Exception:
        pass
    for fmt in ("%b %d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d/%b/%Y:%H:%M:%S %z"):
        try:
            return datetime.strptime(s[:25], fmt).hour
        except Exception:
            pass
    return datetime.now().hour


def _parse_ip_rep(alert: Dict[str, Any], src: str) -> float:
    if v := alert.get("ip_reputation"):
        try:
            return float(v)
        except Exception:
            pass
    if src == "CENTREON":
        return 0.80
    for key in ("srcip","src_ip","source_ip","agent_ip"):
        ip = str(alert.get(key) or "")
        if ip.startswith(("10.","192.168.","172.16.","172.17.","172.18.","172.19.","172.2","172.3")):
            return 0.80
        if ip and ip != "-":
            break
    raw_text = " ".join([
        str(alert.get("plugin_output") or ""),
        str(alert.get("full_log") or ""),
        str(alert.get("rule", {}).get("description") or ""),
    ]).lower()
    if any(k in raw_text for k in ("malicious","blacklist","blocklist","botnet","attacker","scanner")):
        return 0.75
    if any(k in raw_text for k in ("failed password","invalid user","authentication failure","access denied")):
        return 0.60
    return 0.50


def _parse_wazuh(raw: Dict[str, Any]) -> Dict[str, Any]:
    rule     = raw.get("rule",    {}) or {}
    agent    = raw.get("agent",   {}) or {}
    data     = raw.get("data",    {}) or {}
    syscheck = raw.get("syscheck",{}) or {}
    decoder  = raw.get("decoder", {}) or {}

    rule_level = int(rule.get("level", 0) or 0)
    rule_id    = str(rule.get("id", "") or "")
    rule_desc  = str(rule.get("description", "") or "").lower()
    rule_groups= rule.get("groups", []) or []
    if isinstance(rule_groups, str):
        rule_groups = [rule_groups]

    agent_name = str(agent.get("name", "") or "")
    agent_ip   = str(agent.get("ip",   "") or "")
    agent_id   = str(agent.get("id",   "") or "")

    srcip  = (data.get("srcip") or data.get("src_ip") or
              data.get("win", {}).get("eventdata", {}).get("ipAddress") or
              raw.get("srcip") or raw.get("source_ip") or "-")
    dstip  = str(data.get("dstip") or data.get("dst_ip") or "")
    srcport= int(data.get("srcport") or data.get("src_port") or 0 or 0)
    dstport= int(data.get("dstport") or data.get("dst_port") or 0 or 0)
    protocol = str(data.get("protocol") or "").lower()

    srcuser = str(
        data.get("srcuser") or data.get("dstuser") or
        data.get("win", {}).get("eventdata", {}).get("subjectUserName") or
        data.get("win", {}).get("eventdata", {}).get("targetUserName") or ""
    ).lower()

    proc      = data.get("process", {}) or {}
    pid       = str(proc.get("pid") or data.get("pid") or "")
    proc_name = str(proc.get("name") or data.get("process_name") or
                    data.get("win", {}).get("eventdata", {}).get("processName") or "").lower()
    cmd_line  = str(data.get("command") or
                    data.get("win", {}).get("eventdata", {}).get("commandLine") or "").lower()

    syscheck_path  = str(syscheck.get("path") or "").lower()
    syscheck_event = str(syscheck.get("event") or "").lower()

    failed = int(raw.get("failed_attempts") or data.get("failed_attempts") or 0)
    if failed == 0:
        full = str(raw.get("full_log") or "")
        m = re.search(r"(?:failed|attempt)[^\d]*(\d+)", full, re.I)
        if m:
            failed = min(int(m.group(1)), 200)

    sev = float(raw.get("severity_score") or 0)
    if sev == 0:
        sev = min(rule_level / 15.0 * 1.1, 0.99)
        crit_kws = ["mimikatz","golden ticket","pass-the-hash","ransomware","rootkit",
                    "command injection","remote code","privilege escal","c2","kerberoast"]
        if any(kw in rule_desc for kw in crit_kws):
            sev = min(sev + 0.30, 0.99)
        if rule_level >= 13:
            sev = max(sev, 0.85)

    combined = (str(raw.get("full_log") or "") + " " + rule_desc + " " +
                " ".join(rule_groups) + " " + cmd_line).lower()
    kw_list  = ["attack","malicious","exploit","intrusion","backdoor","rootkit","lateral",
                "exfil","c2","payload","injection","overflow","shellcode","mimikatz",
                "ransomware","brute","unauthorized","suspicious","anomal","beacon","tunnel"]
    kw_hits  = sum(1 for kw in kw_list if kw in combined)

    risky_ports = {21,22,23,25,53,80,110,143,443,445,139,135,
                   1433,1521,3306,3389,4444,5432,5900,6379,8080,8443,9200,27017}
    is_risky_port  = int(dstport in risky_ports or srcport in risky_ports)
    is_encoded_cmd = int(bool(re.search(r"-[eE](?:nc(?:oded)?)?[cC]ommand|base64", cmd_line)))
    is_powershell  = int("powershell" in proc_name or "pwsh" in proc_name or "powershell" in cmd_line)
    is_syscheck    = int(bool(syscheck_path))
    is_system_path = int(any(p in syscheck_path or p in proc_name
                             for p in ["\\system32","\\windows","\\boot","/etc/","/bin/"]))
    decoder_name   = str(decoder.get("name") or "").lower()
    is_web_dec     = int(any(w in decoder_name for w in ["web","http","nginx","apache","iis"]))
    is_auth_dec    = int(any(w in decoder_name for w in ["ssh","sshd","pam","win_auth","samba","ftp","rdp"]))

    ts_raw = raw.get("@timestamp") or raw.get("timestamp") or raw.get("detected_at") or ""
    hour   = _ts_to_hour(ts_raw)

    return {
        "source_ip":          str(srcip),
        "dst_ip":             dstip,
        "src_port":           srcport,
        "dst_port":           dstport,
        "protocol":           protocol,
        "srcuser":            srcuser,
        "agent_name":         agent_name,
        "agent_ip":           agent_ip,
        "agent_id":           agent_id,
        "wazuh_rule_id":      rule_id,
        "wazuh_level":        rule_level,
        "wazuh_rule_level":   rule_level,
        "wazuh_rule_desc":    str(rule.get("description") or ""),
        "wazuh_groups":       rule_groups,
        "pid":                pid,
        "process_name":       proc_name,
        "cmd_line":           cmd_line,
        "syscheck_path":      syscheck_path,
        "syscheck_event":     syscheck_event,
        "severity_score":     round(sev, 4),
        "ip_reputation":      _parse_ip_rep(raw, "WAZUH"),
        "failed_attempts":    failed,
        "previous_incidents": int(raw.get("previous_incidents") or 0),
        "is_known_bad_ip":    int(bool(raw.get("is_known_bad_ip"))),
        "is_repeat_offender": int(bool(raw.get("is_repeat_offender"))),
        "is_critical_family": 0,
        "is_risky_port":      is_risky_port,
        "is_encoded_cmd":     is_encoded_cmd,
        "is_powershell":      is_powershell,
        "is_syscheck":        is_syscheck,
        "is_system_path":     is_system_path,
        "is_web_decoder":     is_web_dec,
        "is_auth_decoder":    is_auth_dec,
        "keyword_hits":       kw_hits,
        "log_length":         min(len(str(raw.get("full_log") or "")), 5000),
        "hour":               hour,
        "is_night":           int(hour < 6 or hour >= 22),
        "malware_process":    "",
        "full_log":           str(raw.get("full_log") or ""),
        "ThreatName":         "",
        "ThreatType":         "",
        "Action":             "",
        "CleanStatus":        "",
        "infected_file":      "",
        "object_path":        "",
        "FilePath":           "",
        "computer_name":      agent_name,
        "username":           srcuser,
        "is_sys_path":        is_system_path,
        "is_risky_ext":       0,
        "cleaned":            0,
        "fail_clean":         0,
        "quarantined":        0,
        "inferred_attack":    "",
        "service_description": "",
        "centreon_state":     "",
        "centreon_host":      "",
        "plugin_output":      "",
        "check_command":      "",
        "performance_data":   "",
        "state_type":         "",
        "is_hard_state":      0,
        "is_host_down":       0,
        "perf_value":         0.0,
        "is_sec_check":       0,
        "has_error_kw":       0,
    }


def _parse_nod32(raw: Dict[str, Any]) -> Dict[str, Any]:
    threat_name  = str(raw.get("ThreatName")   or raw.get("threat_name")   or "")
    threat_type  = str(raw.get("ThreatType")   or raw.get("threat_type")   or "")
    action       = str(raw.get("Action")       or raw.get("threat_action") or "")
    clean_status = str(raw.get("CleanStatus")  or raw.get("clean_status")  or "")
    event_type   = str(raw.get("EventType")    or raw.get("event_type")    or "")

    file_path = str(
        raw.get("ObjectName") or raw.get("FilePath") or
        raw.get("object_path") or raw.get("infected_file") or
        raw.get("ScanTarget") or ""
    )
    computer  = str(raw.get("ComputerName") or raw.get("computer_name") or "")
    username  = str(raw.get("UserName")     or raw.get("username")      or "")
    proc_name = str(raw.get("ProcessName")  or raw.get("process_name")  or "").lower()
    remote_ip   = str(raw.get("RemoteAddress") or raw.get("remote_ip") or "-")
    remote_port = int(raw.get("RemotePort")    or raw.get("remote_port") or 0)
    local_ip    = str(raw.get("LocalAddress")  or raw.get("local_ip")  or "-")

    inferred_atk = _extract_nod32_attack(threat_name, threat_type)
    sev = float(raw.get("severity_score") or _NOD32_SEV_MAP.get(inferred_atk, 0.75))

    fp_lower = file_path.lower()
    sensitive = ["\\system32","\\windows\\","\\boot\\","\\drivers\\",
                 "/etc/","/bin/","/sbin/","/usr/lib/"]
    is_sys_path = int(any(p in fp_lower for p in sensitive))
    act_lower   = action.lower()
    cleaned     = int(any(w in act_lower for w in ["cleaned","deleted","removed","quarantined","blocked"]))
    fail_clean  = int(any(w in act_lower for w in ["failed","unable","not cleaned","could not"]))
    quarantined = int("quarantin" in act_lower)
    risky_ext   = [".exe",".dll",".bat",".ps1",".vbs",".js",".hta",
                   ".scr",".pif",".com",".cpl",".jar",".msi",".lnk"]
    is_risky_ext = int(any(file_path.lower().endswith(e) for e in risky_ext))
    malware_family = threat_name.split(".")[0].split("/")[-1] if threat_name else ""

    ts_raw = (raw.get("detected_at") or raw.get("timestamp") or
              raw.get("@timestamp") or raw.get("OccurrenceTime") or "")
    hour = _ts_to_hour(ts_raw)

    return {
        "source_ip":          remote_ip,
        "computer_name":      computer,
        "username":           username,
        "process_name":       proc_name,
        "remote_port":        remote_port,
        "ThreatName":         threat_name,
        "ThreatType":         threat_type,
        "Action":             action,
        "CleanStatus":        clean_status,
        "infected_file":      file_path,
        "object_path":        file_path,
        "FilePath":           file_path,
        "malware_process":    malware_family,
        "malware_family":     malware_family,
        "event_type":         event_type,
        "inferred_attack":    inferred_atk,
        "severity_score":     round(sev, 4),
        "ip_reputation":      0.50,
        "failed_attempts":    1,
        "previous_incidents": int(raw.get("previous_incidents") or 0),
        "is_known_bad_ip":    0,
        "is_repeat_offender": 0,
        "is_critical_family": 1,
        "is_sys_path":        is_sys_path,
        "is_system_path":     is_sys_path,
        "is_risky_ext":       is_risky_ext,
        "cleaned":            cleaned,
        "fail_clean":         fail_clean,
        "quarantined":        quarantined,
        "is_risky_port":      int(remote_port in {4444,1337,8080,3389,445}),
        "is_powershell":      int("powershell" in proc_name or "pwsh" in proc_name),
        "is_encoded_cmd":     0,
        "is_web_decoder":     0,
        "is_auth_decoder":    0,
        "is_syscheck":        0,
        "keyword_hits":       sum(1 for kw in ["malicious","exploit","inject","encrypt"]
                                  if kw in threat_name.lower()),
        "log_length":         len(file_path),
        "hour":               hour,
        "is_night":           int(hour < 6 or hour >= 22),
        "wazuh_level":        0,
        "wazuh_rule_id":      "",
        "wazuh_rule_level":   0,
        "wazuh_rule_desc":    "",
        "wazuh_groups":       [],
        "agent_name":         computer,
        "agent_ip":           local_ip,
        "pid":                "",
        "dst_ip":             "",
        "src_port":           0,
        "dst_port":           remote_port,
        "protocol":           "",
        "srcuser":            username,
        "full_log":           "",
        "cmd_line":           "",
        "syscheck_path":      "",
        "syscheck_event":     "",
        "service_description": "",
        "centreon_state":     "",
        "centreon_host":      "",
        "plugin_output":      "",
        "check_command":      "",
        "performance_data":   "",
        "state_type":         "",
        "is_hard_state":      0,
        "is_host_down":       0,
        "perf_value":         0.0,
        "is_sec_check":       0,
        "has_error_kw":       0,
    }


def _parse_centreon(raw: Dict[str, Any]) -> Dict[str, Any]:
    host       = str(raw.get("host_name") or raw.get("hostname") or raw.get("centreon_host") or "")
    service    = str(raw.get("service_description") or raw.get("service") or "")
    state      = str(raw.get("state") or raw.get("centreon_state") or "").upper()
    state_type = str(raw.get("state_type") or "SOFT").upper()
    plugin_out = str(raw.get("plugin_output") or raw.get("output") or raw.get("full_log") or "")
    long_out   = str(raw.get("long_output") or "")
    check_cmd  = str(raw.get("check_command") or raw.get("check_command_line") or "").lower()
    perf_data  = str(raw.get("performance_data") or raw.get("perfdata") or "")
    last_check = str(raw.get("last_check") or raw.get("check_time") or "")
    attempt    = int(raw.get("attempt") or raw.get("current_attempt") or 0)
    max_attempt= int(raw.get("max_attempts") or raw.get("max_check_attempts") or 3)
    latency    = float(raw.get("latency") or 0)
    exec_time  = float(raw.get("execution_time") or 0)

    inferred_atk = _extract_centreon_attack(raw)
    sev = float(raw.get("severity_score") or _CENTREON_STATE_SEV.get(state, 0.50))
    if state_type == "HARD" and state in ("CRITICAL","DOWN"):
        sev = min(sev + 0.05, 0.99)

    plug_lower = plugin_out.lower()
    error_kws  = ["error","fail","down","refused","timeout","unreachable","critical","connection refused"]
    has_error  = int(any(kw in plug_lower for kw in error_kws))

    perf_value = 0.0
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", plugin_out)
    if m:
        perf_value = min(float(m.group(1)) / 100.0, 1.0)
    if not perf_value and perf_data:
        m2 = re.search(r"=(\d+(?:\.\d+)?)", perf_data)
        if m2:
            perf_value = min(float(m2.group(1)) / 100.0, 1.0)

    sec_kws    = ["login","auth","ssh","ssl","tls","vpn","fw","firewall","access","security"]
    is_sec_chk = int(any(kw in check_cmd for kw in sec_kws))

    ts_raw = last_check or raw.get("timestamp") or raw.get("@timestamp") or ""
    hour   = _ts_to_hour(ts_raw)

    return {
        "source_ip":           raw.get("source_ip") or host or "-",
        "centreon_host":       host,
        "service_description": service,
        "centreon_state":      state,
        "state_type":          state_type,
        "plugin_output":       plugin_out,
        "long_output":         long_out,
        "check_command":       check_cmd,
        "performance_data":    perf_data,
        "attempt":             attempt,
        "max_attempts":        max_attempt,
        "latency":             latency,
        "exec_time":           exec_time,
        "inferred_attack":     inferred_atk,
        "severity_score":      round(sev, 4),
        "ip_reputation":       0.80,
        "failed_attempts":     attempt,
        "previous_incidents":  int(raw.get("previous_incidents") or 0),
        "is_known_bad_ip":     0,
        "is_repeat_offender":  0,
        "is_critical_family":  0,
        "is_risky_port":       0,
        "is_encoded_cmd":      0,
        "is_powershell":       0,
        "is_syscheck":         0,
        "is_system_path":      0,
        "is_sys_path":         0,
        "is_web_decoder":      0,
        "is_auth_decoder":     0,
        "has_error_kw":        has_error,
        "perf_value":          perf_value,
        "is_sec_check":        is_sec_chk,
        "is_hard_state":       int(state_type == "HARD"),
        "is_host_down":        int(state == "DOWN"),
        "keyword_hits":        has_error * 2 + is_sec_chk,
        "log_length":          len(plugin_out),
        "hour":                hour,
        "is_night":            int(hour < 6 or hour >= 22),
        "wazuh_level":         0,
        "wazuh_rule_id":       "",
        "wazuh_rule_level":    0,
        "wazuh_rule_desc":     "",
        "wazuh_groups":        [],
        "agent_name":          host,
        "agent_ip":            raw.get("source_ip") or "-",
        "process_name":        "",
        "pid":                 "",
        "is_risky_ext":        0,
        "cleaned":             0,
        "fail_clean":          0,
        "quarantined":         0,
        "malware_process":     "",
        "infected_file":       "",
        "ThreatName":          "",
        "ThreatType":          "",
        "Action":              "",
        "CleanStatus":         "",
        "object_path":         "",
        "FilePath":            "",
        "computer_name":       host,
        "username":            "",
        "dst_ip":              "",
        "src_port":            0,
        "dst_port":            0,
        "protocol":            "",
        "srcuser":             "",
        "full_log":            plugin_out,
        "cmd_line":            "",
        "syscheck_path":       "",
        "syscheck_event":      "",
    }


_PARSERS = {"WAZUH": _parse_wazuh, "NOD32": _parse_nod32, "CENTREON": _parse_centreon}


def parse_log(raw: Dict[str, Any]) -> Dict[str, Any]:
    src    = str(raw.get("source", "WAZUH")).upper().strip()
    parser = _PARSERS.get(src, _parse_wazuh)
    parsed = parser(raw)
    parsed["source"]      = src
    parsed["attack_type"] = str(raw.get("attack_type", "unknown")).lower().strip()
    parsed["raw_attack"]  = parsed["attack_type"]
    if parsed["attack_type"] in ("", "unknown", "n/a"):
        parsed["attack_type"] = parsed.get("inferred_attack", "other") or "other"
    parsed["timestamp"] = (
        raw.get("@timestamp") or raw.get("timestamp") or
        raw.get("detected_at") or datetime.now(timezone.utc).isoformat()
    )
    return parsed


# ══════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════

def extract_features(parsed: Dict[str, Any]) -> Dict[str, float]:
    src = str(parsed.get("source", "WAZUH")).upper()
    atk = str(parsed.get("attack_type", "other")).lower()

    sev  = float(parsed.get("severity_score",  0.50))
    ip_r = float(parsed.get("ip_reputation",   0.50))
    att  = min(float(parsed.get("failed_attempts", 0)), 200) / 200.0
    prev = min(float(parsed.get("previous_incidents", 0)), 20) / 20.0

    wlvl    = min(float(parsed.get("wazuh_level", 0)), 15) / 15.0
    log_len = min(float(parsed.get("log_length",  0)), 5000) / 5000.0
    kw_hits = min(float(parsed.get("keyword_hits",0)), 50) / 50.0
    dstport = int(parsed.get("dst_port", 0))
    srcport = int(parsed.get("src_port", 0))

    is_enc_cmd  = float(bool(parsed.get("is_encoded_cmd")))
    is_ps       = float(bool(parsed.get("is_powershell")))
    is_sysck    = float(bool(parsed.get("is_syscheck")))
    is_sys_path = float(bool(parsed.get("is_system_path") or parsed.get("is_sys_path")))
    is_web_dec  = float(bool(parsed.get("is_web_decoder")))
    is_auth_dec = float(bool(parsed.get("is_auth_decoder")))
    is_risky_p  = float(bool(parsed.get("is_risky_port")))
    is_risky_ext= float(bool(parsed.get("is_risky_ext")))
    cleaned     = float(bool(parsed.get("cleaned")))
    fail_clean  = float(bool(parsed.get("fail_clean")))
    quarantined = float(bool(parsed.get("quarantined")))
    is_hard     = float(bool(parsed.get("is_hard_state")))
    is_hostdown = float(bool(parsed.get("is_host_down")))
    perf_v      = float(parsed.get("perf_value", 0.0))
    is_sec_chk  = float(bool(parsed.get("is_sec_check")))
    has_err_kw  = float(bool(parsed.get("has_error_kw")))
    is_bad      = float(bool(parsed.get("is_known_bad_ip")))
    is_rep      = float(bool(parsed.get("is_repeat_offender")))
    is_crit     = float(bool(parsed.get("is_critical_family")) or src == "NOD32")
    is_night    = float(bool(parsed.get("is_night")))

    is_w = float(src == "WAZUH")
    is_n = float(src == "NOD32")
    is_c = float(src == "CENTREON")

    cat_info = _ATTACK_CATALOG.get(atk)
    cat      = cat_info[2] if cat_info else "unknown"

    is_cat_auth    = float(cat == "auth")
    is_cat_web     = float(cat == "web")
    is_cat_malware = float(cat == "malware")
    is_cat_ad      = float(cat == "ad_windows")
    is_cat_net     = float(cat == "network")
    is_cat_data    = float(cat == "data_theft")
    is_cat_sys     = float(cat == "system")
    is_cat_infra   = float(cat == "infra")
    is_cat_apt     = float(cat == "apt")
    is_cat_beh     = float(cat == "behavioral")
    is_cat_unk     = float(cat in ("unknown",""))

    tax_sev  = float(_ATTACK_SEV.get(atk, 0.50))
    is_apt   = float(atk in _APT_ATTACKS)
    is_ad    = float(atk in _AD_ATTACKS)
    is_mw_cr = float(atk in _MALWARE_CRITICAL)
    is_net_cr= float(atk in _NETWORK_CRITICAL)
    is_other = float(atk == "other")

    def _port_risk(p: int) -> float:
        high = {22:0.7,23:0.8,3389:0.9,445:0.9,139:0.8,135:0.7,4444:0.95,
                1337:0.9,5900:0.8,6379:0.7,9200:0.7,27017:0.8,
                1433:0.75,3306:0.65,5432:0.65,8080:0.5,443:0.3,80:0.2}
        return high.get(p, 0.1 if p > 0 else 0.0)

    dst_risk = _port_risk(dstport)
    src_risk = _port_risk(srcport)

    sev_x_ip   = sev * ip_r
    sev_x_att  = sev * att
    att_x_ip   = att * ip_r
    sev_x_bad  = sev * is_bad
    sev_x_rep  = sev * is_rep
    sev_x_mwcr = sev * is_mw_cr
    sev_x_apt  = sev * is_apt
    sev_x_ad   = sev * is_ad
    ip_x_bad   = ip_r * is_bad
    att_x_rep  = att * is_rep
    ps_x_enc   = is_ps * is_enc_cmd
    sys_x_fail = is_sys_path * fail_clean
    wlvl_x_kw  = wlvl * kw_hits

    threat_score = (sev*0.22 + ip_r*0.12 + is_apt*0.18 + is_ad*0.15 +
                    is_mw_cr*0.12 + is_net_cr*0.08 + wlvl*0.08 + kw_hits*0.05)
    mal_score    = (is_mw_cr*0.35 + is_sys_path*0.20 + fail_clean*0.25 +
                    is_risky_ext*0.10 + is_ps*0.05 + is_enc_cmd*0.05)
    net_score    = (att*0.30 + is_net_cr*0.30 + dst_risk*0.20 + ip_r*0.10 + is_risky_p*0.10)
    auth_score   = (att*0.40 + is_auth_dec*0.25 + is_bad*0.20 + is_rep*0.15)
    infra_score  = (is_hostdown*0.40 + is_hard*0.20 + perf_v*0.25 + is_sec_chk*0.15)

    return {
        "severity_score":    sev,
        "ip_reputation":     ip_r,
        "failed_attempts":   att,
        "previous_incidents":prev,
        "tax_severity":      tax_sev,
        "wazuh_level":       wlvl,
        "log_length":        log_len,
        "keyword_hits":      kw_hits,
        "dst_port_risk":     dst_risk,
        "src_port_risk":     src_risk,
        "is_encoded_cmd":    is_enc_cmd,
        "is_powershell":     is_ps,
        "is_syscheck":       is_sysck,
        "is_system_path":    is_sys_path,
        "is_web_decoder":    is_web_dec,
        "is_auth_decoder":   is_auth_dec,
        "is_risky_port":     is_risky_p,
        "is_risky_ext":      is_risky_ext,
        "cleaned":           cleaned,
        "fail_clean":        fail_clean,
        "quarantined":       quarantined,
        "is_hard_state":     is_hard,
        "is_host_down":      is_hostdown,
        "perf_value":        perf_v,
        "is_sec_check":      is_sec_chk,
        "has_error_kw":      has_err_kw,
        "is_known_bad_ip":   is_bad,
        "is_repeat_offender":is_rep,
        "is_critical_family":is_crit,
        "is_night":          is_night,
        "is_wazuh":          is_w,
        "is_nod32":          is_n,
        "is_centreon":       is_c,
        "is_cat_auth":       is_cat_auth,
        "is_cat_web":        is_cat_web,
        "is_cat_malware":    is_cat_malware,
        "is_cat_ad":         is_cat_ad,
        "is_cat_network":    is_cat_net,
        "is_cat_data":       is_cat_data,
        "is_cat_system":     is_cat_sys,
        "is_cat_infra":      is_cat_infra,
        "is_cat_apt":        is_cat_apt,
        "is_cat_behavioral": is_cat_beh,
        "is_cat_unknown":    is_cat_unk,
        "is_apt":            is_apt,
        "is_ad_attack":      is_ad,
        "is_malware_crit":   is_mw_cr,
        "is_network_crit":   is_net_cr,
        "is_other":          is_other,
        "sev_x_ip":          sev_x_ip,
        "sev_x_att":         sev_x_att,
        "att_x_ip":          att_x_ip,
        "sev_x_bad":         sev_x_bad,
        "sev_x_rep":         sev_x_rep,
        "sev_x_mwcrit":      sev_x_mwcr,
        "sev_x_apt":         sev_x_apt,
        "sev_x_ad":          sev_x_ad,
        "ip_x_bad":          ip_x_bad,
        "att_x_rep":         att_x_rep,
        "ps_x_enc":          ps_x_enc,
        "sys_x_failclean":   sys_x_fail,
        "wlvl_x_kwhits":     wlvl_x_kw,
        "threat_score":      threat_score,
        "malware_score":     mal_score,
        "network_score":     net_score,
        "auth_score":        auth_score,
        "infra_score":       infra_score,
    }


FEATURE_NAMES: List[str] = list(extract_features({
    "source": "WAZUH", "attack_type": "brute_force",
    "severity_score": 0.5, "ip_reputation": 0.5,
}).keys())
N_FEATURES = len(FEATURE_NAMES)


# ══════════════════════════════════════════════════════════════
# MITRE + TI SCORING
# ══════════════════════════════════════════════════════════════

def compute_ti_scores(attack_type: str, confidence: float, feats: Dict[str, float], src: str, parsed: Dict[str, Any]) -> Dict[str, Any]:
    mitre_info       = _MITRE_MAP.get(attack_type, {"techniques": [], "tactics": []})
    mitre_techniques = mitre_info["techniques"]
    mitre_tactics    = [_TACTIC_LABELS.get(t, t) for t in mitre_info["tactics"]]

    high_impact = {"TA0010","TA0040","TA0006","TA0008","TA0001","TA0011"}
    tactic_ids  = mitre_info["tactics"]
    n_high      = sum(1 for t in tactic_ids if t in high_impact)
    tactic_score= round(min((n_high / max(len(tactic_ids), 1)) * 0.6 +
                            feats.get("severity_score", 0.5) * 0.4, 0.99), 4)

    ioc_matches: List[str] = []
    ip = str(parsed.get("source_ip") or "-")
    if feats.get("is_known_bad_ip"):
        ioc_matches.append(f"bad_ip:{ip}")
    if feats.get("is_repeat_offender"):
        ioc_matches.append(f"repeat:{ip}")
    if attack_type in _NETWORK_CRITICAL:
        ioc_matches.append(f"c2_indicator:{attack_type}")
    if attack_type in _MALWARE_CRITICAL and src == "NOD32":
        tn = str(parsed.get("ThreatName") or "")
        if tn:
            ioc_matches.append(f"malware_hash:{tn[:40]}")
    ioc_score = round(min(feats.get("is_known_bad_ip", 0) * 0.40 +
                          feats.get("is_repeat_offender", 0) * 0.25 +
                          feats.get("ip_reputation", 0.5) * 0.20 +
                          (len(ioc_matches) / 5.0) * 0.15, 0.99), 4)

    _CVE_MAP = {
        "zero_day_exploit":      ["CVE-UNKNOWN"],
        "remote_code_execution": ["CVE-2021-44228","CVE-2021-34527"],
        "sql_injection":         ["CVE-2023-23397"],
        "web_shell":             ["CVE-2021-26855"],
        "ransomware":            ["CVE-2021-34527","CVE-2020-1472"],
        "mimikatz_detected":     ["CVE-2014-6324"],
        "privilege_escalation":  ["CVE-2022-26923","CVE-2021-34527"],
        "exploit":               ["CVE-2023-UNKNOWN"],
        "uefi_rootkit":          ["CVE-2022-21894"],
        "container_escape":      ["CVE-2022-0492"],
    }
    cve_references = _CVE_MAP.get(attack_type, [])
    cve_score = round(
        0.85 if cve_references and cve_references[0] != "CVE-UNKNOWN" else
        (0.50 if cve_references else 0.10), 4)

    campaign_indicators = (
        feats.get("is_apt", 0) + feats.get("is_repeat_offender", 0) +
        feats.get("is_known_bad_ip", 0) + float(attack_type in _APT_ATTACKS) +
        float(attack_type in _AD_ATTACKS) + float(feats.get("failed_attempts", 0) > 0.3)
    )
    campaign_score = round(min(campaign_indicators / 5.0 * 0.8 +
                               feats.get("threat_score", 0.3) * 0.2, 0.99), 4)

    ti_score = round(
        ioc_score * 0.30 + tactic_score * 0.25 + campaign_score * 0.20 +
        cve_score * 0.15 + feats.get("severity_score", 0.5) * 0.10, 4)

    return {
        "ti_score":         ti_score,
        "tactic_score":     tactic_score,
        "campaign_score":   campaign_score,
        "ioc_score":        ioc_score,
        "cve_score":        cve_score,
        "fusion_alpha":     round(float(confidence), 4),
        "rule_conf":        round(min(float(confidence) * 1.05, 0.99), 4),
        "ml_conf":          round(float(confidence), 4),
        "mitre_techniques": mitre_techniques,
        "mitre_tactics":    mitre_tactics,
        "ioc_matches":      ioc_matches,
        "cve_references":   cve_references,
    }


# ══════════════════════════════════════════════════════════════
# ENSEMBLE ML
# ══════════════════════════════════════════════════════════════

def build_ensemble(with_xgb: bool = True) -> CalibratedClassifierCV:
    rf = RandomForestClassifier(
        n_estimators=50, max_depth=10, min_samples_split=3, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1,
    )
    gbm = GradientBoostingClassifier(
        n_estimators=20, learning_rate=0.02, subsample=0.85, max_depth=4, random_state=42,
    )
    estimators = [("rf", rf), ("gbm", gbm)]
    weights    = [2, 1]
    if with_xgb and _HAS_XGB:
        xgb_clf = xgb.XGBClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.80, min_child_weight=3,
            reg_alpha=0.1, reg_lambda=1.0, use_label_encoder=False,
            eval_metric="mlogloss", random_state=42, n_jobs=-1,
        )
        estimators.append(("xgb", xgb_clf))
        weights.append(1)
    vote = VotingClassifier(estimators=estimators, voting="soft", weights=weights)
    return CalibratedClassifierCV(vote, cv=2, method="isotonic")


def generate_dataset(n: int = 25_000, seed: int = 42) -> List[Dict[str, Any]]:
    rng   = np.random.default_rng(seed)
    rows  = []
    n_other = max(int(n * 0.04), 50)
    n_known = n - n_other
    src_probs = [0.55, 0.28, 0.17]

    def _noise(base, std=0.10):
        return float(np.clip(rng.normal(base, std), 0.01, 0.99))

    def _make(src, atk, state=""):
        base_sev = _ATTACK_SEV.get(atk, 0.50)
        sev  = _noise(base_sev, 0.08)
        ip_r = float(np.clip(rng.beta(1.5, 2.5), 0.01, 0.99))
        att  = min(float(rng.negative_binomial(3, 0.3)), 200)
        prev = min(float(rng.poisson(1.5)), 20)
        hour = int(rng.integers(0, 24))
        if src == "CENTREON" and state:
            sev = _CENTREON_STATE_SEV.get(state, 0.50)
        wlvl = int(np.clip(rng.normal(sev * 15, 2), 0, 15))
        is_apt_atk = atk in _APT_ATTACKS or atk in _AD_ATTACKS
        is_mw_atk  = atk in _MALWARE_CRITICAL
        is_enc  = float((atk in ("malicious_powershell","encoded_command") or
                         (is_apt_atk and rng.random() < 0.4)) and src == "WAZUH")
        is_ps   = float((atk in ("powershell_attack","malicious_powershell","encoded_command") or
                         (is_apt_atk and rng.random() < 0.3)) and src == "WAZUH")
        is_sys  = float((is_mw_atk or is_apt_atk) and rng.random() < 0.5)
        is_rie  = float(is_mw_atk and rng.random() < 0.6 and src == "NOD32")
        cleaned = float(src == "NOD32" and rng.random() < 0.65)
        fail_cl = float(src == "NOD32" and not cleaned and rng.random() < 0.35)
        is_hard = float(src == "CENTREON" and rng.random() < 0.55)
        perf_v  = float(np.clip(rng.beta(2, 3), 0, 1)) if src == "CENTREON" else 0.0
        is_sec  = float(src == "CENTREON" and rng.random() < 0.20)
        kw_hits = float(min(int(rng.poisson(2 + sev * 3)), 50))
        log_len = float(rng.integers(20, 5000))
        is_risky_p = float(atk in ("ssh_brute_force","rdp_brute_force","port_scan","c2_communication")
                           and rng.random() < 0.7)
        is_bad  = float(sev > 0.70 and rng.random() < 0.20)
        is_rep  = float(prev > 3    and rng.random() < 0.30)
        cat_info = _ATTACK_CATALOG.get(atk, (0.5, [], "unknown"))
        cat = cat_info[2]
        parsed = {
            "source": src, "attack_type": atk,
            "severity_score": sev, "ip_reputation": ip_r,
            "failed_attempts": att, "previous_incidents": prev,
            "centreon_state": state or "",
            "is_night": float(hour < 6 or hour >= 22),
            "is_known_bad_ip": is_bad, "is_repeat_offender": is_rep,
            "is_critical_family": float(src == "NOD32" or is_mw_atk),
            "wazuh_level": wlvl, "log_length": log_len, "keyword_hits": kw_hits,
            "is_encoded_cmd": is_enc, "is_powershell": is_ps,
            "is_syscheck": float(atk in ("sensitive_file_access","log_tampering") and src == "WAZUH"),
            "is_system_path": is_sys, "is_sys_path": is_sys,
            "is_web_decoder": float(cat == "web" and src == "WAZUH" and rng.random() < 0.7),
            "is_auth_decoder": float(cat == "auth" and src == "WAZUH" and rng.random() < 0.7),
            "is_risky_port": is_risky_p, "is_risky_ext": is_rie,
            "cleaned": cleaned, "fail_clean": fail_cl,
            "quarantined": float(cleaned and rng.random() < 0.5),
            "is_hard_state": is_hard, "is_host_down": float(state == "DOWN"),
            "perf_value": perf_v, "is_sec_check": is_sec,
            "has_error_kw": float(sev > 0.50 and rng.random() < 0.6),
            "dst_port": 0, "src_port": 0,
            "ThreatName": "", "inferred_attack": atk,
        }
        feats = extract_features(parsed)
        feats["attack_type"] = atk
        return feats

    for _ in range(n_known):
        src = str(rng.choice(["WAZUH","NOD32","CENTREON"], p=src_probs))
        atk_pool = (_WAZUH_ATTACKS if src == "WAZUH" else
                    _NOD32_ATTACKS if src == "NOD32" else _CENTREON_ATTACKS)
        atk   = str(rng.choice(atk_pool))
        state = str(rng.choice(["OK","WARNING","CRITICAL","DOWN","UNKNOWN"])) if src == "CENTREON" else ""
        rows.append(_make(src, atk, state))
    for _ in range(n_other):
        src = str(rng.choice(["WAZUH","NOD32","CENTREON"], p=[0.6, 0.25, 0.15]))
        rows.append(_make(src, "other", ""))
    return rows


def train_model(n_samples: int = TRAIN_SAMPLES) -> float:
    log.info(f"╔══ ENTRAÎNEMENT ({n_samples} échantillons) ══╗")
    rows = generate_dataset(n=n_samples, seed=42)
    X    = np.array([[r[f] for f in FEATURE_NAMES] for r in rows], dtype=np.float32)
    le   = LabelEncoder().fit(ALL_ATTACK_TYPES)
    y    = le.transform([r["attack_type"] if r["attack_type"] in ALL_ATTACK_TYPES else "other" for r in rows])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    sw = compute_sample_weight("balanced", y_tr)
    model = build_ensemble()
    log.info("Entraînement en cours …")
    t0 = time.time()
    model.fit(X_tr_s, y_tr, sample_weight=sw)
    log.info(f"Entraînement terminé en {time.time()-t0:.1f}s")
    y_pred = model.predict(X_te_s)
    f1     = f1_score(y_te, y_pred, average="macro")
    report = classification_report(y_te, y_pred,
                                   labels=list(range(len(le.classes_))),
                                   target_names=le.classes_, zero_division=0)
    log.info(f"\n{report}")
    log.info(f"F1 macro = {f1:.4f}")
    joblib.dump(model, MODEL_PATH, compress=3)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump({"le_attack": le, "feature_names": FEATURE_NAMES, "all_attacks": ALL_ATTACK_TYPES}, ENCODER_PATH)
    META_PATH.write_text(json.dumps({
        "trained_at":    datetime.now(timezone.utc).isoformat(),
        "samples":       n_samples,
        "n_features":    N_FEATURES,
        "n_classes":     len(le.classes_),
        "f1_macro":      round(float(f1), 4),
        "attacks":       list(le.classes_),
        "feature_names": FEATURE_NAMES,
    }, indent=2, ensure_ascii=False))
    log.info(f"✓ Modèle sauvegardé → {MODEL_PATH}")
    return float(f1)


# ══════════════════════════════════════════════════════════════
# CHARGEMENT MODÈLE
# ══════════════════════════════════════════════════════════════

_lock       = threading.Lock()
_model      = None
_scaler     = None
_le_attack  = None
_feat_names = FEATURE_NAMES


def _load_models() -> bool:
    global _model, _scaler, _le_attack, _feat_names
    missing = [str(p) for p in [MODEL_PATH, SCALER_PATH, ENCODER_PATH] if not p.exists()]
    if missing:
        log.warning(f"[ML] Modèle absent ({missing}) — règles uniquement (lancez --train)")
        return False
    with _lock:
        _model     = joblib.load(MODEL_PATH)
        _scaler    = joblib.load(SCALER_PATH)
        enc        = joblib.load(ENCODER_PATH)
        _le_attack = enc["le_attack"]
        _feat_names= enc["feature_names"]
    log.info(f"✓ Modèle ML chargé — {len(_feat_names)} features — {len(_le_attack.classes_)} classes")
    return True


# ══════════════════════════════════════════════════════════════
# CLASSIFICATION PRINCIPALE
# ══════════════════════════════════════════════════════════════

_metrics: Dict[str, int] = defaultdict(int)


def classify(raw: Dict[str, Any]) -> Dict[str, Any]:
    _metrics["total"] += 1
    parsed = parse_log(raw)
    src    = parsed["source"]

    # ── ÉTAPE 1 : Quick ID (règles) ──────────────────────────
    quick_atk = quick_identify_attack(raw, src)

    if quick_atk is not None and quick_atk != "malware_execution":
        _metrics["quick_id_hit"] += 1
        parsed["attack_type"] = quick_atk
        feats  = extract_features(parsed)
        conf   = round(_ATTACK_SEV.get(quick_atk, 0.80), 4)
        log.info(f"[CLS] {src}/{quick_atk} ({conf:.0%}) method=quick_id [ML BYPASSED]")
        ti = compute_ti_scores(quick_atk, conf, feats, src, parsed)
        return {
            "attack_type": quick_atk,
            "confidence":  conf,
            "top3":        [(quick_atk, conf)],
            "source":      src,
            "rule_attack": quick_atk,
            "ml_attack":   None,
            "method":      "quick_id",
            "is_unknown":  False,
            "ml_used":     False,
            "parsed":      parsed,
            "ti":          ti,
        }

    # ── ÉTAPE 2 : ML Ensemble ────────────────────────────────
    run_ml = MODEL_PATH.exists() and _model is not None
    ml_atk  = None
    ml_conf = 0.0
    top3    = []

    if run_ml:
        feats = extract_features(parsed)
        x     = np.array([[feats[f] for f in _feat_names]], dtype=np.float32)
        with _lock:
            x_sc  = _scaler.transform(x)
            proba = _model.predict_proba(x_sc)[0]
        top3_idx = np.argsort(proba)[::-1][:3]
        top3     = [(str(_le_attack.classes_[i]), float(proba[i])) for i in top3_idx]
        ml_atk   = top3[0][0]
        ml_conf  = top3[0][1]
        _metrics["ml_used"] += 1

    # ── ÉTAPE 3 : Fusion ─────────────────────────────────────
    if quick_atk == "malware_execution" and ml_atk and ml_conf >= NOVELTY_CONF_MIN:
        if ml_atk in _ATTACK_CATALOG and ml_atk != "other":
            final_atk = ml_atk
            method    = "ml_refined_malware"
            conf      = ml_conf
        else:
            final_atk = "malware_execution"
            method    = "quick_id_malware_exec"
            conf      = round(_ATTACK_SEV.get("malware_execution", 0.75), 4)
    elif ml_atk is None:
        final_atk = quick_atk or "other"
        method    = "rule_only"
        conf      = round(_ATTACK_SEV.get(final_atk, 0.55), 4)
    else:
        if ml_conf >= 0.85:
            final_atk, method, conf = ml_atk, "ml_wins", ml_conf
        else:
            final_atk = quick_atk or ml_atk or "other"
            method    = "rule_fallback"
            conf      = max(ml_conf, 0.60)

    is_unknown = (final_atk == "other")
    if is_unknown:
        _metrics["unknown"] += 1

    log.info(f"[CLS] {src}/{final_atk} ({conf:.0%}) method={method} ml={ml_atk}({ml_conf:.0%}) ml_used={run_ml}")

    parsed["attack_type"] = final_atk
    feats = extract_features(parsed)
    ti = compute_ti_scores(final_atk, conf, feats, src, parsed)

    return {
        "attack_type": final_atk,
        "confidence":  conf,
        "top3":        top3 or [(final_atk, conf)],
        "source":      src,
        "rule_attack": quick_atk,
        "ml_attack":   ml_atk,
        "method":      method,
        "is_unknown":  is_unknown,
        "ml_used":     run_ml,
        "parsed":      parsed,
        "ti":          ti,
    }


# ══════════════════════════════════════════════════════════════
# PAYLOAD BUILDER — construit le JSON exact pour /process_alert
# Correspond exactement aux modèles alert_models.py
# ══════════════════════════════════════════════════════════════

def build_payload(raw: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    parsed = result["parsed"]
    src    = result["source"]
    atk    = result["attack_type"]
    conf   = result["confidence"]
    ti     = result["ti"]

    # Champs communs à toutes les sources (acceptés par _BaseAlert)
    common: Dict[str, Any] = {
        "source":            src,
        "attack_type":       atk,
        "source_ip":         str(parsed.get("source_ip") or "-"),
        # TI scores
        "ti_score":          ti["ti_score"],
        "tactic_score":      ti["tactic_score"],
        "campaign_score":    ti["campaign_score"],
        "ioc_score":         ti["ioc_score"],
        "cve_score":         ti["cve_score"],
        "mitre_techniques":  ti["mitre_techniques"],
        "mitre_tactics":     ti["mitre_tactics"],
        "ioc_matches":       ti["ioc_matches"],
        "cve_references":    ti["cve_references"],
        "fusion_alpha":      ti["fusion_alpha"],
        "rule_conf":         ti["rule_conf"],
        "ml_conf":           ti["ml_conf"],
        # Méta classifieur
        "_classifier_version":    "5.0",
        "_ml_attack_type":        result.get("ml_attack") or atk,
        "_rule_attack_type":      result.get("rule_attack") or "",
        "_classification_method": result.get("method", "rule"),
        "_attack_confidence":     round(conf, 4),
        "_attack_top3":           result.get("top3", []),
        "_is_unknown_attack":     result.get("is_unknown", False),
        "_ml_used":               result.get("ml_used", False),
    }

    if src == "WAZUH":
        sev = float(parsed.get("severity_score", 0.5))
        ip_r= float(parsed.get("ip_reputation",  0.87))
        fa  = int(parsed.get("failed_attempts",   0))
        payload = {
            **common,
            # Champs requis WazuhAlertRequest
            "severity_score":         sev,
            "ip_reputation":          ip_r,
            "failed_attempts":        min(fa, 100),
            # Champs optionnels
            "previous_incidents":     int(parsed.get("previous_incidents", 0)),
            "is_night_attack":        int(bool(parsed.get("is_night"))),
            "wazuh_level":            int(parsed.get("wazuh_level", 0)),
            "wazuh_rule_level":       str(parsed.get("wazuh_rule_level", 0)),
            "log_length":             min(int(parsed.get("log_length", 0)), 500),
            "keyword_hits":           min(int(parsed.get("keyword_hits", 0)), 50),
            "is_known_bad_ip":        int(bool(parsed.get("is_known_bad_ip"))),
            "is_repeat_offender":     int(bool(parsed.get("is_repeat_offender"))),
            "is_critical_family":     0,
            "pid":                    str(parsed.get("pid") or ""),
            "process_name":           str(parsed.get("process_name") or ""),
            "malware_process":        str(parsed.get("malware_process") or ""),
            "agent_name":             str(parsed.get("agent_name") or ""),
            "agent_ip":               str(parsed.get("agent_ip") or ""),
            "wazuh_rule_id":          str(parsed.get("wazuh_rule_id") or ""),
            "wazuh_rule_description": str(parsed.get("wazuh_rule_desc") or ""),
            "is_powershell":          int(bool(parsed.get("is_powershell"))),
            "is_encoded_cmd":         int(bool(parsed.get("is_encoded_cmd"))),
            "dst_port":               int(parsed.get("dst_port", 0)),
            "src_port":               int(parsed.get("src_port", 0)),
            "protocol":               str(parsed.get("protocol") or ""),
            "srcuser":                str(parsed.get("srcuser") or ""),
        }

    elif src == "NOD32":
        sev = float(parsed.get("severity_score") or _NOD32_SEV_MAP.get(atk, 0.75))
        payload = {
            **common,
            # severity_score optionnel pour NOD32 (auto-calculé côté API)
            "severity_score":     sev,
            # Champs NOD32 spécifiques
            "ThreatName":         str(parsed.get("ThreatName") or ""),
            "ThreatType":         str(parsed.get("ThreatType") or ""),
            "Action":             str(parsed.get("Action") or ""),
            "CleanStatus":        str(parsed.get("CleanStatus") or ""),
            "ObjectName":         str(parsed.get("object_path") or parsed.get("infected_file") or ""),
            "FilePath":           str(parsed.get("FilePath") or parsed.get("infected_file") or ""),
            "object_path":        str(parsed.get("object_path") or ""),
            "infected_file":      str(parsed.get("infected_file") or ""),
            "malware_process":    str(parsed.get("malware_process") or ""),
            "threat_name":        str(parsed.get("ThreatName") or ""),
            "threat_type":        str(parsed.get("ThreatType") or ""),
            "threat_action":      str(parsed.get("Action") or ""),
            "previous_incidents": int(parsed.get("previous_incidents", 0)),
            "is_critical_family": 1,
            "computer_name":      str(parsed.get("computer_name") or ""),
            "username":           str(parsed.get("username") or ""),
            "is_system_path":     int(bool(parsed.get("is_sys_path"))),
            "cleaned":            int(bool(parsed.get("cleaned"))),
            "fail_clean":         int(bool(parsed.get("fail_clean"))),
            "quarantined":        int(bool(parsed.get("quarantined"))),
            "wazuh_level":        0,
        }

    elif src == "CENTREON":
        state = str(parsed.get("centreon_state") or "")
        sev   = float(parsed.get("severity_score") or _CENTREON_STATE_SEV.get(state, 0.50))
        payload = {
            **common,
            # severity_score optionnel pour CENTREON (auto-calculé côté API)
            "severity_score":      sev,
            # Champs CENTREON spécifiques
            "service_description": str(parsed.get("service_description") or ""),
            "centreon_state":      state,
            "centreon_host":       str(parsed.get("centreon_host") or ""),
            "plugin_output":       str(parsed.get("plugin_output") or ""),
            "previous_incidents":  int(parsed.get("previous_incidents", 0)),
            "infected_file":       "",
            "malware_process":     "",
            "is_critical_family":  0,
            "state_type":          str(parsed.get("state_type") or ""),
            "check_command":       str(parsed.get("check_command") or ""),
            "performance_data":    str(parsed.get("performance_data") or ""),
            "attempt":             int(parsed.get("attempt", 0)),
            "max_attempts":        int(parsed.get("max_attempts", 3)),
            "is_hard_state":       int(bool(parsed.get("is_hard_state"))),
            "perf_value":          float(parsed.get("perf_value", 0.0)),
            "wazuh_level":         0,
        }

    else:
        payload = {
            **common,
            "severity_score":  float(parsed.get("severity_score", 0.5)),
            "ip_reputation":   float(parsed.get("ip_reputation",  0.5)),
            "failed_attempts": int(parsed.get("failed_attempts",  0)),
        }

    return payload


# ══════════════════════════════════════════════════════════════
# DEAD LETTER QUEUE
# ══════════════════════════════════════════════════════════════

def _write_dlq(payload: Dict[str, Any], reason: str) -> None:
    try:
        with open(DLQ_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "ts": datetime.now(timezone.utc).isoformat(),
                "reason": reason,
                "payload": payload,
            }, ensure_ascii=False) + "\n")
    except Exception as e:
        log.error(f"[DLQ] Écriture échouée : {e}")


# ══════════════════════════════════════════════════════════════
# ENVOI API avec retry + circuit-breaker
# ══════════════════════════════════════════════════════════════

def forward_to_api(payload: Dict[str, Any]) -> bool:
    if _cb.is_open():
        log.warning("[CB] OPEN — payload envoyé en DLQ")
        _write_dlq(payload, "circuit_breaker_open")
        return False

    bearer  = _auth.get_bearer()
    headers = {"Content-Type": "application/json"}
    if bearer:
        headers["Authorization"] = bearer

    for attempt in range(RETRY_MAX):
        try:
            r = requests.post(API_URL, json=payload, headers=headers, timeout=API_TIMEOUT)
            if r.status_code == 200:
                resp = r.json()
                _cb.record_success()
                log.info(
                    f"[API] ✓ {payload.get('source')}/{payload.get('attack_type')} "
                    f"(conf={payload.get('_attack_confidence',0):.0%}) "
                    f"→ decision={resp.get('decision')} action={resp.get('action')}"
                )
                return True
            elif r.status_code == 401:
                log.error("[API] 401 → re-login forcé")
                with _auth._lock:
                    _auth._access_token = None
                    _auth._logged_in    = False
                bearer = _auth.get_bearer()
                headers["Authorization"] = bearer
            elif r.status_code == 422:
                log.error(f"[API] 422 Validation: {r.text[:600]}")
                _write_dlq(payload, f"validation_error_422: {r.text[:200]}")
                return False
            elif r.status_code == 429:
                wait = RETRY_BASE ** (attempt + 1)
                log.warning(f"[API] 429 Rate-limit — attente {wait:.1f}s")
                time.sleep(wait)
            else:
                log.warning(f"[API] HTTP {r.status_code}: {r.text[:200]}")
                _cb.record_failure()
                if attempt < RETRY_MAX - 1:
                    time.sleep(RETRY_BASE ** attempt)
        except requests.exceptions.ConnectionError:
            log.warning(f"[API] Connexion refusée (tentative {attempt+1}/{RETRY_MAX})")
            _cb.record_failure()
            if attempt < RETRY_MAX - 1:
                time.sleep(RETRY_BASE ** attempt)
        except requests.exceptions.Timeout:
            log.warning(f"[API] Timeout {API_TIMEOUT}s (tentative {attempt+1}/{RETRY_MAX})")
            _cb.record_failure()
            if attempt < RETRY_MAX - 1:
                time.sleep(RETRY_BASE ** attempt)
        except Exception as exc:
            log.error(f"[API] Erreur : {exc}")
            _cb.record_failure()
            break

    _write_dlq(payload, "max_retries_exceeded")
    return False


# ══════════════════════════════════════════════════════════════
# WORKER QUEUE
# ══════════════════════════════════════════════════════════════

_work_queue: queue.Queue = queue.Queue(maxsize=10_000)


def _api_worker(worker_id: int) -> None:
    while True:
        try:
            item = _work_queue.get(timeout=2)
            if item is None:
                break
            forward_to_api(item)
            _work_queue.task_done()
        except queue.Empty:
            continue
        except Exception as exc:
            log.error(f"[Worker-{worker_id}] {exc}")


# ══════════════════════════════════════════════════════════════
# TCP HANDLER — Windows compatible (pas de fork)
# ══════════════════════════════════════════════════════════════

 
class _Handler(socketserver.StreamRequestHandler):
    """
    Handler TCP ligne par ligne.
    Timeout 300s (5 min) au lieu de 5s — connexion persistante.
    Compatible Windows (ThreadingMixIn, pas de ForkingMixIn).
    """
 
    def handle(self) -> None:
        peer = self.client_address
        log.debug(f"[TCP] ← {peer[0]}:{peer[1]}")
        buffer = b""
        try:
            # 300s = connexion persistante longue durée
            # Les tailers Ubuntu envoient toutes les 0.5s → pas de timeout
            self.connection.settimeout(300.0)
            while True:
                try:
                    chunk = self.connection.recv(65536)
                except socket.timeout:
                    break
                except Exception:
                    break
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    line_bytes, buffer = buffer.split(b"\n", 1)
                    self._process_line(
                        line_bytes.decode("utf-8", errors="replace").strip(), peer
                    )
            if buffer.strip():
                self._process_line(
                    buffer.decode("utf-8", errors="replace").strip(), peer
                )
        except Exception as exc:
            log.error(f"[TCP] {peer}: {exc}")
        finally:
            log.debug(f"[TCP] ✕ {peer[0]}:{peer[1]}")
 
    def _process_line(self, line: str, peer: tuple) -> None:
        if not line:
            return
        try:
            alert = json.loads(line)
        except json.JSONDecodeError:
            log.warning(f"[TCP] JSON invalide depuis {peer[0]}: {line[:120]}")
            return
        try:
            result  = classify(alert)
            payload = build_payload(alert, result)
            try:
                _work_queue.put_nowait(payload)
            except queue.Full:
                log.warning("[Queue] Pleine → envoi direct")
                threading.Thread(target=forward_to_api, args=(payload,), daemon=True).start()
        except Exception as exc:
            log.error(f"[Classify] {exc}", exc_info=True)
 
 
class _TCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    """
    Serveur TCP threadé avec keepalive.
    server_bind() EST DANS LA CLASSE (corrigé — était hors classe avant).
    """
    allow_reuse_address = True
    daemon_threads      = True
    address_family      = socket.AF_INET
 
    def server_bind(self) -> None:
        # Keepalive sur le socket serveur
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        try:
            # Commence à envoyer des probes après 60s d'inactivité
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE,  60)
            # Probe toutes les 10s
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
            # 5 probes avant de déclarer la connexion morte
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT,    5)
        except AttributeError:
            pass  # TCP_KEEPIDLE non supporté sur Windows — pas bloquant
        super().server_bind()
 

# ══════════════════════════════════════════════════════════════
# BOUCLES PÉRIODIQUES
# ══════════════════════════════════════════════════════════════

def _metrics_loop() -> None:
    while True:
        time.sleep(300)
        log.info(
            f"[METRICS] queue={_work_queue.qsize()} cb={_cb._state} "
            f"{dict(list(_metrics.items())[:15])}"
        )


def _retrain_loop() -> None:
    """Réentraînement automatique périodique sur nouvelles données."""
    while True:
        time.sleep(RETRAIN_INTERVAL)
        try:
            log.info("[AutoRetrain] Déclenchement périodique du réentraînement …")
            _retrain_periodic()
        except Exception as e:
            log.error(f"[AutoRetrain] {e}")


def _retrain_periodic() -> None:
    """Réentraîne le modèle sur les données synthétiques enrichies des alertes récentes."""
    log.info("[AutoRetrain] Génération du jeu de données …")
    all_rows = generate_dataset(n=TRAIN_SAMPLES, seed=int(time.time()) % 100000)
    X  = np.array([[r[f] for f in FEATURE_NAMES] for r in all_rows], dtype=np.float32)
    le = LabelEncoder().fit(ALL_ATTACK_TYPES)
    y  = le.transform([
        r["attack_type"] if r["attack_type"] in ALL_ATTACK_TYPES else "other"
        for r in all_rows
    ])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    scaler   = StandardScaler()
    X_tr_s   = scaler.fit_transform(X_tr)
    sw       = compute_sample_weight("balanced", y_tr)
    model    = build_ensemble()
    model.fit(X_tr_s, y_tr, sample_weight=sw)
    f1 = f1_score(y_te, model.predict(scaler.transform(X_te)), average="macro")
    log.info(f"[AutoRetrain] F1 macro = {f1:.4f}")
    joblib.dump(model,  MODEL_PATH, compress=3)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump({
        "le_attack":     le,
        "feature_names": FEATURE_NAMES,
        "all_attacks":   ALL_ATTACK_TYPES,
    }, ENCODER_PATH)
    META_PATH.write_text(json.dumps({
        "trained_at":    datetime.now(timezone.utc).isoformat(),
        "samples":       TRAIN_SAMPLES,
        "n_features":    N_FEATURES,
        "n_classes":     len(le.classes_),
        "f1_macro":      round(float(f1), 4),
        "attacks":       list(le.classes_),
        "feature_names": FEATURE_NAMES,
    }, indent=2, ensure_ascii=False))
    _load_models()
    log.info("[AutoRetrain] ✓ Modèle rechargé.")

# ══════════════════════════════════════════════════════════════
# SERVEUR PRINCIPAL
# ══════════════════════════════════════════════════════════════

def start_server() -> None:
    ml_ok = _load_models()
    if not ml_ok:
        log.warning("⚠ Mode règles uniquement (ML absent). Lancez --train pour entraîner.")

    log.info("[Auth] Login initial …")
    _auth.get_bearer()
    if _auth.is_authenticated():
        log.info("[Auth] ✓ Authentifié")
    else:
        log.warning("[Auth] ⚠ Non authentifié — les envois peuvent échouer")

    # Threads background
    threading.Thread(target=_token_refresh_loop, daemon=True, name="token-refresh").start()

    for i in range(WORKER_COUNT):
        threading.Thread(target=_api_worker, args=(i,), daemon=True, name=f"api-worker-{i}").start()

    threading.Thread(target=_metrics_loop,  daemon=True, name="metrics").start()
    threading.Thread(target=_retrain_loop,  daemon=True, name="auto-retrain").start()

    server = _TCPServer((LISTEN_HOST, LISTEN_PORT), _Handler)

    log.info("╔══════════════════════════════════════════════════════╗")
    log.info(f"║  Sentinel AI — Classifier v5.0 (Windows)             ║")
    log.info(f"║  Écoute  : {LISTEN_HOST}:{LISTEN_PORT:<31} ║")
    log.info(f"║  API     : {API_URL:<33} ║")
    log.info(f"║  Auth    : {API_EMAIL or 'NO AUTH':<33} ║")
    log.info(f"║  Workers : {WORKER_COUNT:<33} ║")
    log.info(f"║  ML      : {'✓ chargé' if ml_ok else '✗ absent (règles uniquement)':<33} ║")
    log.info(f"║  Sources : WAZUH | NOD32 | CENTREON                  ║")
    log.info("╚══════════════════════════════════════════════════════╝")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Arrêt propre …")
        _auth.logout()
        for _ in range(WORKER_COUNT):
            _work_queue.put(None)
        server.shutdown()
        log.info("✓ Arrêt terminé")


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sentinel AI — Classifier v5.0 (Windows)")
    ap.add_argument("--train",   action="store_true", help="Entraîner le modèle ML")
    ap.add_argument("--samples", type=int, default=TRAIN_SAMPLES,
                    help=f"Nb échantillons (défaut: {TRAIN_SAMPLES})")
    args = ap.parse_args()

    if args.train:
        f1 = train_model(n_samples=args.samples)
        print(f"\n✓ Entraînement terminé — F1 macro = {f1:.4f}")
        print(f"✓ Modèle dans : {MODEL_DIR}")
    else:
        start_server()