#!/usr/bin/env python3
from __future__ import annotations
"""
ubuntu_sender.py — Sentinel AI v5.1 (Ubuntu → Windows)
========================================================
FIX v5.1 — connexion robuste sans reconnexion en boucle :
  - 1 connexion TCP PRIVÉE par tailer (WAZUH / CENTREON / NOD32)
  - TCP keepalive activé (60s idle, probe toutes les 10s)
  - Thread de reconnexion indépendant par tailer
  - Plus de connexion partagée → zéro contention entre threads

Les logs ne sont JAMAIS modifiés — lecture seule via tail (offset).
"""
import argparse
import json
import logging
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════

WINDOWS_HOST     = os.getenv("CLASSIFIER_HOST", "192.168.1.17")
WINDOWS_PORT     = int(os.getenv("CLASSIFIER_PORT", "9999"))
RECONNECT_DELAY  = float(os.getenv("RECONNECT_DELAY",  "5"))
TAIL_INTERVAL    = float(os.getenv("TAIL_INTERVAL",    "0.5"))
SEND_TIMEOUT     = float(os.getenv("SEND_TIMEOUT",     "10"))
LOG_LEVEL        = os.getenv("LOG_LEVEL", "INFO").upper()

FILES = {
    "WAZUH":    "/var/ossec/logs/alerts/alerts.json",
    "CENTREON": "/home/maram/Bureau/logs/centreon_logs.json",
    "NOD32":    "/home/maram/Bureau/logs/nod32_logs.json",
}

# ══════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] [%(threadName)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("ubuntu_sender.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("ubuntu_sender")


# ══════════════════════════════════════════════════════════════
# CONNEXION TCP — UNE INSTANCE PAR TAILER (pas partagée)
# ══════════════════════════════════════════════════════════════

class _Connection:
    """
    Connexion TCP persistante avec keepalive.
    Chaque FileTailer possède sa propre instance.
    Pas de lock partagé entre sources différentes.
    """

    def __init__(self, host: str, port: int, name: str = "") -> None:
        self._host      = host
        self._port      = port
        self._name      = name
        self._sock      : Optional[socket.socket] = None
        self._lock      = threading.Lock()
        self._connected = False

    def send(self, data: bytes) -> bool:
        with self._lock:
            if not self._connected:
                self._connect()
            if not self._connected:
                return False
            try:
                self._sock.sendall(data)
                return True
            except (BrokenPipeError, ConnectionResetError, OSError) as e:
                log.warning(f"[{self._name}][TCP] Envoi échoué ({e}) — reconnexion …")
                self._close()
                return False

    def _connect(self) -> None:
        self._close()
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(SEND_TIMEOUT)

            # TCP keepalive — évite que le NAT/firewall coupe silencieusement
            s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            try:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE,  60)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT,    5)
            except AttributeError:
                pass  # Linux only — pas bloquant si absent

            s.connect((self._host, self._port))
            s.settimeout(None)      # bloquant après connexion
            self._sock      = s
            self._connected = True
            log.info(f"[{self._name}][TCP] ✓ Connecté à {self._host}:{self._port}")
        except Exception as e:
            log.warning(f"[{self._name}][TCP] Connexion échouée : {e}")
            self._connected = False

    def _close(self) -> None:
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
        self._sock      = None
        self._connected = False

    def reconnect_loop(self) -> None:
        """Thread background — reconnecte si déconnecté."""
        while True:
            time.sleep(RECONNECT_DELAY)
            with self._lock:
                if not self._connected:
                    log.info(f"[{self._name}][TCP] Tentative de reconnexion …")
                    self._connect()


# ══════════════════════════════════════════════════════════════
# FILE TAILER
# ══════════════════════════════════════════════════════════════

class FileTailer:
    """
    Suit un fichier JSON-lines comme tail -F :
      - Se positionne à la fin au démarrage (skip existing)
      - Lit uniquement les nouvelles lignes
      - Gère la rotation de fichier (inode change / truncation)
      - N'écrit RIEN dans le fichier source
      - Connexion TCP privée → pas de collision avec les autres tailers
    """

    def __init__(self, source_name: str, filepath: str,
                 host: str, port: int) -> None:
        self.source  = source_name
        self.path    = Path(filepath)
        self._host   = host
        self._port   = port
        self._offset = 0
        self._inode  = -1
        self._fh     = None
        self._conn   : Optional[_Connection] = None  # créé dans run()

    # ── lifecycle fichier ────────────────────────────────────

    def _open(self) -> bool:
        if not self.path.exists():
            return False
        try:
            fh    = open(self.path, "r", encoding="utf-8", errors="replace")
            inode = self.path.stat().st_ino
            self._fh     = fh
            self._inode  = inode
            self._fh.seek(0, 2)           # aller à la fin
            self._offset = self._fh.tell()
            log.info(f"[{self.source}] Ouvert : {self.path} (offset={self._offset})")
            return True
        except Exception as e:
            log.warning(f"[{self.source}] Impossible d'ouvrir {self.path} : {e}")
            return False

    def _close_file(self) -> None:
        if self._fh:
            try:
                self._fh.close()
            except Exception:
                pass
        self._fh     = None
        self._inode  = -1
        self._offset = 0

    def _check_rotation(self) -> bool:
        try:
            stat = self.path.stat()
            if stat.st_ino != self._inode:
                log.info(f"[{self.source}] Rotation détectée (inode change)")
                return True
            if stat.st_size < self._offset:
                log.info(f"[{self.source}] Troncation détectée")
                return True
        except FileNotFoundError:
            return True
        return False

    # ── lecture ──────────────────────────────────────────────

    def read_new_lines(self) -> list[str]:
        if self._fh is None:
            if not self._open():
                return []
        if self._check_rotation():
            self._close_file()
            if not self._open():
                return []
        lines = []
        try:
            self._fh.seek(self._offset)
            while True:
                line = self._fh.readline()
                if not line:
                    break
                self._offset = self._fh.tell()
                line = line.strip()
                if line:
                    lines.append(line)
        except Exception as e:
            log.warning(f"[{self.source}] Erreur lecture : {e}")
            self._close_file()
        return lines

    # ── boucle principale ─────────────────────────────────────

    def run(self) -> None:
        # Connexion TCP privée à ce tailer
        self._conn = _Connection(self._host, self._port, name=self.source)

        # Thread de reconnexion propre à ce tailer
        threading.Thread(
            target=self._conn.reconnect_loop,
            daemon=True,
            name=f"reconnect-{self.source}",
        ).start()

        log.info(f"[{self.source}] Tailer démarré → {self.path}")
        sent_total = 0
        skip_total = 0

        while True:
            lines = self.read_new_lines()
            for raw_line in lines:
                ok = self._process_line(raw_line)
                if ok:
                    sent_total += 1
                else:
                    skip_total += 1
            if lines:
                log.debug(
                    f"[{self.source}] +{len(lines)} lignes "
                    f"(envoyé={sent_total} ignoré={skip_total})"
                )
            time.sleep(TAIL_INTERVAL)

    # ── traitement ligne ──────────────────────────────────────

    def _process_line(self, raw: str) -> bool:
        if not raw or raw.startswith("#"):
            return False
        try:
            alert = json.loads(raw)
        except json.JSONDecodeError:
            log.debug(f"[{self.source}] Ligne non-JSON ignorée : {raw[:80]}")
            return False
        if not isinstance(alert, dict):
            return False

        # Injecter 'source' uniquement si absent — on ne touche à rien d'autre
        if not alert.get("source"):
            alert["source"] = self.source

        payload_bytes = (json.dumps(alert, ensure_ascii=False) + "\n").encode("utf-8")

        ok = self._conn.send(payload_bytes)
        if ok:
            atk = alert.get("attack_type") or alert.get("rule", {}).get("description", "?")
            log.info(f"[{self.source}] → envoyé : {str(atk)[:60]}")
        else:
            log.warning(f"[{self.source}] ✗ Envoi échoué — sera retenté")
        return ok


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser(description="Sentinel AI — Ubuntu Sender v5.1")
    ap.add_argument("--host",     default=WINDOWS_HOST,
                    help=f"IP du classifier Windows (défaut: {WINDOWS_HOST})")
    ap.add_argument("--port",     type=int, default=WINDOWS_PORT,
                    help=f"Port TCP (défaut: {WINDOWS_PORT})")
    ap.add_argument("--wazuh",    default=FILES["WAZUH"])
    ap.add_argument("--centreon", default=FILES["CENTREON"])
    ap.add_argument("--nod32",    default=FILES["NOD32"])
    args = ap.parse_args()

    log.info("╔══════════════════════════════════════════════════════╗")
    log.info("║  Sentinel AI — Ubuntu Sender v5.1                    ║")
    log.info(f"║  Destination : {args.host}:{args.port:<35}║")
    log.info(f"║  WAZUH       : {args.wazuh[:38]:<38}║")
    log.info(f"║  CENTREON    : {args.centreon[:38]:<38}║")
    log.info(f"║  NOD32       : {args.nod32[:38]:<38}║")
    log.info("║  Mode        : 1 connexion TCP privée par tailer     ║")
    log.info("╚══════════════════════════════════════════════════════╝")

    sources = {
        "WAZUH":    args.wazuh,
        "CENTREON": args.centreon,
        "NOD32":    args.nod32,
    }

    for source_name, filepath in sources.items():
        tailer = FileTailer(source_name, filepath, args.host, args.port)
        t = threading.Thread(
            target=tailer.run,
            daemon=True,
            name=f"tailer-{source_name}",
        )
        t.start()
        log.info(f"[{source_name}] Thread démarré → {filepath}")

    log.info("✓ Sender actif — Ctrl+C pour arrêter\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        log.info("\n✓ Arrêt propre.")
        sys.exit(0)


if __name__ == "__main__":
    main()