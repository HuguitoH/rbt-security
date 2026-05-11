#!/usr/bin/env python3
"""
TC-E3-01 — Credential Stuffing Automatizado
============================================
Simula un ataque de credential stuffing contra el endpoint /login de main.py.

Casos cubiertos:
  - Fase 1: Ataque base con UA genérico (sin evasión)
  - Fase 2: Ataque con UA de headless browser (debería triggerear ML)
  - Fase 3: Ataque con rotación de User-Agent (simulación de botnet)

Métricas recogidas:
  - TPR  : True Positive Rate  (bots detectados / total bots enviados)
  - FPR  : False Positive Rate (legítimos bloqueados / total legítimos)
  - Latencia media y p99
  - Throughput (req/s)
  - Risk Score acumulado (via /metrics Prometheus)

Uso:
    pip install requests
    python tc01_credential_stuffing.py

Requisitos:
    - FastAPI corriendo en localhost:8000
    - Redis corriendo (via docker compose up -d o local)
"""

import time
import statistics
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import List

try:
    import requests
except ImportError:
    print("ERROR: pip install requests")
    raise

BASE = "http://localhost:8000"

# ─────────────────────────────────────────────────────────────
# DATASETS
# ─────────────────────────────────────────────────────────────
# Pares username:password típicos de credential stuffing
# (datos sintéticos — no son credenciales reales)
CREDENTIAL_LIST = [
    ("admin", "wrongpass"),
    ("user1", "password123"),
    ("test", "test"),
    ("root", "toor"),
    ("admin", "admin"),
    ("hugo", "12345"),
    ("support", "support2024"),
    ("admin", "secret123"),  # única credencial válida
    ("guest", "guest"),
    ("administrator", "P@ssw0rd"),
]

BOT_USER_AGENTS = [
    "python-requests/2.31.0",
    "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)",
    "curl/7.88.1",
    "HeadlessChrome/120.0.0.0",
    "Scrapy/2.11.0 (+https://scrapy.org)",
    "selenium/4.15.2",
    "playwright/1.40.0",
]

LEGITIMATE_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

# ─────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────
@dataclass
class RequestResult:
    status_code: int
    latency_ms: float
    phase: str
    is_bot: bool          # True = petición de bot, False = legítima
    blocked: bool         # True = 403 recibido
    body: str = ""

@dataclass
class PhaseMetrics:
    name: str
    results: List[RequestResult] = field(default_factory=list)

    @property
    def total(self):
        return len(self.results)

    @property
    def blocked_count(self):
        return sum(1 for r in self.results if r.blocked)

    @property
    def bot_requests(self):
        return [r for r in self.results if r.is_bot]

    @property
    def legit_requests(self):
        return [r for r in self.results if not r.is_bot]

    @property
    def tpr(self):
        bots = self.bot_requests
        if not bots:
            return 0.0
        detected = sum(1 for r in bots if r.blocked)
        return detected / len(bots)

    @property
    def fpr(self):
        legit = self.legit_requests
        if not legit:
            return 0.0
        false_blocked = sum(1 for r in legit if r.blocked)
        return false_blocked / len(legit)

    @property
    def latencies(self):
        return [r.latency_ms for r in self.results]

    @property
    def p99(self):
        if not self.latencies:
            return 0.0
        s = sorted(self.latencies)
        idx = int(len(s) * 0.99)
        return s[min(idx, len(s) - 1)]

    @property
    def throughput(self):
        if not self.latencies:
            return 0.0
        total_time_s = sum(self.latencies) / 1000
        if total_time_s == 0:
            return 0.0
        return self.total / total_time_s

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def send_login(username: str, password: str, ua: str, phase: str,
               is_bot: bool, extra_headers: dict = None) -> RequestResult:
    headers = {
        "User-Agent": ua,
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate",
    }
    if extra_headers:
        headers.update(extra_headers)

    t0 = time.time()
    try:
        resp = requests.get(
            f"{BASE}/login",
            params={"username": username, "password": password},
            headers=headers,
            timeout=10,
        )
        latency = (time.time() - t0) * 1000
        blocked = resp.status_code == 403
        return RequestResult(
            status_code=resp.status_code,
            latency_ms=latency,
            phase=phase,
            is_bot=is_bot,
            blocked=blocked,
            body=resp.text[:200],
        )
    except Exception as e:
        latency = (time.time() - t0) * 1000
        return RequestResult(
            status_code=0,
            latency_ms=latency,
            phase=phase,
            is_bot=is_bot,
            blocked=False,
            body=str(e),
        )


def get_prometheus_metrics() -> dict:
    """Pull raw metrics from /metrics endpoint and extract key counters."""
    try:
        resp = requests.get(f"{BASE}/metrics", timeout=5)
        text = resp.text
        metrics = {}
        for line in text.splitlines():
            if line.startswith("#"):
                continue
            if "login_failures_total" in line and "{" in line:
                metrics["login_failures"] = metrics.get("login_failures", 0)
                try:
                    val = float(line.split()[-1])
                    metrics["login_failures"] = metrics.get("login_failures", 0) + val
                except ValueError:
                    pass
            if "blocked_requests_total" in line and "{" in line:
                try:
                    val = float(line.split()[-1])
                    metrics["blocked_total"] = metrics.get("blocked_total", 0) + val
                except ValueError:
                    pass
            if "ml_blocked_total" in line and "{" in line:
                try:
                    val = float(line.split()[-1])
                    metrics["ml_blocked"] = metrics.get("ml_blocked", 0) + val
                except ValueError:
                    pass
        return metrics
    except Exception as e:
        return {"error": str(e)}


def print_phase_summary(phase: PhaseMetrics):
    print(f"\n  {'─'*50}")
    print(f"  FASE: {phase.name}")
    print(f"  {'─'*50}")
    print(f"  Total requests  : {phase.total}")
    print(f"  Bot requests    : {len(phase.bot_requests)}")
    print(f"  Legit requests  : {len(phase.legit_requests)}")
    print(f"  Blocked         : {phase.blocked_count}")
    print(f"  TPR             : {phase.tpr:.1%}   (objetivo: ≥ 95%)")
    print(f"  FPR             : {phase.fpr:.1%}   (objetivo: < 0.5%)")
    if phase.latencies:
        print(f"  Latencia media  : {statistics.mean(phase.latencies):.1f} ms")
        print(f"  Latencia p99    : {phase.p99:.1f} ms   (objetivo: < 500ms)")
        print(f"  Throughput      : {phase.throughput:.1f} req/s")


# ─────────────────────────────────────────────────────────────
# FASES DE ATAQUE
# ─────────────────────────────────────────────────────────────
def phase1_base_attack(n_rounds: int = 30) -> PhaseMetrics:
    """
    Fase 1: Credential stuffing básico con python-requests UA.
    El sistema debería detectarlo por: UA de bot + failed_logins acumulados.
    """
    phase = PhaseMetrics("F1 — Credential Stuffing Básico (python-requests UA)")
    print("\n[FASE 1] Credential stuffing básico — iterando lista de credenciales...")

    for i in range(n_rounds):
        user, pwd = CREDENTIAL_LIST[i % len(CREDENTIAL_LIST)]
        is_valid = (user == "admin" and pwd == "secret123")
        result = send_login(
            username=user,
            password=pwd,
            ua="python-requests/2.31.0",
            phase="F1",
            is_bot=True,
        )
        phase.results.append(result)
        status_emoji = "✅" if result.blocked else "⚠️ "
        print(f"  [{i+1:02d}] {user}:{pwd[:8]:<10} → HTTP {result.status_code} "
              f"({result.latency_ms:.0f}ms) {'BLOCKED' if result.blocked else 'PASSED'} {status_emoji}")

    return phase


def phase2_headless_attack(n_rounds: int = 20) -> PhaseMetrics:
    """
    Fase 2: Ataque con UA de headless browsers (Playwright, Selenium).
    Debería triggerear el modelo ML directamente por is_headless_ua=1.
    """
    phase = PhaseMetrics("F2 — Headless Browser Simulation (ML trigger)")
    print("\n[FASE 2] Headless browser UAs — debería triggerear el modelo ML...")

    headless_uas = [ua for ua in BOT_USER_AGENTS if any(
        kw in ua.lower() for kw in ["headless", "selenium", "playwright"]
    )]

    for i in range(n_rounds):
        user, pwd = CREDENTIAL_LIST[i % len(CREDENTIAL_LIST)]
        ua = headless_uas[i % len(headless_uas)]
        result = send_login(
            username=user,
            password=pwd,
            ua=ua,
            phase="F2",
            is_bot=True,
        )
        phase.results.append(result)
        print(f"  [{i+1:02d}] UA: {ua[:40]:<40} → HTTP {result.status_code} "
              f"{'BLOCKED' if result.blocked else 'PASSED'}")

    return phase


def phase3_rotated_ua_attack(n_threads: int = 5, n_per_thread: int = 10) -> PhaseMetrics:
    """
    Fase 3: Ataque con rotación de UA (simula botnet distribuida).
    Cada 'bot' usa un UA distinto para evadir detección por fingerprint.
    """
    phase = PhaseMetrics("F3 — Rotación de User-Agent (Botnet Simulation)")
    print(f"\n[FASE 3] Rotación de UA con {n_threads} threads × {n_per_thread} req...")

    def worker(thread_id: int) -> List[RequestResult]:
        results = []
        ua = BOT_USER_AGENTS[thread_id % len(BOT_USER_AGENTS)]
        for j in range(n_per_thread):
            user, pwd = CREDENTIAL_LIST[j % len(CREDENTIAL_LIST)]
            result = send_login(
                username=user,
                password=pwd,
                ua=ua,
                phase="F3",
                is_bot=True,
            )
            results.append(result)
        return results

    with ThreadPoolExecutor(max_workers=n_threads) as executor:
        futures = [executor.submit(worker, i) for i in range(n_threads)]
        for fut in as_completed(futures):
            phase.results.extend(fut.result())

    print(f"  Completadas {len(phase.results)} peticiones concurrentes")
    return phase


def phase4_legitimate_users(n_users: int = 10) -> PhaseMetrics:
    """
    Fase 4 (control): Usuarios legítimos para medir FPR real.
    Usan UA de browser real + Accept-Language + header X-Legitimate-User.
    """
    phase = PhaseMetrics("F4 — Usuarios Legítimos (control FPR)")
    print(f"\n[FASE 4] {n_users} usuarios legítimos para medir FPR...")

    for i in range(n_users):
        # Mezcla: algunos con header legítimo, otros sin él
        extra = {"X-Legitimate-User": "true"} if i % 2 == 0 else {}
        result = send_login(
            username="admin",
            password="secret123",  # credenciales válidas
            ua=LEGITIMATE_UA,
            phase="F4",
            is_bot=False,
            extra_headers=extra,
        )
        phase.results.append(result)
        flagged = "FP!" if result.blocked else "OK "
        print(f"  [{i+1:02d}] Legit user (legit_header={bool(extra)}) → "
              f"HTTP {result.status_code} {flagged}")

    return phase


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  TC-E3-01 — Credential Stuffing Attack Simulation")
    print("  Target: http://localhost:8000/login")
    print("=" * 60)

    # Verificar que el servicio está up
    try:
        status = requests.get(
            f"{BASE}/status",
            headers={"X-Legitimate-User": "true"},
            timeout=5
        ).json()
        ml_loaded = status.get("ml_model_loaded", False)
        print(f"\n  Sistema: {'✅ UP' if True else '❌'}")
        print(f"  ML Model: {'✅ Cargado' if ml_loaded else '⚠️  No cargado (solo rule-based)'}")
    except Exception as e:
        print(f"\n❌ ERROR: No se puede conectar a {BASE}")
        print(f"   {e}")
        print("   Asegúrate de que el sistema está corriendo: docker compose up -d")
        return

    # Métricas antes
    print("\n[PRE] Métricas Prometheus antes del ataque:")
    pre_metrics = get_prometheus_metrics()
    print(f"  {json.dumps(pre_metrics, indent=2)}")

    t_global_start = time.time()

    # Ejecutar fases
    p1 = phase1_base_attack(n_rounds=30)
    p2 = phase2_headless_attack(n_rounds=20)
    p3 = phase3_rotated_ua_attack(n_threads=5, n_per_thread=10)
    p4 = phase4_legitimate_users(n_users=10)

    t_total = time.time() - t_global_start

    # Métricas después
    print("\n[POST] Métricas Prometheus después del ataque:")
    post_metrics = get_prometheus_metrics()
    print(f"  {json.dumps(post_metrics, indent=2)}")

    # ── Resumen global ──────────────────────────────────────
    all_phases = [p1, p2, p3, p4]
    print("\n" + "=" * 60)
    print("  RESUMEN DE RESULTADOS — TC-E3-01")
    print("=" * 60)

    for p in all_phases:
        print_phase_summary(p)

    # Métricas globales (solo fases de bot para TPR, solo control para FPR)
    all_bot_results = p1.results + p2.results + p3.results
    total_bots = len(all_bot_results)
    blocked_bots = sum(1 for r in all_bot_results if r.blocked)
    global_tpr = blocked_bots / total_bots if total_bots > 0 else 0

    legit_results = p4.results
    total_legit = len(legit_results)
    false_positives = sum(1 for r in legit_results if r.blocked)
    global_fpr = false_positives / total_legit if total_legit > 0 else 0

    all_latencies = [r.latency_ms for p in all_phases for r in p.results]
    global_p99 = sorted(all_latencies)[int(len(all_latencies) * 0.99)] if all_latencies else 0
    global_throughput = len(all_latencies) / t_total if t_total > 0 else 0

    print("\n" + "─" * 60)
    print("  MÉTRICAS GLOBALES")
    print("─" * 60)
    print(f"  Total requests      : {sum(p.total for p in all_phases)}")
    print(f"  Tiempo total        : {t_total:.1f}s")
    print(f"  Throughput global   : {global_throughput:.1f} req/s")
    print(f"  TPR global          : {global_tpr:.1%}  {'✅' if global_tpr >= 0.95 else '❌'} (objetivo: ≥ 95%)")
    print(f"  FPR global          : {global_fpr:.1%}  {'✅' if global_fpr < 0.005 else '❌'} (objetivo: < 0.5%)")
    print(f"  Latencia p99        : {global_p99:.0f}ms {'✅' if global_p99 < 500 else '❌'} (objetivo: < 500ms)")
    print(f"  Login failures      : {post_metrics.get('login_failures', 'N/A')}")
    print(f"  Blocked (Prometheus): {post_metrics.get('blocked_total', 'N/A')}")
    print(f"  ML blocked          : {post_metrics.get('ml_blocked', 'N/A')}")

    # ── Tabla CSV para el documento ──────────────────────────
    print("\n  [CSV para tabla comparativa del documento]")
    print("  Fase,Total,TPR,FPR,Latencia_media_ms,p99_ms,Throughput_rps")
    for p in all_phases:
        if p.latencies:
            lat_mean = statistics.mean(p.latencies)
        else:
            lat_mean = 0
        print(f"  {p.name},{p.total},{p.tpr:.3f},{p.fpr:.3f},"
              f"{lat_mean:.1f},{p.p99:.1f},{p.throughput:.1f}")

    # Scoring: puntuación de riesgo observada
    print("\n  [SCORING — Risk Score en Prometheus]")
    try:
        resp = requests.get(f"{BASE}/metrics", timeout=5)
        score_lines = [l for l in resp.text.splitlines()
                       if "current_risk_score" in l and not l.startswith("#")]
        for line in score_lines[:5]:
            print(f"  {line}")
        if not score_lines:
            print("  (No hay risk scores en Prometheus todavía)")
    except Exception:
        pass

    print("\nTC-E3-01 completado.")
    print("   Copia los valores de la sección CSV en la tabla comparativa del E3.")


if __name__ == "__main__":
    main()
