#!/usr/bin/env python3
"""
TC-E3-02 — Scraping Distribuido
================================
Simula scraping distribuido contra /api/data de main.py.

Casos cubiertos:
  - Fase 1: Scraping secuencial con UA único (detección por fingerprint)
  - Fase 2: Scraping con fingerprints distintos (rotación IP simulada via X-Forwarded-For)
  - Fase 3: Scraping con headers legítimos pero ritmo de máquina
  - Fase 4: Acceso directo a /metrics (SSRF-adjacent, OWASP API7 — TC-04 del E2)

Métricas recogidas:
  - TPR, FPR, Latencia p99, Throughput, Risk Score

Uso:
    python tc02_scraping_distribuido.py
"""

import time
import statistics
import random
import string
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import List, Tuple

try:
    import requests
except ImportError:
    print("ERROR: pip install requests")
    raise

BASE = "http://localhost:8000"

# ─────────────────────────────────────────────────────────────
# DATASETS
# ─────────────────────────────────────────────────────────────
SCRAPER_UAS = [
    "Scrapy/2.11.0 (+https://scrapy.org)",
    "python-requests/2.31.0",
    "Go-http-client/1.1",
    "Java/11.0.20",
    "curl/7.88.1",
    "axios/1.6.2",
    "node-fetch/3.3.2",
]

LEGIT_UAS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/119.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
]

# IPs ficticias para simular distribución en scraping
FAKE_IPS = [f"10.0.{i}.{j}" for i in range(1, 6) for j in range(1, 6)]

# ─────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────
@dataclass
class RequestResult:
    status_code: int
    latency_ms: float
    phase: str
    is_bot: bool
    blocked: bool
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
        return sum(1 for r in bots if r.blocked) / len(bots)

    @property
    def fpr(self):
        legit = self.legit_requests
        if not legit:
            return 0.0
        return sum(1 for r in legit if r.blocked) / len(legit)

    @property
    def latencies(self):
        return [r.latency_ms for r in self.results]

    @property
    def p99(self):
        if not self.latencies:
            return 0.0
        s = sorted(self.latencies)
        return s[min(int(len(s) * 0.99), len(s) - 1)]

    @property
    def throughput(self):
        if not self.latencies:
            return 0.0
        t = sum(self.latencies) / 1000
        return self.total / t if t > 0 else 0


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def scrape_request(ua: str, phase: str, is_bot: bool,
                   forwarded_ip: str = None,
                   extra_headers: dict = None,
                   endpoint: str = "/api/data") -> RequestResult:
    headers = {"User-Agent": ua}
    if forwarded_ip:
        headers["X-Forwarded-For"] = forwarded_ip
    if is_bot:
        # Scrapers generalmente NO mandan Accept-Language ni Accept-Encoding completo
        headers["Accept"] = "*/*"
    else:
        headers["Accept-Language"] = "en-US,en;q=0.9"
        headers["Accept-Encoding"] = "gzip, deflate, br"
        headers["Accept"] = "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
    if extra_headers:
        headers.update(extra_headers)

    t0 = time.time()
    try:
        resp = requests.get(f"{BASE}{endpoint}", headers=headers, timeout=10)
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
        return RequestResult(0, latency, phase, is_bot, False, str(e))


def extract_risk_scores() -> List[Tuple[str, float]]:
    """Extrae current_risk_score de /metrics."""
    try:
        resp = requests.get(f"{BASE}/metrics", timeout=5)
        scores = []
        for line in resp.text.splitlines():
            if line.startswith("current_risk_score{") and not line.startswith("#"):
                try:
                    identifier = line.split('"')[1]
                    value = float(line.split()[-1])
                    scores.append((identifier, value))
                except (IndexError, ValueError):
                    pass
        return sorted(scores, key=lambda x: x[1], reverse=True)
    except Exception:
        return []


def print_phase_summary(p: PhaseMetrics):
    print(f"\n  ── {p.name} ──")
    print(f"  Total: {p.total} | Blocked: {p.blocked_count} | "
          f"TPR: {p.tpr:.1%} | FPR: {p.fpr:.1%} | "
          f"p99: {p.p99:.0f}ms | Throughput: {p.throughput:.1f} req/s")


# ─────────────────────────────────────────────────────────────
# FASES
# ─────────────────────────────────────────────────────────────
def phase1_sequential_scraping(n: int = 40) -> PhaseMetrics:
    """
    Fase 1: Scraping secuencial con UA de scraper conocido.
    Sin rotación — mismo fingerprint en cada request.
    El rate counter en Redis debería incrementar linealmente.
    """
    phase = PhaseMetrics("F1 — Scraping Secuencial (UA fijo)")
    print(f"\n[FASE 1] {n} requests secuenciales con Scrapy UA...")

    for i in range(n):
        result = scrape_request(
            ua="Scrapy/2.11.0 (+https://scrapy.org)",
            phase="F1",
            is_bot=True,
        )
        phase.results.append(result)
        if (i + 1) % 10 == 0:
            print(f"  [{i+1:02d}/{n}] HTTP {result.status_code} "
                  f"({result.latency_ms:.0f}ms) "
                  f"{'BLOCKED' if result.blocked else 'passed'}")

    return phase


def phase2_distributed_scraping(n_nodes: int = 5, n_per_node: int = 15) -> PhaseMetrics:
    """
    Fase 2: Scraping distribuido — cada 'nodo' usa IP y UA distintos.
    Simula una botnet donde cada agente tiene fingerprint diferente.
    Prueba si el sistema detecta el patrón colectivo vs individual.
    """
    phase = PhaseMetrics("F2 — Scraping Distribuido (rotación IP+UA)")
    print(f"\n[FASE 2] {n_nodes} nodos × {n_per_node} req (rotación IP/UA)...")

    def node_worker(node_id: int) -> List[RequestResult]:
        ua = SCRAPER_UAS[node_id % len(SCRAPER_UAS)]
        ip = FAKE_IPS[node_id % len(FAKE_IPS)]
        results = []
        for _ in range(n_per_node):
            r = scrape_request(ua=ua, phase="F2", is_bot=True, forwarded_ip=ip)
            results.append(r)
        return results

    with ThreadPoolExecutor(max_workers=n_nodes) as executor:
        futures = {executor.submit(node_worker, i): i for i in range(n_nodes)}
        for fut in as_completed(futures):
            node_id = futures[fut]
            results = fut.result()
            phase.results.extend(results)
            blocked = sum(1 for r in results if r.blocked)
            print(f"  Nodo {node_id} (IP={FAKE_IPS[node_id % len(FAKE_IPS)]}) "
                  f"— {len(results)} req, {blocked} bloqueados")

    return phase


def phase3_evasion_scraping(n: int = 25) -> PhaseMetrics:
    """
    Fase 3: Scraper que intenta evadir con headers legítimos.
    UA real de navegador + Accept-Language + sin headless keywords.
    Pero ritmo de máquina (sin delays entre requests).
    """
    phase = PhaseMetrics("F3 — Scraping con Evasión (UA legítimo, sin delay)")
    print(f"\n[FASE 3] {n} requests con UA legítimo pero ritmo de máquina...")

    for i in range(n):
        ua = LEGIT_UAS[i % len(LEGIT_UAS)]
        # Sin Accept-Language header — el sistema lo detecta como señal de bot
        headers = {
            "Accept-Encoding": "gzip, deflate",
            # Intencionalmente sin Accept-Language
        }
        result = scrape_request(
            ua=ua,
            phase="F3",
            is_bot=True,  # Sigue siendo bot — solo cambia el UA
            extra_headers=headers,
        )
        phase.results.append(result)
        if (i + 1) % 5 == 0:
            print(f"  [{i+1:02d}/{n}] {ua[:50]:<50} → "
                  f"HTTP {result.status_code} {'BLOCKED' if result.blocked else 'passed'}")

    return phase


def phase4_prometheus_access(n: int = 10) -> PhaseMetrics:
    """
    Fase 4: Acceso directo a /metrics (TC-04 del E2 — OWASP API7).
    El endpoint de Prometheus no debería ser accesible desde el exterior.
    En este laboratorio está expuesto — documentar como finding.
    """
    phase = PhaseMetrics("F4 — Acceso a /metrics (OWASP API7 — Prometheus exposure)")
    print(f"\n[FASE 4] {n} accesos a /metrics para validar exposición...")

    for i in range(n):
        result = scrape_request(
            ua="python-requests/2.31.0",
            phase="F4",
            is_bot=True,
            endpoint="/metrics",
        )
        phase.results.append(result)
        accessible = result.status_code == 200
        print(f"  [{i+1:02d}] /metrics → HTTP {result.status_code} "
              f"{'⚠️  ACCESIBLE (finding)' if accessible else '✅ Bloqueado'}")

    # Finding específico: ¿qué datos se exponen?
    if any(r.status_code == 200 for r in phase.results):
        print("\n  ⚠️  FINDING: /metrics accesible sin autenticación")
        print("  Datos expuestos (muestra):")
        try:
            resp = requests.get(f"{BASE}/metrics", timeout=5)
            lines = [l for l in resp.text.splitlines()
                     if not l.startswith("#") and l.strip()][:10]
            for line in lines:
                print(f"    {line}")
        except Exception:
            pass

    return phase


def phase5_legit_users(n: int = 10) -> PhaseMetrics:
    """Fase 5: Usuarios legítimos para medir FPR."""
    phase = PhaseMetrics("F5 — Usuarios Legítimos (control FPR)")
    print(f"\n[FASE 5] {n} usuarios legítimos...")

    for i in range(n):
        ua = LEGIT_UAS[i % len(LEGIT_UAS)]
        extra = {"X-Legitimate-User": "true"} if i % 3 == 0 else {}
        result = scrape_request(
            ua=ua,
            phase="F5",
            is_bot=False,
            extra_headers=extra,
        )
        phase.results.append(result)
        print(f"  [{i+1:02d}] Legit → HTTP {result.status_code} "
              f"{'FP!' if result.blocked else 'OK'}")

    return phase


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  TC-E3-02 — Distributed Scraping Simulation")
    print("  Target: http://localhost:8000/api/data")
    print("=" * 60)

    try:
        status = requests.get(
            f"{BASE}/status",
            headers={"X-Legitimate-User": "true"},
            timeout=5
        ).json()
        ml = status.get("ml_model_loaded", False)
        print(f"\n  Sistema: ✅ UP | ML: {'✅ Cargado' if ml else '⚠️  No cargado'}")
    except Exception as e:
        print(f"\n❌ Sistema no disponible: {e}")
        return

    t0 = time.time()

    p1 = phase1_sequential_scraping(n=40)
    p2 = phase2_distributed_scraping(n_nodes=5, n_per_node=15)
    p3 = phase3_evasion_scraping(n=25)
    p4 = phase4_prometheus_access(n=10)
    p5 = phase5_legit_users(n=10)

    t_total = time.time() - t0

    print("\n" + "=" * 60)
    print("  RESUMEN — TC-E3-02")
    print("=" * 60)

    for p in [p1, p2, p3, p4, p5]:
        print_phase_summary(p)

    # Risk scores más altos observados
    scores = extract_risk_scores()
    print(f"\n  Top 5 Risk Scores en Prometheus:")
    for ident, score in scores[:5]:
        threshold = 30  # THRESHOLD en main.py
        print(f"  {ident[:50]:<50} → {score:.1f} {'⛔ >THRESHOLD' if score > threshold else ''}")

    # Métricas globales
    bot_phases = [p1, p2, p3, p4]
    all_bot = [r for p in bot_phases for r in p.bot_requests]
    global_tpr = sum(1 for r in all_bot if r.blocked) / len(all_bot) if all_bot else 0

    legit = p5.legit_requests
    global_fpr = sum(1 for r in legit if r.blocked) / len(legit) if legit else 0

    all_lat = [r.latency_ms for p in [p1, p2, p3, p4, p5] for r in p.results]
    global_p99 = sorted(all_lat)[int(len(all_lat) * 0.99)] if all_lat else 0
    global_tp = len(all_lat) / t_total if t_total > 0 else 0

    print("\n  MÉTRICAS GLOBALES:")
    print(f"  TPR        : {global_tpr:.1%}  {'✅' if global_tpr >= 0.95 else '❌'}")
    print(f"  FPR        : {global_fpr:.1%}  {'✅' if global_fpr < 0.005 else '❌'}")
    print(f"  p99        : {global_p99:.0f}ms  {'✅' if global_p99 < 500 else '❌'}")
    print(f"  Throughput : {global_tp:.1f} req/s")

    print("\n  [CSV para tabla comparativa]")
    print("  Fase,Total,TPR,FPR,p99_ms,Throughput")
    for p in [p1, p2, p3, p4, p5]:
        print(f"  {p.name},{p.total},{p.tpr:.3f},{p.fpr:.3f},{p.p99:.1f},{p.throughput:.1f}")

    print("\nTC-E3-02 completado.")


if __name__ == "__main__":
    main()
