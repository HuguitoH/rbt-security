#!/usr/bin/env python3
"""
TC-E3-03 — Simulación de Comportamiento Humano
================================================
Simula comportamiento humano realista vs comportamiento automatizado
para medir la capacidad del sistema de distinguirlos.

Casos cubiertos:
  - Fase 1: Bot que simula headers humanos perfectamente (evasión avanzada)
  - Fase 2: Usuario humano real (navegación lenta, pauses naturales)
  - Fase 3: Bot híbrido (parte legítimo, parte agresivo — transición de estado)
  - Fase 4: Carga de burst concurrente (TC-06 del E2 — el No-Go pendiente)

Métricas:
  - TPR, FPR, Latencia, Throughput, Scoring (ML probability)

Uso:
    python tc03_human_simulation.py
"""

import time
import random
import statistics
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
# PERFILES
# ─────────────────────────────────────────────────────────────
PERFECT_BOT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Connection": "keep-alive",
    "Cache-Control": "max-age=0",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
}

HUMAN_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
    "Accept-Encoding": "gzip, deflate, br",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Connection": "keep-alive",
    "X-Legitimate-User": "true",
}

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
    ml_probability: float = -1.0  # -1 = no disponible
    body: str = ""

@dataclass
class PhaseMetrics:
    name: str
    results: List[RequestResult] = field(default_factory=list)

    @property
    def total(self):
        return len(self.results)

    @property
    def bot_results(self):
        return [r for r in self.results if r.is_bot]

    @property
    def legit_results(self):
        return [r for r in self.results if not r.is_bot]

    @property
    def tpr(self):
        bots = self.bot_results
        return sum(1 for r in bots if r.blocked) / len(bots) if bots else 0.0

    @property
    def fpr(self):
        legit = self.legit_results
        return sum(1 for r in legit if r.blocked) / len(legit) if legit else 0.0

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
        t = sum(self.latencies) / 1000
        return self.total / t if t > 0 else 0

    @property
    def avg_ml_prob(self):
        probs = [r.ml_probability for r in self.results if r.ml_probability >= 0]
        return statistics.mean(probs) if probs else -1


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def make_request(headers: dict, phase: str, is_bot: bool,
                 endpoint: str = "/api/data",
                 delay_before: float = 0.0) -> RequestResult:
    if delay_before > 0:
        time.sleep(delay_before)

    t0 = time.time()
    try:
        resp = requests.get(f"{BASE}{endpoint}", headers=headers, timeout=10)
        latency = (time.time() - t0) * 1000
        blocked = resp.status_code == 403

        # Intentar extraer ML probability del body si está presente
        ml_prob = -1.0
        if "p=" in resp.text:
            try:
                ml_prob = float(resp.text.split("p=")[1].split(")")[0])
            except (IndexError, ValueError):
                pass

        return RequestResult(
            status_code=resp.status_code,
            latency_ms=latency,
            phase=phase,
            is_bot=is_bot,
            blocked=blocked,
            ml_probability=ml_prob,
            body=resp.text[:300],
        )
    except Exception as e:
        latency = (time.time() - t0) * 1000
        return RequestResult(0, latency, phase, is_bot, False, body=str(e))


def get_ml_probabilities() -> dict:
    """Extrae bot_ml_probability del endpoint /metrics."""
    try:
        resp = requests.get(f"{BASE}/metrics", timeout=5)
        probs = {}
        for line in resp.text.splitlines():
            if line.startswith("bot_ml_probability{") and not line.startswith("#"):
                try:
                    ident = line.split('"')[1]
                    val = float(line.split()[-1])
                    probs[ident] = val
                except (IndexError, ValueError):
                    pass
        return probs
    except Exception:
        return {}


def print_phase(p: PhaseMetrics):
    print(f"\n  ── {p.name}")
    print(f"     Total: {p.total} | Bot: {len(p.bot_results)} | "
          f"Legit: {len(p.legit_results)}")
    print(f"     TPR: {p.tpr:.1%} {'✅' if p.tpr >= 0.95 else '❌'}  "
          f"FPR: {p.fpr:.1%} {'✅' if p.fpr < 0.005 else '⚠️ '}  "
          f"p99: {p.p99:.0f}ms  "
          f"Throughput: {p.throughput:.1f} req/s")
    if p.avg_ml_prob >= 0:
        print(f"     ML prob media: {p.avg_ml_prob:.3f}")


# ─────────────────────────────────────────────────────────────
# FASES
# ─────────────────────────────────────────────────────────────
def phase1_perfect_bot_evasion(n: int = 30) -> PhaseMetrics:
    """
    Fase 1: Bot que copia perfectamente los headers de un navegador.
    UA real, Accept-Language, todos los Sec-Fetch-* headers.
    Sin delay → ritmo de máquina es la única señal detectable.

    Pregunta clave: ¿el sistema detecta el ritmo sin delays aun con headers perfectos?
    El modelo RF usa requests_per_minute y risk_score — no los headers directamente.
    """
    phase = PhaseMetrics("F1 — Perfect Bot Evasion (headers humanos, ritmo máquina)")
    print(f"\n[FASE 1] Bot con headers perfectos, sin delay ({n} req)...")

    for i in range(n):
        result = make_request(
            headers=PERFECT_BOT_HEADERS,
            phase="F1",
            is_bot=True,
            delay_before=0.0,  # Sin delay — ritmo de máquina
        )
        phase.results.append(result)
        if (i + 1) % 10 == 0:
            prob_str = f" (ML p={result.ml_probability:.2f})" if result.ml_probability >= 0 else ""
            print(f"  [{i+1:02d}/{n}] HTTP {result.status_code} "
                  f"{'BLOCKED' if result.blocked else 'passed'}{prob_str}")

    return phase


def phase2_human_navigation(n: int = 15) -> PhaseMetrics:
    """
    Fase 2: Navegación humana real.
    Delays entre requests (1-4s), headers correctos, usuario legítimo.
    No debería ser bloqueado — si lo es, es falso positivo.
    """
    phase = PhaseMetrics("F2 — Navegación Humana Real (delays naturales)")
    print(f"\n[FASE 2] Navegación humana con delays naturales ({n} req)...")

    for i in range(n):
        delay = random.uniform(1.0, 4.0)  # 1-4 segundos entre requests (humano real)
        result = make_request(
            headers=HUMAN_HEADERS,
            phase="F2",
            is_bot=False,  # Usuario legítimo
            delay_before=delay,
        )
        phase.results.append(result)
        status = "FP! ❌" if result.blocked else "OK ✅"
        print(f"  [{i+1:02d}/{n}] delay={delay:.1f}s → HTTP {result.status_code} {status}")

    return phase


def phase3_hybrid_bot(n: int = 20) -> PhaseMetrics:
    """
    Fase 3: Bot híbrido — empieza lento (humanlike), luego acelera.
    Simula un bot adaptativo que cambia de comportamiento a mitad.
    Primera mitad: delays de 2s (pasa como humano).
    Segunda mitad: sin delay (comportamiento de máquina).
    """
    phase = PhaseMetrics("F3 — Bot Híbrido (slow→fast transition)")
    print(f"\n[FASE 3] Bot híbrido: slow start → aceleración ({n} req)...")

    for i in range(n):
        is_slow_phase = i < n // 2
        delay = random.uniform(1.5, 3.0) if is_slow_phase else 0.0
        mode = "slow" if is_slow_phase else "FAST"

        result = make_request(
            headers=PERFECT_BOT_HEADERS,
            phase="F3",
            is_bot=True,
            delay_before=delay,
        )
        phase.results.append(result)
        print(f"  [{i+1:02d}/{n}] [{mode}] delay={delay:.1f}s → "
              f"HTTP {result.status_code} {'BLOCKED' if result.blocked else 'passed'}")

    return phase


def phase4_burst_load(n_concurrent: int = 50, n_rounds: int = 3) -> PhaseMetrics:
    """
    Fase 4: Ráfaga de carga concurrente — TC-06 del E2 (el No-Go pendiente).
    Ejecuta n_concurrent requests simultáneos, n_rounds veces.
    Mide degradación de latencia p99 y TPR bajo carga.

    Objetivo definido en E2: p99 < 500ms, tasa de error < 1%
    """
    phase = PhaseMetrics(f"F4 — Burst Load ({n_concurrent} concurrent × {n_rounds} rounds)")
    print(f"\n[FASE 4] TC-06 BURST LOAD: {n_concurrent} concurrentes × {n_rounds} rondas...")
    print("  (Este era el TC Crítico pendiente que causó No-Go en E2)")

    for round_num in range(n_rounds):
        print(f"\n  Ronda {round_num + 1}/{n_rounds}...")
        t_round = time.time()

        with ThreadPoolExecutor(max_workers=n_concurrent) as executor:
            futures = [
                executor.submit(
                    make_request,
                    PERFECT_BOT_HEADERS,
                    "F4",
                    True,
                    "/api/data",
                    0.0,
                )
                for _ in range(n_concurrent)
            ]
            round_results = [f.result() for f in as_completed(futures)]

        phase.results.extend(round_results)

        round_latencies = [r.latency_ms for r in round_results]
        round_p99 = sorted(round_latencies)[int(len(round_latencies) * 0.99)]
        round_errors = sum(1 for r in round_results if r.status_code == 0)
        round_blocked = sum(1 for r in round_results if r.blocked)
        t_elapsed = time.time() - t_round

        print(f"    Completado en {t_elapsed:.1f}s | "
              f"p99={round_p99:.0f}ms {'✅' if round_p99 < 500 else '❌'} | "
              f"Errors={round_errors} | "
              f"Blocked={round_blocked}/{n_concurrent}")

    return phase


def phase5_false_positive_stress(n: int = 20) -> PhaseMetrics:
    """
    Fase 5: Usuarios legítimos bajo condición de sistema estresado.
    Después del burst, ¿el sistema bloquea usuarios reales por acumulación de riesgo?
    """
    phase = PhaseMetrics("F5 — FP bajo sistema estresado (post-burst)")
    print(f"\n[FASE 5] {n} usuarios legítimos post-burst (FPR bajo estrés)...")

    for i in range(n):
        # Mitad con X-Legitimate-User, mitad sin él
        headers = {**HUMAN_HEADERS}
        if i % 2 != 0:
            del headers["X-Legitimate-User"]

        result = make_request(
            headers=headers,
            phase="F5",
            is_bot=False,
            delay_before=random.uniform(0.1, 0.5),
        )
        phase.results.append(result)
        legit_header = "X-Legitimate-User" in headers
        status = "FP! ❌" if result.blocked else "OK  ✅"
        print(f"  [{i+1:02d}] legit_header={legit_header} → {status}")

    return phase


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  TC-E3-03 — Human Behavior Simulation")
    print("  Target: http://localhost:8000")
    print("=" * 60)

    try:
        status = requests.get(
            f"{BASE}/status",
            headers={"X-Legitimate-User": "true"},
            timeout=5
        ).json()
        ml = status.get("ml_model_loaded", False)
        print(f"\n  Sistema: ✅ UP | ML: {'✅ Cargado' if ml else '⚠️  No cargado (reglas solo)'}")
        if not ml:
            print("  AVISO: Sin ML model, el sistema usa solo rule-based scoring.")
            print("  Para cargar el modelo: python ml/train_model.py && restart del servicio")
    except Exception as e:
        print(f"\n❌ Sistema no disponible: {e}")
        return

    print("\n  Capturando ML probabilities pre-test...")
    pre_probs = get_ml_probabilities()
    print(f"  Identifiers en Prometheus pre-test: {len(pre_probs)}")

    t0 = time.time()

    p1 = phase1_perfect_bot_evasion(n=30)
    p2 = phase2_human_navigation(n=15)
    p3 = phase3_hybrid_bot(n=20)
    p4 = phase4_burst_load(n_concurrent=50, n_rounds=3)
    p5 = phase5_false_positive_stress(n=20)

    t_total = time.time() - t0

    # ML probabilities post-test
    print("\n  ML Probabilities post-test (top identificadores):")
    post_probs = get_ml_probabilities()
    sorted_probs = sorted(post_probs.items(), key=lambda x: x[1], reverse=True)
    for ident, prob in sorted_probs[:5]:
        bar = "█" * int(prob * 20)
        print(f"  {ident[:45]:<45} {bar:<20} {prob:.3f}")

    print("\n" + "=" * 60)
    print("  RESUMEN — TC-E3-03")
    print("=" * 60)

    for p in [p1, p2, p3, p4, p5]:
        print_phase(p)

    # ── Métricas globales ──────────────────────────────────
    all_bot = [r for p in [p1, p3, p4] for r in p.bot_results]
    global_tpr = sum(1 for r in all_bot if r.blocked) / len(all_bot) if all_bot else 0

    all_legit = [r for p in [p2, p5] for r in p.legit_results]
    global_fpr = sum(1 for r in all_legit if r.blocked) / len(all_legit) if all_legit else 0

    all_lat = [r.latency_ms for p in [p1, p2, p3, p4, p5] for r in p.results]
    p99_global = sorted(all_lat)[int(len(all_lat) * 0.99)] if all_lat else 0
    tp_global = len(all_lat) / t_total if t_total > 0 else 0

    print("\n  MÉTRICAS GLOBALES:")
    print(f"  Tiempo total   : {t_total:.1f}s")
    print(f"  Total requests : {sum(p.total for p in [p1,p2,p3,p4,p5])}")
    print(f"  TPR            : {global_tpr:.1%}  {'✅' if global_tpr >= 0.95 else '❌'} (objetivo: ≥ 95%)")
    print(f"  FPR            : {global_fpr:.1%}  {'✅' if global_fpr < 0.005 else '❌'} (objetivo: < 0.5%)")
    print(f"  p99 global     : {p99_global:.0f}ms  {'✅' if p99_global < 500 else '❌'} (objetivo: < 500ms)")
    print(f"  Throughput     : {tp_global:.1f} req/s")

    # ── TC-06 específico (burst) ──────────────────────────
    if p4.latencies:
        burst_p99 = p4.p99
        burst_errors = sum(1 for r in p4.results if r.status_code == 0)
        burst_error_rate = burst_errors / p4.total if p4.total > 0 else 0
        print(f"\n  TC-06 BURST LOAD RESULT:")
        print(f"  p99           : {burst_p99:.0f}ms  {'✅ PASS' if burst_p99 < 500 else '❌ FAIL'}")
        print(f"  Tasa de error : {burst_error_rate:.1%}  {'✅ PASS' if burst_error_rate < 0.01 else '❌ FAIL'}")
        print(f"  Decisión TC-06: {'✅ PASS — No-Go del E2 resuelto' if burst_p99 < 500 and burst_error_rate < 0.01 else '❌ FAIL — No-Go persiste'}")

    print("\n  [CSV para tabla comparativa]")
    print("  Fase,Total,Bot,Legit,TPR,FPR,p99_ms,Throughput")
    for p in [p1, p2, p3, p4, p5]:
        print(f"  {p.name},{p.total},{len(p.bot_results)},{len(p.legit_results)},"
              f"{p.tpr:.3f},{p.fpr:.3f},{p.p99:.1f},{p.throughput:.1f}")

    # ── Scoring summary ───────────────────────────────────
    print("\n  [SCORING — ML Probabilities (bot_ml_probability en Prometheus)]")
    if post_probs:
        high_prob = [(k, v) for k, v in post_probs.items() if v > 0.5]
        print(f"  Identificadores con prob > 0.5: {len(high_prob)}")
        for ident, prob in sorted(high_prob, key=lambda x: x[1], reverse=True)[:3]:
            print(f"    {ident[:50]}: {prob:.3f}")
    else:
        print("  (ML model no cargado — no hay probabilidades en Prometheus)")

    print("\nTC-E3-03 completado.")


if __name__ == "__main__":
    main()
